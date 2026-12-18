"""공지·강의계획서 하이브리드 검색과 vLLM 답변 생성.

흐름:
    1. 질문에서 기준 학기를 정한다(없으면 현재 학기).
    2. BGE-M3 벡터 검색과 BM25 키워드 검색 결과를 순위 융합(RRF)으로 합친다.
    3. 기준 학기와 다른 학기 자료를 거르고, 자료당 청크 수를 제한해 top_k를 고른다.
    4. 검색 자료를 프롬프트에 넣어 vLLM(Llama 3.1 8B + LoRA)으로 답한다.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.config import Settings
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from sentence_transformers import SentenceTransformer

from app.chains.lexical import Bm25Index
from app.chains.semester import Term, current_term, parse_question, parse_title
from app.core.config import settings

logger = logging.getLogger(__name__)

# 학기가 다른 자료를 걸러내도 top_k가 남도록 컬렉션마다 top_k의 몇 배를 본다.
CANDIDATE_FACTOR = 4
# 기준 학기 자료가 빠진 다른 학기 자료보다 이만큼(cosine 거리)까지 멀어도 같은 주제로 본다.
RELEVANCE_MARGIN = 0.05
# 오래된 연도 공지를 몇 칸 뒤로 미룰지. 질문과 아주 가까운 옛 공지(그 주제의 유일한 공지)는 top_k에 남는다.
STALE_RANK_SHIFT = 3
# top_k 안에서 한 공지·강의계획서가 차지할 수 있는 청크 수.
MAX_CHUNKS_PER_SOURCE = 2
EMBEDDING_DIMENSION = 1024
# 학습 데이터(train/build_rag_sft.py)의 거절 답변. LoRA가 이 문장으로 답했는지 확인할 때 쓴다.
REFUSAL_MARKER = "자료에서는 해당 내용을 찾지 못했어요"
ANSWER_INSTRUCTIONS = (
    "공지와 강의계획서 중 질문에 가장 직접 관련된 내용으로 먼저 답하세요. 자료에 없는 내용은 추측하지 마세요. "
    "자료 내용을 통째로 나열하지 말고, 질문에 맞춰 핵심만 설명하세요. 사용한 자료의 제목과 URL을 확인할 수 있게 하세요."
)

# (컬렉션, 청크 id, 본문, 메타데이터)
LexicalDoc = tuple[Any, str, str, dict]

_notice_collection: Any | None = None
_syllabi_collection: Any | None = None
_embedder: BgeM3Embedder | None = None
_lexical: tuple[Bm25Index, list[LexicalDoc]] | None = None


class BgeM3Embedder:
    """고정한 리비전의 BGE-M3로 질문을 임베딩한다. 처음 쓸 때 모델을 불러온다."""

    def __init__(self) -> None:
        self.model: SentenceTransformer | None = None

    def load(self) -> None:
        """모델을 메모리에 올린다. 캐시에 가중치가 없으면 한 번 내려받는다.

        Raises:
            RuntimeError: 불러온 모델의 임베딩 차원이 벡터 DB와 다를 때.
        """
        if self.model:
            return
        snapshot = (
            Path(settings.EMBEDDING_MODEL_CACHE_DIR)
            / "models--BAAI--bge-m3"
            / "snapshots"
            / settings.EMBEDDING_MODEL_REVISION
        )
        # 폴더만 있고 가중치가 없으면(다운로드가 중간에 끊긴 경우) 이어서 받는다.
        if not (snapshot / "pytorch_model.bin").is_file():
            from huggingface_hub import snapshot_download

            snapshot = Path(
                snapshot_download(
                    repo_id=settings.EMBEDDING_MODEL_NAME,
                    revision=settings.EMBEDDING_MODEL_REVISION,
                    cache_dir=settings.EMBEDDING_MODEL_CACHE_DIR,
                    # 쓰지 않는 ONNX 사본(약 2GB)과 이미지는 받지 않는다.
                    ignore_patterns=["onnx/*", "imgs/*", "*.jpg"],
                )
            )
        if settings.EMBEDDING_DEVICE == "cpu":
            import torch

            torch.set_num_threads(settings.EMBEDDING_CPU_THREADS)
        self.model = SentenceTransformer(
            str(snapshot),
            device=settings.EMBEDDING_DEVICE,
            local_files_only=True,
            trust_remote_code=False,
        )
        if self.model.get_sentence_embedding_dimension() != EMBEDDING_DIMENSION:
            raise RuntimeError("BGE-M3 임베딩 차원이 1024가 아닙니다.")

    def embed_query(self, query: str) -> list[float]:
        """질문 하나를 정규화된 벡터로 바꾼다.

        Args:
            query: 질문 문장.

        Returns:
            길이 1로 정규화한 1024차원 벡터.

        Raises:
            ValueError: 질문이 모델 입력 길이를 넘을 때.
        """
        return self.embed_queries([query])[0]

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        """여러 질문을 한 번에 임베딩한다. 따로 부를 때보다 거의 질문 수만큼 빠르다.

        Args:
            queries: 질문 문장들.

        Returns:
            질문 순서대로 길이 1로 정규화한 1024차원 벡터.

        Raises:
            ValueError: 질문이 모델 입력 길이를 넘을 때. 잘라서 임베딩하면 뜻이 바뀌므로 막는다.
        """
        self.load()
        assert self.model is not None
        for ids in self.model.tokenizer(queries, truncation=False)["input_ids"]:
            if len(ids) > self.model.max_seq_length:
                raise ValueError("질문이 BGE-M3 입력 길이를 초과했습니다.")
        return self.model.encode(
            queries, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        ).tolist()


@dataclass
class Retrieval:
    """학기 필터까지 거친 검색 결과와, 되묻기·안내 문구를 정하는 데 필요한 정보.

    Attributes:
        documents: 답변 근거로 쓸 top_k 청크.
        target: 답변 기준 학기.
        explicit: 질문에 학기가 있었는지.
        other_terms: 걸러낸 다른 학기(검색 순위 순).
        displaced: 거르지 않았다면 top_k에 들었을 다른 학기 자료가 있었는지.
        has_target: 같은 주제의 기준 학기 자료가 남았는지.
        top_excluded: 가장 관련 높은 자료가 다른 학기라 빠졌는지.
        section_options: 분반을 되물을 때의 선택지.
    """

    documents: list[Document]
    target: Term
    explicit: bool
    other_terms: list[Term] = field(default_factory=list)
    displaced: bool = False
    has_target: bool = False
    top_excluded: bool = False
    section_options: list[str] = field(default_factory=list)

    @property
    def note(self) -> str | None:
        """답변 앞에 붙일 기준 학기 안내.

        학생이 학기를 말하지 않았는데 다른 학기 자료를 실제로 밀어냈을 때만 만든다.
        """
        if self.explicit or not (self.displaced and self.has_target):
            return None
        return f"{self.target.label()} 기준으로 안내드려요. 다른 학기가 궁금하면 말씀해 주세요."


# ── 벡터 DB 준비 ──────────────────────────────────────────


def _validate(collection: Any, corpus_name: str) -> None:
    """컬렉션이 지금 임베딩 모델로 끝까지 색인됐는지 메타데이터로 확인한다."""
    metadata = collection.metadata or {}
    expected = {
        "schema_version": 1,
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
        "model_revision": settings.EMBEDDING_MODEL_REVISION,
        "dimension": EMBEDDING_DIMENSION,
        "normalized": True,
        "distance_metric": "cosine",
        "index_state": "ready",
    }
    bad = [key for key, value in expected.items() if metadata.get(key) != value]
    if bad or int(metadata.get("active_chunks", 0)) < 1:
        details = ", ".join(bad) or "활성 청크 없음"
        raise RuntimeError(
            f"{corpus_name} 벡터 DB 설정이 일치하지 않거나 색인이 완료되지 않았습니다: " + details
        )


def _open_collection(db_path: Path, collection_name: str, corpus_name: str) -> Any:
    """ChromaDB 컬렉션을 열고 검증한다."""
    client = chromadb.PersistentClient(
        path=str(db_path), settings=Settings(anonymized_telemetry=False)
    )
    try:
        collection = client.get_collection(collection_name, embedding_function=None)
    except Exception as exc:
        raise RuntimeError(f"{corpus_name} ChromaDB 컬렉션을 열지 못했습니다.") from exc
    _validate(collection, corpus_name)
    logger.info("%s RAG 준비 완료: %s개 청크", corpus_name, collection.metadata["active_chunks"])
    return collection


async def init_vectorstore() -> None:
    """공지·강의계획서 컬렉션, 임베딩 모델, BM25 색인을 준비한다. 서버 시작 시 한 번 부른다.

    강의계획서 벡터 DB가 없으면 경고만 남기고 공지만 검색한다.

    Raises:
        RuntimeError: 공지 벡터 DB가 없거나 색인 설정이 맞지 않을 때.
    """
    global _notice_collection, _syllabi_collection, _embedder, _lexical
    notice_db_path = Path(settings.CHROMA_PERSIST_DIR)
    if not notice_db_path.is_dir():
        raise RuntimeError(
            f"공지 벡터 DB가 없습니다: {notice_db_path}. embed_notices.py index를 실행하세요."
        )
    notice_collection = _open_collection(notice_db_path, settings.CHROMA_COLLECTION_NAME, "공지")

    syllabi_db_path = Path(settings.CHROMA_SYLLABI_PERSIST_DIR)
    syllabi_collection = None
    if syllabi_db_path.is_dir():
        syllabi_collection = _open_collection(
            syllabi_db_path, settings.CHROMA_SYLLABI_COLLECTION_NAME, "강의계획서"
        )
    else:
        logger.warning(
            "강의계획서 벡터 DB가 아직 없습니다: %s. 공지 자료만 검색합니다.", syllabi_db_path
        )

    embedder = BgeM3Embedder()
    embedder.load()
    lexical = _build_lexical([c for c in (notice_collection, syllabi_collection) if c is not None])
    # 모두 준비된 뒤에 한꺼번에 바꿔, 중간에 실패해도 반쯤 초기화된 상태가 남지 않게 한다.
    _notice_collection, _syllabi_collection, _embedder, _lexical = (
        notice_collection,
        syllabi_collection,
        embedder,
        lexical,
    )


def _build_lexical(collections: list[Any]) -> tuple[Bm25Index, list[LexicalDoc]]:
    """활성 청크 전체로 BM25 색인을 만든다."""
    docs: list[LexicalDoc] = []
    for collection in collections:
        got = collection.get(where={"active": True}, include=["documents", "metadatas"])
        docs.extend(
            (collection, i, text, metadata)
            for i, text, metadata in zip(got["ids"], got["documents"], got["metadatas"])
        )
    logger.info("키워드(BM25) 색인 준비 완료: %s개 청크", len(docs))
    return Bm25Index([text for _, _, text, _ in docs]), docs


def _ready() -> tuple[Any, Any | None, BgeM3Embedder]:
    """초기화된 (공지 컬렉션, 강의계획서 컬렉션, 임베딩 모델)을 돌려준다."""
    if _notice_collection is None or _embedder is None:
        raise RuntimeError("RAG가 초기화되지 않았습니다.")
    return _notice_collection, _syllabi_collection, _embedder


# ── 후보 검색 ─────────────────────────────────────────────


def _search_collection(
    collection: Any, vectors: list[list[float]], top_k: int
) -> list[list[Document]]:
    """컬렉션 하나에서 벡터마다 활성 청크를 cosine 거리순으로 검색한다(조회 한 번)."""
    result = collection.query(
        query_embeddings=vectors,
        n_results=min(top_k, int(collection.metadata["active_chunks"])),
        where={"active": True},
        include=["documents", "metadatas", "distances"],
    )
    return [
        [
            Document(page_content=text, metadata={**metadata, "distance": float(distance)})
            for text, metadata, distance in zip(texts, metadatas, distances)
        ]
        for texts, metadatas, distances in zip(
            result["documents"], result["metadatas"], result["distances"]
        )
    ]


def search_candidates(*vectors: list[float]) -> list[Document]:
    """두 컬렉션에서 학기 필터 전 후보를 가져온다.

    두 컬렉션은 같은 BGE-M3(정규화) 임베딩과 cosine 공간을 쓰므로 거리를 그대로 비교한다.
    벡터가 여러 개면 컬렉션마다 한 번에 조회하고 결과를 합친다.

    Args:
        *vectors: 질문 임베딩들.

    Returns:
        cosine 거리순 후보. 메타데이터에 ``distance``가 붙는다. 벡터가 여러 개면 같은 청크는
        가장 가까운 거리 하나만 남긴다.
    """
    notice_collection, syllabi_collection, _ = _ready()
    n = settings.RAG_TOP_K * CANDIDATE_FACTOR
    found = _search_collection(notice_collection, list(vectors), n)
    if syllabi_collection is not None:
        found += _search_collection(syllabi_collection, list(vectors), n)
    if len(vectors) > 1:
        return merge_candidates(*found)
    candidates = [doc for docs in found for doc in docs]
    candidates.sort(key=lambda d: d.metadata["distance"])
    return candidates


def merge_candidates(*lists: list[Document]) -> list[Document]:
    """여러 검색 결과를 합친다.

    Args:
        *lists: 메타데이터에 ``distance``가 있는 검색 결과들.

    Returns:
        같은 청크는 더 가까운 거리 하나만 남긴, 거리순 목록.
    """
    best: dict[str, Document] = {}
    for doc in (d for docs in lists for d in docs):
        key = doc.page_content
        if key not in best or doc.metadata["distance"] < best[key].metadata["distance"]:
            best[key] = doc
    return sorted(best.values(), key=lambda d: d.metadata["distance"])


def fuse_rankings(*rankings: list[Document], k: int = 60) -> list[Document]:
    """여러 순위를 Reciprocal Rank Fusion으로 합친다.

    Args:
        *rankings: 순위대로 정렬된 검색 결과들.
        k: RRF 상수. 클수록 상위 순위의 가중치 차이가 줄어든다.

    Returns:
        RRF 점수 내림차순 목록. 같은 청크는 거리가 가까운 쪽 메타데이터를 쓴다.
    """
    score: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            key = doc.page_content
            score[key] = score.get(key, 0.0) + 1 / (k + rank)
            if key not in docs or doc.metadata["distance"] < docs[key].metadata["distance"]:
                docs[key] = doc
    return sorted(docs.values(), key=lambda d: -score[d.page_content])


def gather_candidates(question: str, target: Term, explicit: bool) -> list[Document]:
    """벡터 검색과 키워드(BM25) 검색 결과를 RRF로 합친다.

    학기를 말하지 않은 질문은 기준 학기를 붙여 한 번 더 벡터 검색한다. 수강신청처럼 학기마다
    비슷한 공지가 수십 개면 최신 학기 공지가 후보에 들지 못하기 때문이다.

    Args:
        question: 학생 질문.
        target: 기준 학기.
        explicit: 질문에 학기가 있었는지.

    Returns:
        학기 필터 전 후보(RRF 순).
    """
    _, _, embedder = _ready()
    if explicit:
        vector = embedder.embed_query(question)
        dense = search_candidates(vector)
    else:
        vector, with_term = embedder.embed_queries([question, f"{question} {target.label()}"])
        dense = search_candidates(vector, with_term)
    return fuse_rankings(dense, _lexical_candidates(question, vector, target, explicit))


def _lexical_candidates(
    question: str, vector: list[float], target: Term, explicit: bool
) -> list[Document]:
    """BM25 상위 자료 중 기준 학기에 맞는 것. 학기 판정에 쓰도록 실제 cosine 거리를 붙인다."""
    if _lexical is None:
        return []
    index, docs = _lexical
    n = settings.RAG_TOP_K * CANDIDATE_FACTOR
    picked = [
        docs[i]
        for i in index.search(question, n * 3)
        if not _excluded(doc_term(Document(page_content="", metadata=docs[i][3])), target, explicit)
    ][:n]
    query = np.asarray(vector)
    distance: dict[tuple[int, str], float] = {}
    for collection in {id(c): c for c, _, _, _ in picked}.values():
        got = collection.get(
            ids=[i for c, i, _, _ in picked if c is collection], include=["embeddings"]
        )
        distance.update(
            ((id(collection), i), float(1 - np.dot(query, e)))
            for i, e in zip(got["ids"], got["embeddings"])
        )
    return [
        Document(page_content=text, metadata={**metadata, "distance": distance[(id(c), i)]})
        for c, i, text, metadata in picked
    ]


# ── 학기 필터와 분반 ──────────────────────────────────────


def doc_term(doc: Document) -> Term | None:
    """검색 자료가 다루는 학기를 읽는다.

    Args:
        doc: 공지 또는 강의계획서 청크.

    Returns:
        강의계획서는 개설 학기, 공지는 제목에서 읽은 학기. 시기 무관 자료는 None.
    """
    md = doc.metadata
    if md.get("source_type") == "syllabus":
        return parse_title(f"{md.get('year', '')} {md.get('semester', '')}")
    return parse_title(str(md.get("title", "")))


def _excluded(term: Term | None, target: Term, explicit: bool) -> bool:
    """학기 필터에서 뺄 자료인지 판정한다.

    학기가 명시된 자료는 기준 학기와 다르면 뺀다. 연도만 있는 자료(교육과정 등)는
    질문이 연도를 콕 집었을 때만 연도로 거른다.
    """
    if term is None:
        return False
    if term.season is None:
        return explicit and term.year != target.year
    return not target.matches(term)


def _stale(term: Term | None, target: Term, explicit: bool) -> bool:
    """연도만 있고 기준 연도보다 오래된 자료인지. 그 주제의 최신 공지일 수 있어 빼지 않는다."""
    return not explicit and term is not None and term.season is None and term.year < target.year


def _demote_stale(candidates: list[Document], target: Term, explicit: bool) -> list[Document]:
    """오래된 연도 공지를 몇 칸 뒤로 미룬다.

    공지 제목의 45%가 연도만 있어, 몇 년 전 공지가 최신 질문의 top_k를 채우던 것을 막는다.
    """
    keyed = []
    for rank, doc in enumerate(candidates):
        stale = _stale(doc_term(doc), target, explicit)
        # 같은 자리를 다투면 최신 자료가 앞선다.
        keyed.append((rank + STALE_RANK_SHIFT * stale, stale, rank, doc))
    return [doc for *_, doc in sorted(keyed, key=lambda k: k[:3])]


def source_key(doc: Document) -> str:
    """청크가 속한 자료 하나를 가리키는 키를 만든다.

    Args:
        doc: 검색 자료 청크.

    Returns:
        강의계획서는 강좌번호(URL이 모두 같아서), 공지는 URL.
    """
    md = doc.metadata
    if md.get("source_type") == "syllabus" and md.get("course_code"):
        return str(md["course_code"])
    return str(md.get("url") or doc.page_content)


def _limit_per_source(docs: list[Document], top_k: int) -> list[Document]:
    """한 자료의 청크가 top_k를 다 차지하지 않도록 자료당 MAX_CHUNKS_PER_SOURCE개까지만 고른다."""
    picked: list[Document] = []
    counts: dict[str, int] = {}
    for doc in docs:
        source = source_key(doc)
        if counts.get(source, 0) >= MAX_CHUNKS_PER_SOURCE:
            continue
        counts[source] = counts.get(source, 0) + 1
        picked.append(doc)
        if len(picked) == top_k:
            break
    return picked


def filter_by_term(candidates: list[Document], target: Term, explicit: bool) -> Retrieval:
    """후보에서 기준 학기와 다른 학기 자료를 빼고 top_k를 고른다.

    Args:
        candidates: 관련도순 후보.
        target: 기준 학기.
        explicit: 질문에 학기가 있었는지.

    Returns:
        top_k 자료와, 되묻기·안내에 쓸 필터 결과.
    """
    top_k = settings.RAG_TOP_K
    kept: list[Document] = []
    others: list[Term] = []
    displaced = False
    best_excluded = float("inf")
    candidates = _demote_stale(candidates, target, explicit)
    for rank, doc in enumerate(candidates):
        term = doc_term(doc)
        if not _excluded(term, target, explicit):
            kept.append(doc)
            continue
        displaced = displaced or rank < top_k
        best_excluded = min(best_excluded, doc.metadata["distance"])
        if term is not None and term not in others:
            others.append(term)
    kept = _limit_per_source(kept, top_k)
    # 강의계획서처럼 주제가 다른 기준 학기 자료만 있으면 기준 학기 자료가 없는 것으로 본다.
    has_target = any(
        (t := doc_term(d))
        and t.season
        and target.matches(t)
        and d.metadata["distance"] <= best_excluded + RELEVANCE_MARGIN
        for d in kept
    )
    return Retrieval(
        documents=kept,
        target=target,
        explicit=explicit,
        other_terms=others,
        displaced=displaced,
        has_target=has_target,
        top_excluded=bool(candidates) and _excluded(doc_term(candidates[0]), target, explicit),
    )


def pick_section(candidates: list[Document], question: str) -> tuple[list[Document], list[str]]:
    """가장 관련 높은 자료가 여러 분반 과목의 강의계획서일 때 분반을 고른다.

    Args:
        candidates: 관련도순 후보.
        question: 학생 질문. 강좌번호·'N분반'·담당교수 이름으로 분반을 찾는다.

    Returns:
        (후보, 분반 선택지). 질문이 분반을 가리키면 다른 분반 강의계획서를 뺀 후보와 빈 선택지,
        가리키지 않으면 후보 그대로와 되물을 선택지.
    """
    if not candidates or candidates[0].metadata.get("source_type") != "syllabus":
        return candidates, []
    course = str(candidates[0].metadata.get("course_code", "")).split("-")[0]
    sections: dict[str, str] = {}  # 강좌번호 → 담당교수
    for doc in candidates:
        code = str(doc.metadata.get("course_code", ""))
        if doc.metadata.get("source_type") == "syllabus" and code.startswith(f"{course}-"):
            sections.setdefault(code, str(doc.metadata.get("instructor", "")))
    if len(sections) < 2:
        return candidates, []

    def asked_for(code: str, instructor: str) -> bool:
        number = int(code.rsplit("-", 1)[1])
        return (
            code in question
            or re.search(rf"(?<!\d)0*{number}\s*분반", question) is not None
            or (bool(instructor) and instructor in question)
        )

    chosen = {code for code, instructor in sections.items() if asked_for(code, instructor)}
    if not chosen:
        return candidates, [
            f"{code} ({instructor} 교수)" if instructor else code
            for code, instructor in sorted(sections.items())
        ]
    kept = [
        d
        for d in candidates
        if not (
            d.metadata.get("source_type") == "syllabus"
            and str(d.metadata.get("course_code", "")).startswith(f"{course}-")
            and d.metadata.get("course_code") not in chosen
        )
    ]
    return kept, []


def retrieve(question: str, today: date | None = None) -> Retrieval:
    """질문에 맞는 공지·강의계획서를 찾는다.

    Args:
        question: 학생 질문.
        today: 기준 학기를 정할 날짜. 없으면 오늘.

    Returns:
        학기 필터와 분반 선택까지 거친 검색 결과. 기준 학기는 질문에 학기가 있으면 그 학기,
        없으면 현재 학기다.
    """
    asked = parse_question(question, today)
    target = asked or current_term(today)
    candidates = gather_candidates(question, target, asked is not None)
    candidates, section_options = pick_section(candidates, question)
    retrieval = filter_by_term(candidates, target, asked is not None)
    retrieval.section_options = section_options
    return retrieval


# ── 답변 생성 ─────────────────────────────────────────────


def _context(documents: list[Document]) -> str:
    """검색 자료를 프롬프트의 [검색 자료] 블록으로 만든다."""
    contexts: list[str] = []
    for idx, doc in enumerate(documents, 1):
        md = doc.metadata
        if md.get("source_type") == "syllabus":
            term = " ".join(v for v in (md.get("year", ""), md.get("semester", "")) if v)
            department = md.get("department_filter") or md.get("department", "")
            contexts.append(
                f"[강의계획서 {idx}]\n과목: {md.get('title', '')}\n"
                f"개설: {term}\n학과: {department}\n수강학년: {md.get('grade', '')}\n"
                f"교과목구분: {md.get('category', '')}\n학점: {md.get('credits', '')}\n"
                f"담당교수: {md.get('instructor', '')}\n강좌번호: {md.get('course_code', '')}\n"
                f"URL: {md.get('url', '')}\n근거 요약: {doc.page_content[:1200]}"
            )
        else:
            contexts.append(
                f"[공지 {idx}]\n제목: {md.get('title', '')}\n"
                f"게시일: {md.get('date', '')}\nURL: {md.get('url', '')}\n"
                f"내용:\n{doc.page_content}"
            )
    return "\n\n".join(contexts) or "질문에 해당하는 검색 자료가 없습니다."


def build_prompt(question: str, documents: list[Document]) -> str:
    """LLM에 보낼 프롬프트를 만든다.

    서빙과 LoRA 학습(``train/build_rag_sft.py``)이 함께 쓴다. 바꾸면 재학습이 필요하다.

    Args:
        question: 학생 질문.
        documents: 근거로 넣을 검색 자료.

    Returns:
        지침·검색 자료·질문이 담긴 프롬프트.
    """
    return (
        f"당신은 경북대학교 학생을 돕는 AI 튜터입니다. 한국어로 자연스럽고 직접적으로 답변하세요.\n\n"
        f"[답변 지침]\n{ANSWER_INSTRUCTIONS}\n\n"
        f"[검색 자료]\n{_context(documents)}\n\n"
        f"[질문]\n{question}"
    )


def is_refusal(answer: str) -> bool:
    """모델이 학습한 거절 문장으로 답했는지 확인한다.

    Args:
        answer: 모델 답변.

    Returns:
        ``REFUSAL_MARKER``가 들어 있으면 True.
    """
    return REFUSAL_MARKER in answer


class NoticeRagChain:
    """검색 자료를 근거로 LLM 답변을 만드는 체인.

    Args:
        llm: ``invoke(prompt)``가 ``content`` 속성이 있는 응답을 돌려주는 채팅 모델.
    """

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def invoke(self, inputs: dict[str, str], retrieval: Retrieval | None = None) -> dict[str, Any]:
        """질문에 답한다.

        Args:
            inputs: ``{"query": 질문}``. 다른 키는 무시한다.
            retrieval: 미리 검색한 결과. 없으면 여기서 검색한다.

        Returns:
            ``{"result": 답변, "source_documents": 근거 자료}``. 기준 학기 안내가 있으면 답변 앞에 붙는다.

        Raises:
            ValueError: 질문이 비어 있을 때.
        """
        question = str(inputs.get("query", "")).strip()
        if not question:
            raise ValueError("질문이 비어 있습니다.")
        retrieval = retrieval or retrieve(question)
        response = self.llm.invoke(build_prompt(question, retrieval.documents))
        answer = str(response.content)
        if retrieval.note:
            answer = f"{retrieval.note}\n\n{answer}"
        return {"result": answer, "source_documents": retrieval.documents}

    def stream(self, question: str, retrieval: Retrieval) -> Iterator[str]:
        """답변을 생성되는 대로 조각내어 돌려준다. 기준 학기 안내(``retrieval.note``)는 붙이지 않는다.

        Args:
            question: 학생 질문.
            retrieval: 미리 검색한 결과.

        Yields:
            답변 조각.
        """
        for chunk in self.llm.stream(build_prompt(question, retrieval.documents)):
            if chunk.content:
                yield str(chunk.content)


def _served_model_names() -> set[str]:
    """vLLM이 서빙하는 모델 이름(기반 모델 + LoRA 어댑터)."""
    adapters = json.loads(settings.VLLM_LORA_ADAPTERS or "{}")
    if not isinstance(adapters, dict):
        raise ValueError("VLLM_LORA_ADAPTERS는 JSON 객체여야 합니다.")
    return {settings.VLLM_BASE_MODEL, *adapters}


def vllm_proxy_headers() -> dict[str, str] | None:
    """Modal 프록시 인증 헤더. 키가 설정되지 않았으면 None."""
    if settings.VLLM_PROXY_KEY and settings.VLLM_PROXY_SECRET:
        return {"Modal-Key": settings.VLLM_PROXY_KEY, "Modal-Secret": settings.VLLM_PROXY_SECRET}
    return None


def resolve_model_name(model_name: str | None = None) -> str:
    """실제로 쓸 모델 이름을 정한다.

    Args:
        model_name: 요청에서 지정한 모델.

    Returns:
        요청 모델, ``VLLM_DEFAULT_MODEL``, 기반 모델 순으로 처음 비어 있지 않은 값.
    """
    return model_name or settings.VLLM_DEFAULT_MODEL or settings.VLLM_BASE_MODEL


def build_rag_chain(model_name: str | None = None) -> NoticeRagChain:
    """결정적(temperature 0) 답변을 vLLM OpenAI 호환 API로 만드는 체인을 만든다.

    Args:
        model_name: 쓸 모델. 없으면 ``resolve_model_name`` 규칙을 따른다.

    Returns:
        답변 체인.

    Raises:
        RuntimeError: 검색 색인이 준비되지 않았거나 vLLM 주소·모델이 설정되지 않았을 때.
        ValueError: vLLM에 등록되지 않은 모델을 요청했을 때.
    """
    _ready()
    if not settings.VLLM_BASE_URL or not settings.VLLM_BASE_MODEL:
        raise RuntimeError("VLLM_BASE_URL과 VLLM_BASE_MODEL을 설정해야 합니다.")
    served_model = resolve_model_name(model_name)
    if served_model not in _served_model_names():
        raise ValueError(f"vLLM에 등록되지 않은 모델입니다: {served_model}")
    return NoticeRagChain(
        ChatOpenAI(
            model=served_model,
            base_url=f"{settings.VLLM_BASE_URL.rstrip('/')}/v1",
            api_key=settings.VLLM_API_KEY,
            default_headers=vllm_proxy_headers(),
            temperature=0.0,
            max_tokens=settings.VLLM_MAX_TOKENS,
            frequency_penalty=settings.VLLM_FREQUENCY_PENALTY,
            timeout=settings.VLLM_TIMEOUT_S,
        )
    )
