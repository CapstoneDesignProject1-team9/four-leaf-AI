"""교수자 AI 어드바이저 학습용 합성 지시문 데이터를 만든다.

공지·강의계획서·강의평 원본에서 출제 보조, 취약 개념 분석, 수업 준비 리포트 요청과 답을
Claude(sonnet)로 만들고 Claude(haiku)로 검수한다. 지금 서비스의 어드바이저는 Claude를 직접
쓰므로, 이 데이터는 교수자 LoRA 실험(평가 조건)에만 쓴다.

실행 (프로젝트 루트):
    python scripts/generate_qa_professor.py
"""

import asyncio
import hashlib
import json
import logging
import os
import random
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

load_dotenv()
BOILERPLATE_LINE = re.compile(r"^\s*(이전글|다음글|목록(으로)?|조회수|작성일|작성자)\b.*$", re.M)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "knowledge" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# ⚙️ 핵심 설정
# ---------------------------------------------------------
TEST_MODE = False  # True: 각 소스별 1묶음씩만 빠르게 테스트 생성 False: 500개 전체 생성
CONCURRENCY = 5  # 동시 처리 워커(Worker) 수

# 각 소스별 목표량 및 묶음 설정
SOURCES = {
    "syllabi": {
        "match": ["syllabus"],
        "target": 150,
        "group_size": 1,
        "pairs_per_batch": 3,
        "task_types": ["출제 보조", "수업 준비 리포트"],
    },
    "everytime": {
        "match": ["reviews"],
        "target": 250,
        "group_size": 10,
        "pairs_per_batch": 5,
        "task_types": ["취약 개념·피드백 분석"],
    },
    "notices": {
        "match": ["notices"],
        "target": 100,
        "group_size": 1,
        "pairs_per_batch": 3,
        "task_types": ["수업 준비 리포트"],
    },
}

prefix = "test_" if TEST_MODE else ""
VALIDATED_PATH = OUTPUT_DIR / f"{prefix}professor_qa_dataset.jsonl"
REJECTED_PATH = OUTPUT_DIR / f"{prefix}professor fail_qa_dataset.jsonl"
PROGRESS_PATH = OUTPUT_DIR / "progress professor.txt"

# 본문 앞에 붙여줄 필수 메타데이터 키워드
META_KEYS = ["title", "course_name", "과목명", "강의명", "professor", "교수명", "학기"]
# ---------------------------------------------------------

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# 각 카테고리별 누적 카운트 저장소
passed_counts = {k: 0 for k in SOURCES.keys()}
attempted = {k: 0 for k in SOURCES.keys()}


class QAPair(BaseModel):
    """생성한 질문-답변 한 쌍."""

    instruction: str = Field(description="학생이 질문하는 프롬프트")
    output: str = Field(description="AI 튜터의 상세하고 친절한 답변")


class QADataset(BaseModel):
    """Claude가 한 번에 돌려주는 질문-답변 목록."""

    pairs: list[QAPair]


class JudgeResult(BaseModel):
    """검수 결과 한 건(통과 여부와 이유)."""

    is_pass: bool = Field(alias="pass", description="통과 여부 (true/false)")
    reason: str = Field(description="판단 이유 한 줄")


class JudgeBatchResult(BaseModel):
    """입력과 같은 순서의 검수 결과 목록."""

    results: list[JudgeResult]


async def call_with_retry(chain, payload, max_retries=3):
    """체인을 호출하고, API 과부하(429·529·503)면 기다렸다가 다시 시도한다.

    크레딧이 떨어지면 진행 상황을 보존한 채 종료한다.

    Args:
        chain: LangChain 체인.
        payload: 체인 입력.
        max_retries: 최대 시도 횟수.

    Returns:
        체인 결과.

    Raises:
        RuntimeError: 재시도 횟수를 넘었을 때.
    """
    for attempt in range(max_retries):
        try:
            return await chain.ainvoke(payload)
        except Exception as e:
            msg = str(e).lower()
            if "credit balance" in msg:
                logger.error("API 크레딧 소진! 충전 후 다시 실행하세요.")
                sys.exit(0)
            if any(k in msg for k in ["429", "529", "503", "overloaded", "rate_limit"]):
                wait = min(5 * (2**attempt), 60)
                logger.warning(f"API 과부하. {wait}초 대기 후 재시도...")
                await asyncio.sleep(wait)
            else:
                raise e
    raise RuntimeError("API 재시도 횟수 초과")


async def generate_synthetic_data_async(context_text: str, num_pairs: int, cat: str) -> list[dict]:
    """문서 묶음으로 교수자 요청과 어드바이저 답변을 만든다.

    Args:
        context_text: 참고 문서.
        num_pairs: 만들 쌍 수.
        cat: 원본 종류(공지·강의계획서·강의평).

    Returns:
        ``{"instruction", "output"}`` 목록.
    """
    llm = ChatAnthropic(model="claude-sonnet-5-5", max_tokens=8192)
    parser = JsonOutputParser(pydantic_object=QADataset)
    system_prompt = """당신은 대학 교수자의 수업 운영을 돕는 'AI Advisor'를 학습시키기 위한 고품질 Instruction 데이터 생성 전문가입니다.
[참고 문서]를 바탕으로, 교수자가 AI Advisor에게 실제로 요청할 법한 지시(instruction)와 AI Advisor의 답변(output) 쌍을 {num_pairs}개 만드세요.

[이번 문서에서 사용할 업무 유형]
{task_types}
쌍마다 위 유형 안에서 주제와 요청 방식을 서로 다르게 만드세요.

[업무 유형 설명]
- 출제 보조: 문서의 학습 주제·주차별 내용을 바탕으로 퀴즈 3~5문항(객관식 또는 단답형), 정답, 한두 문장 해설을 작성. 문서에 나온 범위 밖 내용은 출제하지 않음.
- 취약 개념·피드백 분석: 강의평가(또는 문서)에서 학생들이 어려워하는 지점을 찾아 정리하고, 보완할 과제 피드백 초안 또는 수업 개선 제안을 작성.
- 수업 준비 리포트: 주차별 목표나 공지 내용을 요약해, 수업에서 강조할 핵심 키워드 3~5개와 각 강조 포인트를 정리.

[instruction 규칙]
- 교수자가 직접 말하는 요청문으로 작성 (예: "…문항을 만들어 주세요").
- 문서 없이도 이해되도록 과목명·주차·공지 제목 등 맥락을 instruction에 구체적으로 포함. "이 문서", "위 내용", "이 수업", "이 과목" 같은 지시어 금지.

[output 규칙]
- 반드시 [참고 문서]에 근거. 문서에 없는 사실, 수치, 비율, 학생 수를 지어내지 말고, 강의평은 "일부 강의평에서는…"처럼 근거 범위만큼만 표현.
- 정중한 합니다체. 목록과 소제목으로 읽기 쉽게 구조화.
- 근거가 부족한 부분은 억지로 채우지 말고 "문서에서 확인되지 않는 부분"으로 명시.

{format_instructions}"""
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "[참고 문서]:\n{context}")]
    )
    chain = prompt | llm | parser

    try:
        res = await call_with_retry(
            chain,
            {
                "context": context_text,
                "num_pairs": num_pairs,
                "task_types": " / ".join(SOURCES[cat]["task_types"]),
                "format_instructions": parser.get_format_instructions(),
            },
        )
        return res.get("pairs", [])
    except Exception as e:
        logger.error(f"생성 중 오류: {e}")
        return []


async def validate_qa_batch_async(qa_pairs: list[dict], context_text: str) -> list[dict]:
    """만든 데이터가 문서에 근거하고 요청 유형에 맞는지 검수한다.

    Args:
        qa_pairs: 검수할 데이터.
        context_text: 근거 문서.

    Returns:
        통과한 데이터.
    """
    llm = ChatAnthropic(model="claude-haiku-5-5", max_tokens=4096)
    parser = JsonOutputParser(pydantic_object=JudgeBatchResult)

    system_prompt = """당신은 'AI Advisor' 학습 데이터의 품질을 검증하는 엄격한 평가자입니다.
[참고 문서]를 근거로 각 Q&A(instruction/output)를 평가하세요. 아래 중 하나라도 어기면 실패입니다.
1. 근거성: 답변의 사실·일정·평가 비율·수치가 참고 문서에 있는가? 문서에 없는 통계(퍼센트, 학생 수 등)나 사실을 지어냈거나, 강의평 의견 범위를 넘어 일반화했다면 실패.
2. 업무 적합성: 요청 유형에 맞는 결과물인가? 출제 보조는 문항·정답·해설이 모두 있고 정답이 문서 내용과 맞아야 함. 피드백·개선 제안은 근거가 된 문서 내용과 연결되어야 함. 리포트는 키워드와 강조 포인트가 있어야 함. (문서에 없는 일반적 교수법 조언은 사실로 단정하지 않는 한 허용)
3. 자립성: instruction이 문서 없이도 이해되는가? '이 수업', '이 문서'처럼 지시어만 있고 과목·주차 등 맥락이 없으면 실패.
4. 정보의 충분성 (학습 가치): 참고 문서가 '조회된 데이터가 없습니다' 등 내용이 비어있거나, 단순 행정 시스템의 UI 메뉴/항목명만 나열되어 있어 실질적인 교육/학사 안내 문맥(서술형 문장)이 없는 경우 실패 처리. 답변에 "텍스트가 불완전하게 인식", "확인되지 않는 부분만 있음"과 같이 문서의 결함이나 메타적인 오류를 언급해야만 하는 구조라면 실패.
입력과 같은 순서와 개수로 평가 결과를 반환하세요.
{format_instructions}"""
    human_prompt = "[참고 문서]:\n{context}\n\n[평가할 Q&A 리스트]:\n{pairs}"
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", human_prompt)])
    chain = prompt | llm | parser

    try:
        res = await call_with_retry(
            chain,
            {
                "context": context_text,
                "pairs": json.dumps(qa_pairs, ensure_ascii=False, indent=2),
                "format_instructions": parser.get_format_instructions(),
            },
        )
        return res.get("results", [])
    except Exception as e:
        logger.warning(f"검증 중 오류: {e}")
        return [None] * len(qa_pairs)


def get_source_category(file_name: str) -> str:
    """파일 이름으로 원본 종류를 정한다. 모르면 ``unknown``."""
    low = file_name.lower()
    for cat, conf in SOURCES.items():
        if any(match_word in low for match_word in conf["match"]):
            return cat
    return "unknown"


def extract_and_format_record(record: dict) -> str:
    """원본 레코드에서 본문을 찾고 메타데이터를 머리말로 붙인다.

    Args:
        record: 원본 JSONL 레코드.

    Returns:
        프롬프트용 문서. 본문이 없으면 빈 문자열.
    """
    body = ""
    for key in ["content", "text", "body", "article", "review"]:
        if key in record and isinstance(record[key], str) and record[key].strip():
            body = record[key].strip()
            break
    if not body:
        body = "\n".join(
            [str(v) for v in record.values() if isinstance(v, str) and len(str(v)) > 20]
        )
    if not body.strip():
        return ""
    meta = []
    for k in META_KEYS:
        v = record.get(k)
        if isinstance(v, (str, int)) and v and str(v).strip() not in body:
            meta.append(f"{k}: {str(v).strip()}")

    head = f"[{' | '.join(meta)}]\n" if meta else ""
    return head + body


def clean_text(text: str) -> str:
    """게시판 머리·꼬리(이전글, 조회수 등) 줄을 지운다."""
    return BOILERPLATE_LINE.sub("", text).strip()  # 찌꺼기 줄만 제거


def is_valid_chunk(text: str, cat: str) -> bool:
    """데이터를 만들 만한 문서인지 거른다.

    메뉴 경로, 항목 나열처럼 문장이 거의 없는 문서와 '조회된 데이터가 없습니다'가 반복되는
    강의계획서는 뺀다.

    Args:
        text: 문서.
        cat: 원본 종류.

    Returns:
        쓸 만하면 True.
    """
    if len(text) < 30 or len(re.findall(r"[가-힣a-zA-Z]", text)) < 15:
        return False
    if cat == "syllabi" and text.count("조회된 데이터가 없습니다") >= 2:
        return False
    if cat == "notices":
        if text.count(" > ") >= 2:  # 메뉴 경로형
            return False
        if len(re.findall(r"(니다|세요|해요|[.!?])", text)) < 2:  # 문장이 거의 없는 항목 나열형
            return False
    return True


def iter_file_batches():
    """원본 파일을 읽어 종류별로 문서를 일정 길이씩 묶는다.

    Returns:
        종류 → (파일 이름, 묶은 문서) 목록.
    """
    files = sorted(DATA_DIR.glob("**/*.jsonl"))
    batches_by_cat = {k: [] for k in SOURCES.keys()}

    for fp in files:
        cat = get_source_category(fp.name)
        if cat == "unknown":
            continue

        conf = SOURCES[cat]
        buf = []

        with open(fp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    text = clean_text(extract_and_format_record(record))
                    if not is_valid_chunk(text, cat):
                        continue

                    buf.append(text)
                    if len(buf) >= conf["group_size"]:
                        batches_by_cat[cat].append(("\n---\n".join(buf), fp.name, cat))
                        buf = []
                except json.JSONDecodeError:
                    continue
            if buf:
                batches_by_cat[cat].append(("\n---\n".join(buf), fp.name, cat))

    for cat in batches_by_cat:
        random.Random(7).shuffle(batches_by_cat[cat])

    return batches_by_cat


def source_done(cat: str, counts_dict: dict) -> bool:
    """원본 종류의 목표량을 채웠는지 확인한다. 시험 모드면 한 번만 시도한다.

    Args:
        cat: 원본 종류.
        counts_dict: 종류별 통과 개수.

    Returns:
        더 만들 필요가 없으면 True.
    """
    if TEST_MODE:
        return attempted[cat] >= 1
    return counts_dict[cat] >= SOURCES[cat]["target"]


async def process_batch(combined_text: str, file_name: str, cat: str, done_keys: set) -> None:
    """문서 묶음 하나를 생성·검수하고 통과한 데이터를 저장한다.

    Args:
        combined_text: 묶은 문서.
        file_name: 원본 파일 이름.
        cat: 원본 종류.
        done_keys: 처리를 마친 묶음 키.
    """
    doc_hash = hashlib.md5(combined_text.encode("utf-8")).hexdigest()
    record_key = f"{file_name}_batch::{doc_hash}"

    if not TEST_MODE and record_key in done_keys:
        return

    if source_done(cat, passed_counts):
        return

    attempted[cat] += 1
    num_pairs = 1 if TEST_MODE else SOURCES[cat]["pairs_per_batch"]

    logger.info(f"[{cat}] API 요청 중... (목표: {passed_counts[cat]}/{SOURCES[cat]['target']})")

    pairs = await generate_synthetic_data_async(combined_text, num_pairs=num_pairs, cat=cat)
    if not pairs:
        return

    results = await validate_qa_batch_async(pairs, combined_text)
    if len(results) != len(pairs) or any(r is None for r in results):
        logger.warning(f"[{cat}] 검증 실패 및 누락 - 묶음 스킵")
        return

    for pair, res in zip(pairs, results):
        instruction, output = (
            (pair.get("instruction") or "").strip(),
            (pair.get("output") or "").strip(),
        )
        if not instruction or not output:
            continue

        is_pass = res.get("pass", res.get("is_pass", False))
        out_data = {
            "category": cat,
            "source": file_name,
            "instruction": instruction,
            "output": output,
        }

        if is_pass:
            # 본 실행 중이면서 할당량을 다 채웠으면 파일에 안 씀
            if not TEST_MODE and passed_counts[cat] >= SOURCES[cat]["target"]:
                continue

            with open(VALIDATED_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(out_data, ensure_ascii=False) + "\n")
            passed_counts[cat] += 1
            if TEST_MODE:
                logger.info(f"테스트 통과]: {instruction[:30]}...")
        else:
            out_data["reject_reason"] = res.get("reason", "알 수 없음")
            with open(REJECTED_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(out_data, ensure_ascii=False) + "\n")

    if not TEST_MODE:
        with open(PROGRESS_PATH, "a", encoding="utf-8") as f:
            f.write(record_key + "\n")
        done_keys.add(record_key)


async def main():
    """이전 진행 상황을 읽고 종류별 목표까지 데이터를 만든다."""
    global passed_counts
    done_keys = set()

    if not TEST_MODE:
        if os.path.exists(PROGRESS_PATH):
            with open(PROGRESS_PATH, encoding="utf-8") as f:
                done_keys = set(f.read().splitlines())
        if VALIDATED_PATH.exists():
            with open(VALIDATED_PATH, encoding="utf-8") as f:
                for line in f:
                    try:
                        cat = json.loads(line).get("category", "unknown")
                        if cat in passed_counts:
                            passed_counts[cat] += 1
                    except json.JSONDecodeError:
                        pass

    logger.info(
        f"▶️ 모드: {'테스트(각 파일 1개씩)' if TEST_MODE else '본 실행(500개 목표)'} | 누적: {passed_counts}"
    )

    batches_by_cat = iter_file_batches()
    counts = {c: len(b) for c, b in batches_by_cat.items()}
    logger.info(f"소스별 생성된 전체 묶음 수: {counts}")

    empty = [c for c, b in batches_by_cat.items() if not b]
    if empty:
        logger.error(f"묶음이 0개인 소스: {empty} → SOURCES의 match를 실제 파일명에 맞게 고치세요")
        return

    def interleave():
        queues = {c: iter(b) for c, b in batches_by_cat.items()}
        while queues:
            for cat in list(queues):
                if source_done(cat, passed_counts):
                    del queues[cat]
                    continue
                try:
                    text, fname, _ = next(queues[cat])
                except StopIteration:
                    del queues[cat]
                    continue
                yield text, fname, cat

    stream = interleave()

    async def worker():
        for text, fname, cat in stream:
            await process_batch(text, fname, cat, done_keys)

    n_workers = 1 if TEST_MODE else CONCURRENCY
    await asyncio.gather(*(worker() for _ in range(n_workers)))

    logger.info(f"종료! 최종 누적 개수: {passed_counts}")


if __name__ == "__main__":
    asyncio.run(main())
