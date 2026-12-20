"""공지사항·강의계획서 검색 데이터 파이프라인을 한 번에 실행한다.

단계: crawl → preprocess → chunk → check → embed (→ --promote일 때만 운영 반영)

기존 스크립트(knowledge/crawlers, knowledge/preprocessing, knowledge/embeddings)를
지금 실행 중인 Python(sys.executable)으로 하나씩 호출한다. 경로는 실행 위치와 관계없이
이 파일이 있는 프로젝트 루트를 기준으로 한다.

데이터 보호:
    - 실행마다 knowledge/pipeline_runs/<실행ID>/ 작업 폴더를 만들고 모든 결과를 그 안에 쓴다.
    - crawl: 운영 원본을 작업 폴더로 복사한 뒤 크롤러가 복사본만 갱신한다(첨부파일도 작업 폴더).
    - preprocess·chunk: 결과를 작업 폴더에 쓰고 JSONL 무결성·중복 ID·필수 메타데이터를 검사한다.
    - check: 입력 형식 검사와 함께, 운영 VectorDB의 활성 데이터(공지·학기별 강의계획서)가 새
      입력에서 빠지지 않는지 검사한다. 원본이 없는 기존 VectorDB 데이터도 여기서 보호한다.
    - embed: 운영 DB를 일관되게 복사한 임시(staging) DB에만 색인하고, 결과를 검증한다.
      입력과 임베딩 설정이 운영 DB와 같으면 재색인하지 않는다.
    - promote(--promote): 운영 DB·원본·처리 결과를 백업한 뒤 교체하고, 실패하면 롤백한다.
    - state.json에 단계별 상태·시간·파일 해시를 기록하고 --resume으로 이어서 실행한다.

현재는 실제 사이트·모델로 검증하기 전이라 REAL_EXECUTION_ENABLED=False로 실제 실행을 막고
--dry-run만 허용한다. --dry-run은 계획을 출력하고 파일이 있는지만 읽는다.

예시:
    python run_pipeline.py --year 2026 --semester 2학기            # 전체 실행(운영 반영 없음)
    python run_pipeline.py --resume <실행ID> --promote               # 검증된 결과를 운영 반영
    python run_pipeline.py --dry-run --corpus notices --skip-crawl
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

# dry-run이 __pycache__ 같은 파일도 만들지 않게 한다.
sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parent

# 실제 사이트·모델로 한 번 검증한 뒤 True로 바꾼다. 그 전까지는 --dry-run만 허용한다.
REAL_EXECUTION_ENABLED = False

STAGES = ("crawl", "preprocess", "chunk", "check", "embed")
PROMOTE = "promote"
CORPORA = ("notices", "syllabi")
CORPUS_LABELS = {"notices": "공지사항", "syllabi": "강의계획서", "all": "전체"}
STAGE_LABELS = {
    "crawl": "크롤링",
    "preprocess": "전처리",
    "chunk": "청킹",
    "check": "입력 검사",
    "embed": "임베딩",
    PROMOTE: "운영 반영",
}
SEMESTERS = ("1학기", "2학기", "계절학기(하계)", "계절학기(동계)")
MIN_YEAR = 2000
MAX_YEAR = 2100

CRAWLERS_DIR = PROJECT_ROOT / "knowledge/crawlers"
SCRIPTS = {
    "crawl_notices": CRAWLERS_DIR / "crawl_knu_notices.py",
    "crawl_syllabi": CRAWLERS_DIR / "crawl_knu_syllabi.py",
    "preprocess_notices": PROJECT_ROOT / "knowledge/preprocessing/preprocess_notices.py",
    "preprocess_syllabi": PROJECT_ROOT / "knowledge/preprocessing/preprocess_syllabi.py",
    "chunk": PROJECT_ROOT / "knowledge/preprocessing/chunk_notices.py",
    "embed": PROJECT_ROOT / "knowledge/embeddings/embed_notices.py",
}

# 실행 작업 폴더·임시 DB·백업 위치. 모두 .gitignore 대상이다.
RUNS_DIR = PROJECT_ROOT / "knowledge/pipeline_runs"
STAGING_DB_DIR = PROJECT_ROOT / "knowledge/vectorstores/.staging"
BACKUPS_DIR = PROJECT_ROOT / "knowledge/backups"
LOCK_NAME = ".lock"

DEVICE_BATCH_SIZES = {"cpu": 8, "cuda": 64}
AUTO = "<auto>"
# 새 입력의 활성 청크가 운영 DB보다 이 비율 넘게 줄면 멈춘다.
MAX_ACTIVE_DROP = 0.3

# 자식 프로세스 출력이 Windows(cp949)에서 깨지거나 UnicodeEncodeError가 나지 않게 한다.
CHILD_ENV = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


class PipelineError(RuntimeError):
    """파이프라인 내부 작업이 실패했을 때. 이후 단계는 실행하지 않는다."""


@dataclass(frozen=True)
class CorpusPaths:
    """코퍼스의 운영 경로. collection은 embed_notices.py의 CORPUS_DEFAULTS와 같다."""

    raw: Path
    documents: Path
    chunks: Path
    db: Path
    collection: str


CORPUS_PATHS = {
    "notices": CorpusPaths(
        raw=PROJECT_ROOT / "knowledge/raw/notices/knu_notices_all.jsonl",
        documents=PROJECT_ROOT / "knowledge/processed/notices/knu_documents.jsonl",
        chunks=PROJECT_ROOT / "knowledge/processed/notices/knu_notice_chunks.jsonl",
        db=PROJECT_ROOT / "knowledge/vectorstores/knu_notice_bge_m3",
        collection="knu_notices_bge_m3_v1",
    ),
    "syllabi": CorpusPaths(
        raw=PROJECT_ROOT / "knowledge/raw/syllabi/knu_cs_syllabi.jsonl",
        documents=PROJECT_ROOT / "knowledge/processed/syllabi/knu_syllabus_documents.jsonl",
        chunks=PROJECT_ROOT / "knowledge/processed/syllabi/knu_syllabus_chunks.jsonl",
        db=PROJECT_ROOT / "knowledge/vectorstores/knu_syllabi_bge_m3",
        collection="knu_syllabi_bge_m3_v1",
    ),
}


@dataclass(frozen=True)
class WorkPaths:
    """실행 작업 폴더 안의 코퍼스별 경로."""

    root: Path
    raw: Path
    attachments: Path
    crawled: Path
    seed: Path
    crawl_status: Path
    crawl_report: Path
    documents: Path
    chunks: Path
    preservation: Path
    db_state: Path
    staging_check: Path
    staging_db: Path


def work_paths(run_dir: Path, corpus: str) -> WorkPaths:
    """``<run_dir>/<corpus>/`` 아래 작업 경로를 만든다(파일은 만들지 않는다)."""
    root = run_dir / corpus
    return WorkPaths(
        root=root,
        raw=root / "raw" / CORPUS_PATHS[corpus].raw.name,
        attachments=root / "raw" / "attachments",
        crawled=root / "crawled.jsonl",
        seed=root / "seed.json",
        crawl_status=root / "crawl_status.json",
        crawl_report=root / "crawl_report.json",
        documents=root / "documents.jsonl",
        chunks=root / "chunks.jsonl",
        preservation=root / "preservation.json",
        db_state=root / "db_state.json",
        staging_check=root / "staging_check.json",
        staging_db=STAGING_DB_DIR / f"{run_dir.name}-{corpus}-{CORPUS_PATHS[corpus].db.name}",
    )


@dataclass(frozen=True)
class Step:
    """실행할 작업 하나. 외부 명령(``command``) 또는 내부 작업(``action``) 중 하나다.

    Attributes:
        corpus: ``notices``·``syllabi``(운영 반영은 ``all``).
        stage: ``STAGES`` 또는 ``promote``.
        command: 외부 명령 인자 목록(shell을 거치지 않는다). 내부 작업이면 빈 튜플.
        label: 같은 단계 안의 세부 작업 이름.
        action: 내부 작업 함수. 건수 등 요약 dict를 돌려줄 수 있고, 실패하면 PipelineError.
            요약에 ``skip_remaining_stage``가 있으면 같은 코퍼스·단계의 남은 작업을 건너뛴다.
        inputs: 실행 전에 있어야 하는 파일.
        outputs: 이 작업이 만들거나 바꾸는 파일.
        env: 자식 프로세스에 더할 환경 변수.
        notes: 계획 출력 때 함께 보여줄 안내.
    """

    corpus: str
    stage: str
    command: tuple[str, ...] = ()
    label: str = ""
    action: Callable[[], dict | None] | None = field(default=None, compare=False)
    inputs: tuple[Path, ...] = ()
    outputs: tuple[Path, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    @property
    def title(self) -> str:
        """``공지사항 · 크롤링(crawl) — 결과 검증`` 형식의 제목."""
        base = f"{CORPUS_LABELS[self.corpus]} · {STAGE_LABELS[self.stage]}({self.stage})"
        return f"{base} — {self.label}" if self.label else base

    @property
    def key(self) -> str:
        """state.json에서 작업을 찾는 키."""
        return f"{self.corpus}/{self.stage}/{self.label or 'run'}"


@dataclass(frozen=True)
class Plan:
    """실행 계획.

    Attributes:
        run_id: 실행 ID(시각 기반, 겹치면 번호를 붙인다).
        run_dir: 이번 실행의 작업 폴더.
        corpora: 대상 코퍼스.
        stages: 실행할 단계(--promote면 마지막에 promote).
        device: 임베딩 장치(``cpu``·``cuda``·``<auto>``).
        batch_size: 임베딩 배치 크기(``<auto>``면 실행 시 결정).
        steps: 실행 순서대로 정렬한 작업.
    """

    run_id: str
    run_dir: Path
    corpora: tuple[str, ...]
    stages: tuple[str, ...]
    device: str
    batch_size: str
    steps: tuple[Step, ...]


# ============================================================
# CLI
# ============================================================

# state.json에 저장해 --resume 때 같은 계획을 다시 만드는 옵션
PLAN_OPTIONS = (
    "corpus",
    "year",
    "semester",
    "min_date",
    "skip_crawl",
    "from_stage",
    "check_only",
    "device",
    "offline",
    "promote",
)


def build_parser() -> argparse.ArgumentParser:
    """명령줄 파서를 만든다."""
    parser = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description="공지사항·강의계획서 크롤링 → 전처리 → 청킹 → 입력 검사 → 임베딩",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "예:\n"
            "  python run_pipeline.py --year 2026 --semester 2학기\n"
            "  python run_pipeline.py --resume <실행ID> --promote\n"
            "현재는 실제 실행 전 검증을 위해 --dry-run만 허용합니다."
        ),
    )
    parser.add_argument(
        "--corpus",
        choices=("all", *CORPORA),
        default="all",
        help="대상 데이터 (기본: all)",
    )
    parser.add_argument("--year", type=int, help="강의계획서 개설연도 (강의계획서 크롤링 시 필수)")
    parser.add_argument(
        "--semester",
        choices=SEMESTERS,
        help="강의계획서 개설학기 (강의계획서 크롤링 시 필수)",
    )
    parser.add_argument(
        "--min-date",
        help="공지 수집 기준일 YYYY-MM-DD (생략하면 크롤러 기본값 2021-01-01)",
    )
    parser.add_argument(
        "--skip-crawl",
        action="store_true",
        help="크롤링을 건너뛰고 기존 원본으로 전처리부터 실행 (--from-stage preprocess와 같음)",
    )
    parser.add_argument(
        "--from-stage",
        choices=STAGES,
        help="이 단계부터 실행. 새 실행이면 앞 단계 결과로 운영 파일을, --resume이면 그 실행의 "
        "앞 단계 결과를 쓴다",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="입력 검사(check)까지만 실행하고 임베딩은 하지 않음",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="실행 계획만 출력. 파일·데이터·네트워크·모델을 건드리지 않음",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        help="임베딩 장치 (기본: auto — 실행 시 CUDA를 감지)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="임베딩 모델을 캐시에서만 읽음 (HF_HUB_OFFLINE=1)",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="검증을 통과한 결과를 백업 후 운영 데이터·VectorDB에 반영 (실패 시 롤백). "
        "--resume과 함께 쓸 때도 매번 직접 붙여야 하며 이전 실행에서 물려받지 않음",
    )
    parser.add_argument(
        "--resume",
        metavar="RUN_ID",
        help="이 실행을 이어서 실행. 유효한 완료 단계는 재사용 (--from-stage·--promote·"
        "--dry-run만 함께 쓸 수 있음)",
    )
    return parser


def parse_min_date(value: str) -> date:
    """``YYYY-MM-DD`` 문자열을 날짜로 바꾼다.

    Raises:
        ValueError: 형식이 틀렸을 때.
    """
    return datetime.strptime(value, "%Y-%m-%d").date()


def selected_corpora(args: argparse.Namespace) -> tuple[str, ...]:
    """대상 코퍼스를 실행 순서대로 돌려준다."""
    return CORPORA if args.corpus == "all" else (args.corpus,)


def selected_stages(args: argparse.Namespace) -> tuple[str, ...]:
    """옵션에 따라 실행할 단계를 순서대로 돌려준다. 옵션 검증 후에 호출한다."""
    start = "preprocess" if args.skip_crawl else (args.from_stage or STAGES[0])
    end = "check" if args.check_only else STAGES[-1]
    stages = STAGES[STAGES.index(start) : STAGES.index(end) + 1]
    return (*stages, PROMOTE) if getattr(args, "promote", False) else stages


def validate_resume_args(args: argparse.Namespace) -> list[str]:
    """--resume과 함께 쓸 수 없는 옵션을 찾는다."""
    if not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._-]*", args.resume):
        return [f"--resume 값이 올바른 실행 ID가 아닙니다: {args.resume}"]
    defaults = build_parser().parse_args([])
    conflicts = [
        "--" + name.replace("_", "-")
        for name in PLAN_OPTIONS
        if name not in {"from_stage", "promote"} and getattr(args, name) != getattr(defaults, name)
    ]
    if conflicts:
        return [
            f"--resume은 이전 실행의 옵션을 그대로 씁니다. {', '.join(conflicts)}는 함께 쓸 수 "
            "없습니다(--from-stage·--promote·--dry-run만 가능)."
        ]
    return []


def validate_args(args: argparse.Namespace, today: date | None = None) -> list[str]:
    """옵션 조합을 실행 전에 검사한다. 파일이나 네트워크는 보지 않는다.

    Args:
        args: 파싱한 옵션(--resume이면 이전 실행 옵션을 합친 값).
        today: 오늘 날짜(테스트용). 생략하면 실제 오늘.

    Returns:
        오류 메시지 목록. 비었으면 통과.
    """
    errors: list[str] = []
    today = today or date.today()

    if args.skip_crawl and args.from_stage:
        errors.append(
            "--skip-crawl과 --from-stage는 함께 쓸 수 없습니다. "
            "--skip-crawl은 --from-stage preprocess와 같습니다."
        )
        return errors
    if args.check_only and args.from_stage == "embed":
        errors.append("--check-only와 --from-stage embed를 함께 쓰면 실행할 단계가 없습니다.")
        return errors
    if getattr(args, "promote", False) and args.check_only:
        errors.append("--promote는 임베딩까지 끝난 결과만 반영합니다. --check-only와 함께 쓸 수 없습니다.")
        return errors

    corpora = selected_corpora(args)
    stages = selected_stages(args)
    crawling = "crawl" in stages
    embedding = "embed" in stages

    # 강의계획서 크롤링 옵션
    if args.year is not None and not MIN_YEAR <= args.year <= MAX_YEAR:
        errors.append(f"--year는 {MIN_YEAR}~{MAX_YEAR} 사이여야 합니다: {args.year}")
    syllabus_options = [
        name
        for name, value in (("--year", args.year), ("--semester", args.semester))
        if value is not None
    ]
    if "syllabi" not in corpora and syllabus_options:
        errors.append(
            f"{', '.join(syllabus_options)}는 강의계획서 옵션입니다. "
            "--corpus notices에서는 쓸 수 없습니다."
        )
    elif not crawling and syllabus_options:
        errors.append(
            f"{', '.join(syllabus_options)}는 강의계획서 크롤링에만 쓰입니다. "
            "크롤링을 건너뛰는 실행에서는 빼세요."
        )
    elif "syllabi" in corpora and crawling:
        missing = [
            name
            for name, value in (("--year", args.year), ("--semester", args.semester))
            if value is None
        ]
        if missing:
            errors.append(
                f"강의계획서를 크롤링하려면 {' '.join(missing)}를 지정해야 합니다 "
                f"(예: --year {today.year} --semester 2학기). "
                "공지사항만 실행하려면 --corpus notices, 크롤링을 건너뛰려면 --skip-crawl을 쓰세요."
            )

    # 공지 크롤링 옵션
    if args.min_date is not None:
        if "notices" not in corpora:
            errors.append("--min-date는 공지사항 옵션입니다. --corpus syllabi에서는 쓸 수 없습니다.")
        elif not crawling:
            errors.append(
                "--min-date는 공지 크롤링에만 쓰입니다. 크롤링을 건너뛰는 실행에서는 빼세요."
            )
        else:
            try:
                min_date = parse_min_date(args.min_date)
            except ValueError:
                errors.append(f"--min-date는 YYYY-MM-DD 형식이어야 합니다: {args.min_date}")
            else:
                if min_date > today:
                    errors.append(f"--min-date가 오늘({today:%Y-%m-%d})보다 뒤입니다: {args.min_date}")

    # 임베딩 옵션
    embed_options = [
        name
        for name, used in (("--device", args.device is not None), ("--offline", args.offline))
        if used
    ]
    if embed_options and not embedding:
        errors.append(
            f"{', '.join(embed_options)}는 임베딩(embed) 단계 옵션입니다. "
            "--check-only 실행에서는 빼세요."
        )

    return errors


def plan_options(args: argparse.Namespace) -> dict:
    """state.json에 저장할 계획 옵션."""
    return {name: getattr(args, name, None) for name in PLAN_OPTIONS}


# ============================================================
# 실행 ID·작업 폴더·잠금
# ============================================================


def make_run_id(now: datetime | None = None) -> str:
    """시각 기반 실행 ID(``YYYYmmdd-HHMMSS``)를 만든다."""
    return (now or datetime.now()).strftime("%Y%m%d-%H%M%S")


def _run_id_candidates(base: str):
    yield base
    number = 2
    while True:
        yield f"{base}-{number}"
        number += 1


def choose_run_id(base: str | None = None, runs_dir: Path | None = None) -> str:
    """아직 쓰이지 않은 실행 ID를 고른다. 폴더는 만들지 않는다(dry-run용)."""
    runs_dir = runs_dir or RUNS_DIR
    for candidate in _run_id_candidates(base or make_run_id()):
        if not (runs_dir / candidate).exists():
            return candidate
    raise AssertionError("unreachable")


def allocate_run_dir(base: str | None = None, runs_dir: Path | None = None) -> tuple[str, Path]:
    """실행 작업 폴더를 새로 만든다. 같은 이름이 있으면 ``-2``, ``-3``…을 붙인다.

    ``mkdir(exist_ok=False)``로 만들므로 두 실행이 동시에 같은 ID를 잡을 수 없다.

    Returns:
        (실행 ID, 작업 폴더).
    """
    runs_dir = runs_dir or RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)
    for candidate in _run_id_candidates(base or make_run_id()):
        path = runs_dir / candidate
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return candidate, path
    raise AssertionError("unreachable")


def acquire_lock(run_id: str) -> Path:
    """다른 파이프라인 실행과 겹치지 않도록 잠금 파일을 만든다.

    Raises:
        PipelineError: 이미 다른 실행이 잠금을 잡고 있을 때.
    """
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    lock = RUNS_DIR / LOCK_NAME
    payload = {"run_id": run_id, "pid": os.getpid(), "started_at": _now()}
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        try:
            holder = lock.read_text(encoding="utf-8")
        except OSError:
            holder = "(읽지 못함)"
        raise PipelineError(
            f"다른 파이프라인이 실행 중입니다: {holder}\n"
            f"  실행 중인 것이 없다면 {display_path(lock)} 파일을 지우고 다시 실행하세요."
        ) from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False)
    return lock


def release_lock(lock: Path) -> None:
    """잠금 파일을 지운다."""
    try:
        lock.unlink()
    except FileNotFoundError:
        pass


# ============================================================
# 공용 도구
# ============================================================


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_raw_store():
    """크롤러와 같은 ``raw_store`` 모듈을 불러온다(실제 실행 때만 호출)."""
    crawlers = str(CRAWLERS_DIR)
    if crawlers not in sys.path:
        sys.path.insert(0, crawlers)
    import raw_store

    return raw_store


@functools.lru_cache(maxsize=1)
def load_embed_module():
    """embed_notices.py를 불러온다. 모듈 최상단은 표준 라이브러리만 쓰므로 모델을 불러오지 않는다."""
    spec = importlib.util.spec_from_file_location("embed_notices_for_pipeline", SCRIPTS["embed"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def file_sha256(path: Path) -> str:
    """파일 SHA-256."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def path_fingerprint(path: Path) -> str | None:
    """파일은 SHA-256, 폴더는 ``dir:<파일 목록(경로·크기·수정 시각) 해시>``, 없으면 None.

    폴더(첨부파일·임시 DB)는 내용을 모두 읽지 않고 파일 목록으로 변경 여부를 판단한다.
    """
    if path.is_file():
        return file_sha256(path)
    if path.is_dir():
        listing = json.dumps(db_fingerprint(path), ensure_ascii=False).encode("utf-8")
        return f"dir:{hashlib.sha256(listing).hexdigest()}"
    return None


def write_json(path: Path, payload) -> None:
    """JSON을 원자적으로 저장한다."""
    load_raw_store().write_json_atomic(path, payload)


def read_json(path: Path) -> dict:
    """JSON 파일을 읽는다.

    Raises:
        PipelineError: 없거나 깨졌을 때.
    """
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"{display_path(Path(path))}을 읽지 못했습니다: {exc}") from exc


def _preview(items: Sequence[str], limit: int = 5) -> str:
    items = list(items)
    shown = ", ".join(str(item) for item in items[:limit])
    return shown + (f" 외 {len(items) - limit}개" if len(items) > limit else "")


def _read_records(path: Path, what: str) -> list[dict]:
    rs = load_raw_store()
    try:
        return rs.read_jsonl(path)
    except (OSError, rs.RawDataError) as exc:
        raise PipelineError(f"{what}을 읽지 못했습니다: {exc}") from exc


# ============================================================
# crawl: 운영 원본 복사·수집 결과 검증
# ============================================================


def seed_work_raw(corpus: str, work: WorkPaths) -> dict:
    """운영 원본을 검증한 뒤 작업 폴더로 복사한다. 운영 원본은 읽기만 한다.

    다시 실행할 때 이전 시도의 첨부파일·임시 수집 파일이 섞이지 않도록 먼저 지운다.

    Returns:
        복사 기록(``seed.json``에도 저장).

    Raises:
        PipelineError: 운영 원본이 손상됐거나 필수 필드가 없거나 복사본이 다를 때.
    """
    rs = load_raw_store()
    production = CORPUS_PATHS[corpus].raw
    seed: dict = {
        "corpus": corpus,
        "production_raw": str(production),
        "production_exists": production.exists(),
        "production_db_exists": CORPUS_PATHS[corpus].db.exists(),
        "created_at": _now(),
    }
    for leftover in (work.attachments, work.crawled, work.crawl_status, work.crawl_report):
        if leftover.is_dir():
            shutil.rmtree(leftover)
        elif leftover.exists():
            leftover.unlink()
    work.raw.parent.mkdir(parents=True, exist_ok=True)
    if production.exists():
        records = _read_records(production, "운영 원본")
        if corpus == "notices":
            issues = rs.validate_notices(records)
            if issues:
                raise PipelineError(f"운영 원본 필수 필드 오류: {_preview(issues)}")
        sha256 = file_sha256(production)
        shutil.copy2(production, work.raw)
        if file_sha256(work.raw) != sha256:
            raise PipelineError("작업 폴더 복사본이 운영 원본과 다릅니다")
        seed.update(
            records=len(records),
            sha256=sha256,
            without_key=rs.count_without_key(records, corpus),
        )
        print(f"  운영 원본 {len(records)}줄을 작업 폴더로 복사했습니다 (운영 원본은 그대로).")
    else:
        if work.raw.exists():
            work.raw.unlink()
        seed.update(records=0, sha256=None, without_key=0)
        if corpus == "notices":
            print("  [경고] 운영 공지 원본이 없습니다. 기준일 이후 공지를 모두 새로 수집합니다.")
        else:
            print("  [경고] 운영 강의계획서 원본이 없습니다. 이번 수집 결과로 새 원본을 만듭니다.")
        if seed["production_db_exists"]:
            print(
                f"  [경고] 운영 VectorDB({display_path(CORPUS_PATHS[corpus].db)})에는 원본 없이 "
                "색인된 데이터가 있습니다. check 단계의 보존 검사가 이 데이터를 지킵니다."
            )
    write_json(work.seed, seed)
    return {"records": seed["records"], "production_exists": seed["production_exists"]}


def verify_crawl_result(corpus: str, work: WorkPaths) -> dict:
    """크롤링 후 작업 폴더의 병합 원본을 검증하고 건수 보고서를 남긴다.

    확인 항목: 크롤러 상태(ok), 실행 중 운영 원본 변경 여부, JSONL 파싱, 필수 필드,
    빈 결과, 기존 데이터 누락, 중복.

    Returns:
        건수 요약(``crawl_report.json``에는 전체 보고서).

    Raises:
        PipelineError: 검증에 실패했을 때. 운영 데이터는 바꾸지 않는다.
    """
    rs = load_raw_store()
    seed = read_json(work.seed)

    status = rs.read_status(work.crawl_status)
    if status is None:
        raise PipelineError("크롤러 상태 파일이 없습니다. 크롤러가 비정상 종료됐을 수 있습니다")
    if status.get("status") != rs.STATUS_OK:
        reason = status.get("reason") or "사유 없음"
        raise PipelineError(f"크롤러 상태가 '{status.get('status')}'입니다: {reason}")

    production = CORPUS_PATHS[corpus].raw
    before: list[dict] = []
    if seed.get("production_exists"):
        if not production.exists() or file_sha256(production) != seed.get("sha256"):
            raise PipelineError("실행 중에 운영 원본이 바뀌었습니다. 다시 실행하세요")
        before = _read_records(production, "운영 원본")

    if not work.raw.exists():
        raise PipelineError(f"수집 결과 파일이 없습니다: {display_path(work.raw)}")
    try:
        after = rs.read_jsonl(work.raw)
    except (OSError, rs.RawDataError) as exc:
        raise PipelineError(f"수집 결과가 손상됐습니다: {exc}") from exc
    if not after:
        raise PipelineError("수집 결과가 비었습니다")

    if corpus == "notices":
        issues = rs.validate_notices(after)
        if issues:
            raise PipelineError(f"수집 결과 필수 필드 오류: {_preview(issues)}")
        comparison = rs.compare_notices(before, after)
        failed = int((status.get("stats") or {}).get("failed", 0))
    else:
        if rs.count_without_key(after, corpus) > rs.count_without_key(before, corpus):
            raise PipelineError("강좌번호가 없는 레코드가 새로 생겼습니다")
        comparison = rs.compare_syllabi(before, after)
        failed = int((status.get("counts") or {}).get("failed", 0))
        if comparison.duplicates:
            raise PipelineError(f"병합 결과에 중복 강좌가 {comparison.duplicates}개 있습니다")
    if comparison.lost:
        raise PipelineError(
            f"기존 데이터 {len(comparison.lost)}건이 병합 결과에서 사라졌습니다: "
            f"{_preview(comparison.lost)}"
        )

    summary = {**comparison.to_dict(), "failed": failed}
    summary.pop("lost")
    write_json(
        work.crawl_report,
        {
            "corpus": corpus,
            "production_raw": str(production),
            "work_raw": str(work.raw),
            "comparison": comparison.to_dict(),
            "failed": failed,
            "crawler_status": status,
            "verified_at": _now(),
        },
    )
    print(
        f"  기존 {comparison.before}줄 → 병합 {comparison.after}줄 "
        f"(신규 {comparison.new}, 수정 {comparison.updated}, 유지 {comparison.unchanged}, "
        f"중복 {comparison.duplicates}, 실패 {failed})"
    )
    return summary


# ============================================================
# preprocess·chunk 결과 검증
# ============================================================


def validate_documents(corpus: str, raw: Path, documents: Path) -> dict:
    """전처리 입력(원본)과 출력(문서)의 무결성을 검사한다.

    확인 항목: 두 JSONL의 파싱, 빈 결과, document_id 중복·누락, text 누락,
    필수 메타데이터(post_id·url·title), 보고서 건수 일치.

    Returns:
        건수 요약.

    Raises:
        PipelineError: 하나라도 맞지 않을 때.
    """
    source = _read_records(raw, "전처리 입력")
    if not source:
        raise PipelineError("전처리 입력이 비었습니다")
    records = _read_records(documents, "전처리 결과")
    if not records:
        raise PipelineError("전처리 결과가 비었습니다")
    problems: list[str] = []
    ids: set[str] = set()
    duplicates = 0
    posts: set[str] = set()
    sources: Counter[str] = Counter()
    for number, record in enumerate(records, 1):
        document_id = str(record.get("document_id") or "").strip()
        metadata = record.get("metadata")
        if not document_id:
            problems.append(f"{number}번째 문서: document_id 없음")
        elif document_id in ids:
            duplicates += 1
        ids.add(document_id)
        if not isinstance(record.get("text"), str) or not record["text"].strip():
            problems.append(f"{number}번째 문서: text 없음")
        if not isinstance(metadata, dict):
            problems.append(f"{number}번째 문서: metadata 없음")
            continue
        for name in ("post_id", "url", "title"):
            if not str(metadata.get(name) or "").strip():
                problems.append(f"{number}번째 문서: metadata.{name} 없음")
        posts.add(str(metadata.get("post_id")))
        sources[str(metadata.get("source_type") or "unknown")] += 1
    if duplicates:
        problems.append(f"중복 document_id {duplicates}개")
    report = documents.with_suffix(".report.json")
    if report.exists() and read_json(report).get("documents") not in (None, len(records)):
        problems.append("보고서의 문서 수와 실제 문서 수가 다릅니다")
    if problems:
        raise PipelineError(f"전처리 결과 검증 실패: {_preview(problems)}")
    summary = {
        "input_records": len(source),
        "documents": len(records),
        "posts": len(posts),
        "source_types": dict(sources),
    }
    print(
        f"  원본 {len(source)}건 → 문서 {len(records)}건 "
        f"({'게시글' if corpus == 'notices' else '강좌'} {len(posts)}개)"
    )
    return summary


def validate_chunks(corpus: str, documents: Path, chunks: Path) -> dict:
    """청킹 결과의 무결성을 검사한다.

    확인 항목: JSONL 파싱, 빈 결과, chunk_id 중복, 필수 필드(chunk_id·document_id·chunk_text),
    필수 메타데이터(post_id·url), content_hash 일치, 메타데이터 값 형식,
    문서에 없는 document_id, 본문이 있는데 청크가 없는 문서, 보고서 건수 일치.

    Returns:
        건수 요약.

    Raises:
        PipelineError: 하나라도 맞지 않을 때.
    """
    document_records = _read_records(documents, "청킹 입력")
    document_ids = {str(record.get("document_id")) for record in document_records}
    with_text = {
        str(record.get("document_id"))
        for record in document_records
        if str(record.get("text") or "").strip()
    }
    records = _read_records(chunks, "청킹 결과")
    if not records:
        raise PipelineError("청킹 결과가 비었습니다")
    problems: list[str] = []
    ids: set[str] = set()
    duplicates = 0
    chunked: set[str] = set()
    posts: set[str] = set()
    for number, record in enumerate(records, 1):
        for name in ("chunk_id", "document_id", "chunk_text"):
            if not isinstance(record.get(name), str) or not record[name].strip():
                problems.append(f"{number}번째 청크: {name} 없음")
        chunk_id = str(record.get("chunk_id"))
        if chunk_id in ids:
            duplicates += 1
        ids.add(chunk_id)
        text = str(record.get("chunk_text") or "")
        if record.get("content_hash") != hashlib.sha256(text.encode("utf-8")).hexdigest():
            problems.append(f"{number}번째 청크: content_hash 불일치")
        document_id = str(record.get("document_id"))
        if document_id not in document_ids:
            problems.append(f"{number}번째 청크: 문서에 없는 document_id")
        chunked.add(document_id)
        metadata = record.get("metadata")
        if not isinstance(metadata, dict):
            problems.append(f"{number}번째 청크: metadata 없음")
            continue
        for name in ("post_id", "url"):
            if not str(metadata.get(name) or "").strip():
                problems.append(f"{number}번째 청크: metadata.{name} 없음")
        if any(not isinstance(value, (str, int, float, bool)) for value in metadata.values()):
            problems.append(f"{number}번째 청크: metadata 값은 문자열·숫자·불리언만 가능")
        posts.add(str(metadata.get("post_id")))
    if duplicates:
        problems.append(f"중복 chunk_id {duplicates}개")
    unchunked = with_text - chunked
    if unchunked:
        problems.append(f"본문이 있는데 청크가 없는 문서 {len(unchunked)}개")
    report = chunks.with_suffix(".report.json")
    if report.exists() and read_json(report).get("chunks") not in (None, len(records)):
        problems.append("보고서의 청크 수와 실제 청크 수가 다릅니다")
    if problems:
        raise PipelineError(f"청킹 결과 검증 실패: {_preview(problems)}")
    print(f"  문서 {len(document_records)}건 → 청크 {len(records)}개 (출처 {len(posts)}개)")
    return {"documents": len(document_records), "chunks": len(records), "posts": len(posts)}


# ============================================================
# VectorDB: 읽기 전용 요약·보존 검사·일관된 복사
# ============================================================


def read_db_summary(db_dir: Path, collection: str, include_ids: bool = False) -> dict:
    """ChromaDB를 sqlite 읽기 전용으로 열어 요약한다. chromadb로 열지 않으므로 DB를 바꾸지 않는다.

    Returns:
        ``exists``, ``metadata``(컬렉션), ``total``, ``active``, ``post_ids``(활성 출처),
        ``terms``(활성 청크의 연도/학기별 수), ``ids``(include_ids일 때 활성 chunk_id).

    Raises:
        PipelineError: sqlite가 손상됐거나 컬렉션이 없을 때.
    """
    database = Path(db_dir) / "chroma.sqlite3"
    if not database.is_file():
        return {
            "exists": False,
            "metadata": {},
            "total": 0,
            "active": 0,
            "post_ids": [],
            "terms": {},
        }
    try:
        connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise PipelineError(f"VectorDB를 열지 못했습니다({display_path(database)}): {exc}") from exc
    try:
        row = connection.execute(
            "select id from collections where name = ?", (collection,)
        ).fetchone()
        if row is None:
            raise PipelineError(f"VectorDB에 컬렉션 {collection}이 없습니다: {display_path(db_dir)}")
        metadata = {
            key: next((v for v in values if v is not None), None)
            for key, *values in connection.execute(
                "select key, str_value, int_value, float_value, bool_value "
                "from collection_metadata where collection_id = ?",
                (row[0],),
            )
        }
        rows = connection.execute(
            """
            select e.embedding_id,
                   max(case when m.key = 'active' then m.bool_value end),
                   max(case when m.key = 'post_id' then m.string_value end),
                   max(case when m.key = 'year' then m.string_value end),
                   max(case when m.key = 'semester' then m.string_value end)
            from embeddings e
            join segments s on s.id = e.segment_id and s.scope = 'METADATA'
            left join embedding_metadata m
                   on m.id = e.id and m.key in ('active', 'post_id', 'year', 'semester')
            where s.collection = ?
            group by e.id
            """,
            (row[0],),
        ).fetchall()
    except sqlite3.Error as exc:
        raise PipelineError(f"VectorDB를 읽지 못했습니다({display_path(database)}): {exc}") from exc
    finally:
        connection.close()
    active = [r for r in rows if r[1]]
    terms = Counter(f"{r[3]}/{r[4]}" for r in active if r[3] or r[4])
    summary = {
        "exists": True,
        "metadata": metadata,
        "total": len(rows),
        "active": len(active),
        "post_ids": sorted({r[2] for r in active if r[2]}),
        "terms": dict(terms),
    }
    if include_ids:
        summary["ids"] = sorted(r[0] for r in active)
    return summary


def chunks_summary(chunks: Path) -> dict:
    """청크 JSONL을 DB 요약과 같은 형식으로 요약한다."""
    records = _read_records(chunks, "청크")
    terms = Counter()
    for record in records:
        metadata = record.get("metadata") or {}
        if metadata.get("year") or metadata.get("semester"):
            terms[f"{metadata.get('year')}/{metadata.get('semester')}"] += 1
    return {
        "active": len(records),
        "post_ids": sorted({str((r.get("metadata") or {}).get("post_id")) for r in records}),
        "terms": dict(terms),
        "sha256": file_sha256(chunks),
    }


def preservation_problems(baseline: dict, current: dict) -> list[str]:
    """운영 DB의 활성 데이터가 새 입력/색인에서 빠지는지 검사한다.

    - 운영 DB에서 검색되던 출처(공지 post_id·강좌)가 새 입력에 하나라도 없으면 문제.
    - 운영 DB의 연도/학기 묶음이 새 입력에 하나도 없으면 문제(원본 없는 학기 데이터 보호).
    - 활성 청크가 MAX_ACTIVE_DROP 넘게 줄면 문제.
    """
    if not baseline.get("exists") or not baseline.get("active"):
        return []
    problems: list[str] = []
    lost_terms = sorted(term for term in baseline.get("terms", {}) if term not in current["terms"])
    if lost_terms:
        problems.append(
            f"운영 VectorDB의 {_preview(lost_terms)} 데이터가 새 입력에 없습니다. 해당 학기를 "
            "먼저 수집해 원본에 포함하세요"
        )
    lost_posts = sorted(set(baseline["post_ids"]) - set(current["post_ids"]))
    if lost_posts:
        problems.append(
            f"운영 VectorDB에서 검색되던 출처 {len(lost_posts)}개가 새 입력에 없습니다: "
            f"{_preview(lost_posts)}"
        )
    if current["active"] < baseline["active"] * (1 - MAX_ACTIVE_DROP):
        problems.append(
            f"활성 청크가 {baseline['active']}개 → {current['active']}개로 "
            f"{MAX_ACTIVE_DROP:.0%} 넘게 줄어듭니다"
        )
    return problems


def _baseline_counts(summary: dict) -> dict:
    return {
        "exists": summary.get("exists", True),
        "active": summary["active"],
        "posts": len(summary["post_ids"]),
        "terms": summary["terms"],
    }


def check_preservation(corpus: str, chunks: Path, work: WorkPaths) -> dict:
    """색인 전: 새 청크 입력이 운영 VectorDB의 활성 데이터를 모두 포함하는지 검사한다.

    Raises:
        PipelineError: 운영 데이터가 빠지거나 크게 줄 때.
    """
    paths = CORPUS_PATHS[corpus]
    baseline = read_db_summary(paths.db, paths.collection)
    current = chunks_summary(chunks)
    problems = preservation_problems(baseline, current)
    report = {
        "corpus": corpus,
        "production_db": _baseline_counts(baseline),
        "input": _baseline_counts({**current, "exists": True}),
        "problems": problems,
        "checked_at": _now(),
    }
    write_json(work.preservation, report)
    if problems:
        raise PipelineError("기존 VectorDB 보존 검사 실패: " + " / ".join(problems))
    if baseline["exists"]:
        print(
            f"  운영 DB 활성 {baseline['active']}개(출처 {len(baseline['post_ids'])}) → "
            f"새 입력 {current['active']}개(출처 {len(current['post_ids'])}): 기존 데이터 모두 포함"
        )
    else:
        print("  운영 VectorDB가 없습니다. 새로 만듭니다.")
    return {"production_active": baseline["active"], "input_active": current["active"]}


def db_fingerprint(db_dir: Path) -> list[list]:
    """DB 폴더의 (상대 경로, 크기, 수정 시각) 목록. 복사 중 변경 여부를 판단한다."""
    return sorted(
        [item.relative_to(db_dir).as_posix(), item.stat().st_size, item.stat().st_mtime_ns]
        for item in db_dir.rglob("*")
        if item.is_file()
    )


def copy_db_consistently(source: Path, target: Path, attempts: int = 3) -> list[list]:
    """운영 DB 폴더를 복사한다. 복사 전후로 파일이 바뀌면(사용 중) 다시 시도하고 결국 실패한다.

    Returns:
        복사한 시점의 운영 DB 지문.

    Raises:
        PipelineError: 계속 바뀌거나 복사본 sqlite 검사가 실패할 때.
    """
    for _ in range(attempts):
        before = db_fingerprint(source)
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
        if db_fingerprint(source) == before:
            break
        time.sleep(1)
    else:
        shutil.rmtree(target, ignore_errors=True)
        raise PipelineError(
            "운영 VectorDB가 복사 중에 계속 바뀝니다. 서버나 다른 색인 작업을 멈춘 뒤 다시 실행하세요"
        )
    copied = sorted([rel, size] for rel, size, _ in db_fingerprint(target))
    if copied != sorted([rel, size] for rel, size, _ in before):
        raise PipelineError("임시 DB 복사본이 운영 DB와 다릅니다")
    try:
        connection = sqlite3.connect(target / "chroma.sqlite3")
        try:
            result = connection.execute("pragma quick_check").fetchone()[0]
        finally:
            connection.close()
    except sqlite3.Error as exc:
        result = str(exc)
    if result != "ok":
        raise PipelineError(f"운영 VectorDB sqlite 검사 실패: {result}")
    return before


def _same_embedding_settings(metadata: dict) -> bool:
    """운영 컬렉션이 현재 embed_notices.py 설정(모델·revision·차원·거리)과 같은지."""
    embed = load_embed_module()
    expected = {**embed.SPEC, "model_revision": embed.MODEL_REVISION}
    return all(metadata.get(key) == value for key, value in expected.items())


def prepare_staging_db(corpus: str, chunks: Path, work: WorkPaths) -> dict:
    """임시 DB를 준비한다. 입력·설정이 운영 DB와 같으면 재색인을 건너뛴다.

    Returns:
        요약. 재색인이 필요 없으면 ``skip_remaining_stage``를 담는다.

    Raises:
        PipelineError: 운영 DB가 색인 중·손상·사용 중일 때.
    """
    paths = CORPUS_PATHS[corpus]
    baseline = read_db_summary(paths.db, paths.collection)
    chunks_sha = file_sha256(chunks)
    metadata = baseline["metadata"]
    if baseline["exists"] and metadata.get("index_state") != "ready":
        raise PipelineError(
            f"운영 VectorDB가 '{metadata.get('index_state')}' 상태입니다(색인 중이거나 중단됨). "
            "운영 DB를 먼저 복구하세요"
        )
    for leftover in (work.staging_db, work.staging_check):  # 이 실행의 이전 시도 결과
        if leftover.is_dir():
            shutil.rmtree(leftover)
        elif leftover.exists():
            leftover.unlink()

    unchanged = (
        baseline["exists"]
        and metadata.get("input_sha256") == chunks_sha
        and metadata.get("active_chunks") == baseline["active"]
        and _same_embedding_settings(metadata)
    )
    state = {
        "corpus": corpus,
        "chunks_sha256": chunks_sha,
        "production_db": str(paths.db),
        "production_exists": baseline["exists"],
        "production_active": baseline["active"],
        "staging_db": str(work.staging_db),
        "unchanged": bool(unchanged),
        "verified": False,
        "prepared_at": _now(),
    }
    if unchanged:
        write_json(work.db_state, state)
        reason = "입력 청크와 임베딩 설정이 운영 DB와 같아 재색인하지 않습니다"
        print(f"  {reason}.")
        return {"unchanged": True, "skip_remaining_stage": reason}

    work.staging_db.parent.mkdir(parents=True, exist_ok=True)
    if baseline["exists"]:
        state["production_fingerprint"] = copy_db_consistently(paths.db, work.staging_db)
        print(f"  운영 DB를 임시 DB로 복사했습니다: {display_path(work.staging_db)}")
    else:
        state["production_fingerprint"] = None
        print("  운영 DB가 없어 빈 임시 DB에 새로 색인합니다.")
    write_json(work.db_state, state)
    return {"unchanged": False, "production_active": baseline["active"]}


def check_staging_db(corpus: str, chunks: Path, work: WorkPaths) -> dict:
    """색인 후: 임시 DB가 입력 청크와 맞고 운영 데이터를 보존하는지 검사한다.

    Raises:
        PipelineError: 하나라도 맞지 않을 때.
    """
    paths = CORPUS_PATHS[corpus]
    state = read_json(work.db_state)
    staging = read_db_summary(work.staging_db, paths.collection, include_ids=True)
    if not staging["exists"]:
        raise PipelineError("임시 DB가 없습니다")
    current = chunks_summary(chunks)
    problems = []
    if staging["metadata"].get("index_state") != "ready":
        problems.append(f"임시 DB 상태가 {staging['metadata'].get('index_state')}입니다")
    if staging["active"] != current["active"]:
        problems.append(f"임시 DB 활성 청크 {staging['active']} ≠ 입력 청크 {current['active']}")
    if not _same_embedding_settings(staging["metadata"]):
        problems.append("임시 DB의 임베딩 설정이 embed_notices.py와 다릅니다")
    input_ids = {str(record["chunk_id"]) for record in _read_records(chunks, "청크")}
    if set(staging["ids"]) != input_ids:
        problems.append("임시 DB의 활성 청크 ID가 입력과 다릅니다")
    baseline = read_db_summary(paths.db, paths.collection)
    problems += preservation_problems(baseline, staging)
    if problems:
        raise PipelineError("임시 DB 검증 실패: " + " / ".join(problems))
    write_json(
        work.staging_check,
        {
            "corpus": corpus,
            "staging_db": str(work.staging_db),
            "chunks_sha256": state["chunks_sha256"],
            "verified": True,
            "staging_fingerprint": db_fingerprint(work.staging_db),
            "staging_active": staging["active"],
            "staging_total": staging["total"],
            "production_active": baseline["active"],
            "verified_at": _now(),
        },
    )
    print(
        f"  임시 DB 검증 완료: 활성 {staging['active']}개 / 전체 {staging['total']}개 "
        f"(운영 활성 {baseline['active']}개)"
    )
    return {"active": staging["active"], "total": staging["total"]}


def detect_device() -> str:
    """CUDA를 쓸 수 있으면 ``cuda``, 아니면 ``cpu``. 별도 프로세스에서 torch만 확인한다."""
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)",
            ],
            capture_output=True,
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "cpu"
    return "cuda" if result.returncode == 0 else "cpu"


# ============================================================
# promote: 백업 후 운영 반영, 실패 시 롤백
# ============================================================


def _rewrite_attachment_paths(records: list[dict], work: WorkPaths, target: Path) -> int:
    """작업 폴더 첨부파일 경로(local_path)를 운영 첨부파일 경로로 바꾼다. 구분자 형식은 유지한다."""
    # 크롤러는 프로젝트 안이면 상대 경로, 밖이면 절대 경로를 쓴다(Windows는 역슬래시).
    old_root = Path(display_path(work.attachments).replace("\\", "/"))
    new_root = Path(display_path(target).replace("\\", "/"))
    changed = 0
    for record in records:
        for attachment in record.get("attachments", []) or []:
            value = str(attachment.get("local_path") or "")
            if not value:
                continue
            try:
                rest = Path(value.replace("\\", "/")).relative_to(old_root)
            except ValueError:
                continue  # 이번 실행에서 받은 첨부파일이 아니면 그대로 둔다.
            rewritten = (new_root / rest).as_posix()
            attachment["local_path"] = rewritten.replace("/", "\\") if "\\" in value else rewritten
            changed += 1
    return changed


class Promotion:
    """운영 반영 작업 기록. 실패하면 거꾸로 되돌린다."""

    def __init__(self, backup_root: Path):
        self.backup_root = backup_root
        self.undo: list[tuple[str, Callable[[], None]]] = []
        self.applied: list[str] = []

    def backup_path(self, kind: str, target: Path) -> Path:
        """백업 위치. 프로젝트 기준 상대 경로를 그대로 써서 파일·폴더 이름이 겹치지 않게 한다."""
        relative = Path(display_path(target))
        if relative.is_absolute():  # 프로젝트 밖 경로(테스트 등)는 드라이브·루트를 뺀다.
            relative = Path(*relative.parts[1:])
        return self.backup_root / kind / relative

    def replace_file(self, source: Path, target: Path, label: str) -> None:
        """target을 백업하고 source 내용으로 원자적으로 교체한다."""
        if target.exists() and file_sha256(target) == file_sha256(source):
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        backup = None
        if target.exists():
            backup = self.backup_path("files", target)
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup)
        temporary = target.with_name(target.name + f".promote-{os.getpid()}.tmp")
        shutil.copy2(source, temporary)
        os.replace(temporary, target)

        def undo() -> None:
            if backup is not None:
                restore = target.with_name(target.name + ".rollback.tmp")
                shutil.copy2(backup, restore)
                os.replace(restore, target)
            else:
                target.unlink(missing_ok=True)

        self.undo.append((label, undo))
        self.applied.append(label)

    def replace_dir(self, source: Path, target: Path, label: str) -> None:
        """운영 폴더를 백업 위치로 옮기고 source 폴더를 그 자리에 옮긴다(같은 디스크 내 rename)."""
        backup = self.backup_path("vectorstores", target)
        moved_old = False
        if target.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(target, backup)
            except OSError as exc:
                raise PipelineError(
                    f"운영 VectorDB를 옮길 수 없습니다({display_path(target)}): {exc}. "
                    "AI 서버 등 이 DB를 연 프로그램을 모두 종료한 뒤 다시 실행하세요"
                ) from exc
            moved_old = True

        def undo_old() -> None:
            if moved_old:
                os.replace(backup, target)

        self.undo.append((f"{label} 백업 되돌리기", undo_old))
        os.replace(source, target)

        def undo_new() -> None:
            os.replace(target, source)

        self.undo.append((label, undo_new))
        self.applied.append(label)

    def rollback(self) -> list[str]:
        """적용한 작업을 거꾸로 되돌린다. 되돌리지 못한 항목을 돌려준다."""
        failures = []
        for label, undo in reversed(self.undo):
            try:
                undo()
            except OSError as exc:
                failures.append(f"{label}: {exc}")
        self.undo.clear()
        return failures


def promote(plan: Plan) -> dict:
    """검증을 통과한 이번 실행 결과를 운영 데이터에 반영한다.

    순서: 전제 조건 확인(운영 데이터가 실행 중 바뀌지 않았는지, 임시 DB가 검증됐는지) →
    VectorDB 교체(기존 DB는 백업 폴더로 이동) → 원본·처리 결과 교체(백업 후 원자적 교체) →
    공지 첨부파일 복사 → 반영 후 운영 DB 확인. 중간에 실패하면 모두 롤백한다.

    Raises:
        PipelineError: 전제 조건이 맞지 않거나 반영에 실패했을 때(롤백 결과 포함).
    """
    rs = load_raw_store()
    stages = set(plan.stages)
    jobs = []
    for corpus in plan.corpora:
        paths = CORPUS_PATHS[corpus]
        work = work_paths(plan.run_dir, corpus)
        job = {"corpus": corpus, "paths": paths, "work": work, "db": None}
        if "crawl" in stages:
            seed = read_json(work.seed)
            current = file_sha256(paths.raw) if paths.raw.exists() else None
            if current != seed.get("sha256"):
                raise PipelineError(f"{CORPUS_LABELS[corpus]} 운영 원본이 실행 중에 바뀌었습니다")
        if "embed" in stages:
            state = read_json(work.db_state)
            if not state.get("unchanged"):
                check = read_json(work.staging_check) if work.staging_check.exists() else {}
                verified = check.get("verified")
                if not verified or check.get("chunks_sha256") != state["chunks_sha256"]:
                    raise PipelineError(f"{CORPUS_LABELS[corpus]} 임시 DB가 검증되지 않았습니다")
                if db_fingerprint(work.staging_db) != check.get("staging_fingerprint"):
                    raise PipelineError(
                        f"{CORPUS_LABELS[corpus]} 임시 DB가 검증 이후 바뀌었습니다. "
                        "--resume으로 embed부터 다시 실행하세요"
                    )
                state["staging_active"] = check["staging_active"]
                fingerprint = db_fingerprint(paths.db) if paths.db.exists() else None
                if fingerprint != state.get("production_fingerprint"):
                    raise PipelineError(
                        f"{CORPUS_LABELS[corpus]} 운영 VectorDB가 복사 이후 바뀌었습니다. "
                        "--resume으로 embed부터 다시 실행하세요"
                    )
                job["db"] = state
        jobs.append(job)

    backup_root = BACKUPS_DIR / choose_run_id(plan.run_id, BACKUPS_DIR)
    backup_root.mkdir(parents=True)
    promotion = Promotion(backup_root)
    try:
        for job in jobs:  # 잠금 문제가 가장 잘 생기는 DB 교체를 먼저 한다.
            if job["db"]:
                promotion.replace_dir(
                    job["work"].staging_db, job["paths"].db, f"{job['corpus']} VectorDB"
                )
        for job in jobs:
            corpus, paths, work = job["corpus"], job["paths"], job["work"]
            if "crawl" in stages:
                source = work.raw
                if corpus == "notices":
                    records = rs.read_jsonl(work.raw)
                    attachments = paths.raw.parent / "attachments"
                    if _rewrite_attachment_paths(records, work, attachments):
                        source = work.root / "promote" / work.raw.name
                        rs.write_jsonl_atomic(source, records)
                    new_files = sorted(work.attachments.rglob("*"))  # 없는 폴더면 빈 목록
                    for item in new_files:
                        if item.is_file():
                            relative = item.relative_to(work.attachments)
                            promotion.replace_file(
                                item, attachments / relative, f"첨부파일 {relative.as_posix()}"
                            )
                promotion.replace_file(source, paths.raw, f"{corpus} 원본")
            for stage, produced, target in (
                ("preprocess", work.documents, paths.documents),
                ("chunk", work.chunks, paths.chunks),
            ):
                if stage in stages:
                    promotion.replace_file(produced, target, f"{corpus} {stage} 결과")
                    report = produced.with_suffix(".report.json")
                    if report.exists():
                        promotion.replace_file(
                            report, target.with_suffix(".report.json"), f"{corpus} {stage} 보고서"
                        )
        for job in jobs:
            if job["db"]:
                summary = read_db_summary(job["paths"].db, job["paths"].collection)
                if (
                    summary["metadata"].get("index_state") != "ready"
                    or summary["active"] != job["db"]["staging_active"]
                ):
                    raise PipelineError(f"반영 후 {job['corpus']} 운영 DB 확인에 실패했습니다")
    except BaseException as exc:  # Ctrl+C(KeyboardInterrupt)로 멈춰도 롤백한다.
        failures = promotion.rollback()
        if failures:
            raise PipelineError(
                f"운영 반영 실패({exc!r}) 후 롤백도 일부 실패했습니다: {_preview(failures)}. "
                f"백업 {display_path(backup_root)}에서 직접 복구하세요"
            ) from exc
        if isinstance(exc, KeyboardInterrupt):
            print("  반영 도중 중단되어 모두 롤백했습니다.")
            raise
        raise PipelineError(f"운영 반영 실패, 모두 롤백했습니다: {exc}") from exc

    report = {"run_id": plan.run_id, "applied": promotion.applied, "promoted_at": _now()}
    write_json(backup_root / "promote.json", report)
    print(f"  반영 {len(promotion.applied)}건, 이전 데이터 백업: {display_path(backup_root)}")
    return {"applied": len(promotion.applied), "backup": str(backup_root)}


# ============================================================
# 실행 계획
# ============================================================


def python_command(script: Path, *arguments: str) -> tuple[str, ...]:
    """지금 실행 중인 Python으로 스크립트를 실행하는 인자 목록을 만든다."""
    return (sys.executable, str(script), *arguments)


def resolve_embed_device(requested: str | None, detected: str | None = None) -> tuple[str, str]:
    """임베딩 장치와 배치 크기를 정한다.

    Args:
        requested: ``--device`` 값. None·auto면 자동.
        detected: 자동 감지 결과(실제 실행 때만). 없으면 ``<auto>``로 표시만 한다.

    Returns:
        (장치, 배치 크기).
    """
    device = requested if requested in DEVICE_BATCH_SIZES else detected
    if device in DEVICE_BATCH_SIZES:
        return device, str(DEVICE_BATCH_SIZES[device])
    return AUTO, AUTO


def build_crawl_steps(corpus: str, work: WorkPaths, args: argparse.Namespace) -> list[Step]:
    """crawl 단계: 작업 공간 준비 → 크롤러 실행(작업 폴더 대상) → 결과 검증."""
    seed = Step(
        corpus,
        "crawl",
        label="작업 공간 준비",
        action=functools.partial(seed_work_raw, corpus, work),
        outputs=(work.seed,),
        notes=(
            f"운영 원본({display_path(CORPUS_PATHS[corpus].raw)})을 검증한 뒤 작업 폴더로 "
            "복사합니다. 운영 원본은 읽기만 합니다.",
        ),
    )
    if corpus == "notices":
        arguments = [
            "--output",
            str(work.raw),
            "--attachment-dir",
            str(work.attachments),
            "--status-file",
            str(work.crawl_status),
        ]
        if args.min_date:
            arguments += ["--min-date", args.min_date]
        crawl = Step(
            corpus,
            "crawl",
            python_command(SCRIPTS["crawl_notices"], *arguments),
            label="크롤러 실행",
            outputs=(work.raw, work.attachments, work.crawl_status),
            notes=(
                "증분(update) 모드만 사용합니다. --full(원본 삭제 후 재수집)은 쓰지 않습니다.",
                "작업 폴더의 복사본에 신규·수정 공지를 반영하고 첨부파일도 작업 폴더에 받습니다.",
            ),
        )
    else:
        crawl = Step(
            corpus,
            "crawl",
            python_command(
                SCRIPTS["crawl_syllabi"],
                "--year",
                str(args.year),
                "--semester",
                args.semester,
                "--output",
                str(work.raw),
                "--crawl-file",
                str(work.crawled),
                "--status-file",
                str(work.crawl_status),
            ),
            label="크롤러 실행",
            outputs=(work.raw, work.crawled, work.crawl_status),
            notes=(
                "수집 결과를 임시 파일에 먼저 쓰고, 끝나면 작업 폴더 복사본에 "
                "(연도, 학기, 강좌번호) 기준으로 누적 병합합니다.",
                "Chrome 브라우저와 인터넷 연결이 필요합니다.",
            ),
        )
    verify = Step(
        corpus,
        "crawl",
        label="결과 검증",
        action=functools.partial(verify_crawl_result, corpus, work),
        inputs=(work.raw,),
        outputs=(work.crawl_report,),
        notes=(
            "크롤러 상태, JSONL 파싱·필수 필드, 빈 결과, 기존 데이터 누락·중복을 확인하고 "
            "신규·수정·유지·중복·실패 건수를 기록합니다.",
        ),
    )
    return [seed, crawl, verify]


def build_corpus_steps(
    corpus: str,
    stages: Sequence[str],
    run_dir: Path,
    args: argparse.Namespace,
    device: str,
    batch_size: str,
) -> list[Step]:
    """코퍼스 하나의 단계별 작업을 만든다.

    첫 단계의 입력은 운영 파일, 이후 단계의 입력은 이번 실행 작업 폴더의 결과다.
    crawl을 실행하면 전처리는 작업 폴더의 병합 원본을 읽는다.
    """
    paths = CORPUS_PATHS[corpus]
    work = work_paths(run_dir, corpus)

    current_raw = paths.raw
    current_documents = paths.documents
    current_chunks = paths.chunks
    steps: list[Step] = []

    for stage in stages:
        if stage == "crawl":
            steps.extend(build_crawl_steps(corpus, work, args))
            current_raw = work.raw
        elif stage == "preprocess":
            arguments = ["--input", str(current_raw), "--output", str(work.documents)]
            if corpus == "syllabi":
                # 출력이 이번 실행 전용 작업 폴더이므로 교체해도 운영 데이터와 무관하다.
                arguments.append("--overwrite")
            report = work.documents.with_suffix(".report.json")
            steps += [
                Step(
                    corpus,
                    stage,
                    python_command(SCRIPTS[f"preprocess_{corpus}"], *arguments),
                    label="전처리 실행",
                    inputs=(current_raw,),
                    outputs=(work.documents, report),
                ),
                Step(
                    corpus,
                    stage,
                    label="결과 검증",
                    action=functools.partial(
                        validate_documents, corpus, current_raw, work.documents
                    ),
                    inputs=(current_raw, work.documents),
                    notes=("JSONL 무결성, 빈 결과, document_id 중복, 필수 메타데이터를 검사합니다.",),
                ),
            ]
            current_documents = work.documents
        elif stage == "chunk":
            steps += [
                Step(
                    corpus,
                    stage,
                    python_command(
                        SCRIPTS["chunk"],
                        "--input",
                        str(current_documents),
                        "--output",
                        str(work.chunks),
                    ),
                    label="청킹 실행",
                    inputs=(current_documents,),
                    outputs=(work.chunks, work.chunks.with_suffix(".report.json")),
                ),
                Step(
                    corpus,
                    stage,
                    label="결과 검증",
                    action=functools.partial(
                        validate_chunks, corpus, current_documents, work.chunks
                    ),
                    inputs=(current_documents, work.chunks),
                    notes=("chunk_id 중복, 필수 메타데이터, 본문 해시, 누락 문서를 검사합니다.",),
                ),
            ]
            current_chunks = work.chunks
        elif stage == "check":
            steps += [
                Step(
                    corpus,
                    stage,
                    python_command(
                        SCRIPTS["embed"],
                        "check",
                        "--corpus",
                        corpus,
                        "--input",
                        str(current_chunks),
                    ),
                    label="입력 형식 검사",
                    inputs=(current_chunks,),
                    notes=("모델을 불러오지 않습니다.",),
                ),
                Step(
                    corpus,
                    stage,
                    label="기존 VectorDB 보존 검사",
                    action=functools.partial(check_preservation, corpus, current_chunks, work),
                    inputs=(current_chunks,),
                    outputs=(work.preservation,),
                    notes=(
                        f"운영 DB({display_path(paths.db)})에서 검색되던 공지·강좌와 학기별 "
                        "데이터가 새 입력에 모두 있는지 읽기 전용으로 확인합니다.",
                    ),
                ),
            ]
        elif stage == "embed":
            index_arguments = [
                "index",
                "--corpus",
                corpus,
                "--input",
                str(current_chunks),
                "--db",
                str(work.staging_db),
                "--device",
                device,
                "--batch-size",
                batch_size,
            ]
            env: dict[str, str] = {}
            if args.offline:
                index_arguments.append("--offline")
                env["HF_HUB_OFFLINE"] = "1"
            index_notes = ["임시 DB에만 색인합니다. 운영 DB는 바꾸지 않습니다."]
            if device == AUTO:
                index_notes.append(
                    "--device auto: 실행 직전에 CUDA를 감지해 cuda/배치 64 또는 cpu/배치 8을 씁니다."
                )
            steps += [
                Step(
                    corpus,
                    stage,
                    label="임시 DB 준비",
                    action=functools.partial(prepare_staging_db, corpus, current_chunks, work),
                    inputs=(current_chunks,),
                    outputs=(work.db_state,),
                    notes=(
                        f"운영 DB({display_path(paths.db)})가 사용 중이 아닌지 확인하며 "
                        "임시 DB로 복사합니다. 입력·설정이 같으면 재색인을 건너뜁니다.",
                    ),
                ),
                Step(
                    corpus,
                    stage,
                    python_command(SCRIPTS["embed"], *index_arguments),
                    label="색인",
                    inputs=(current_chunks,),
                    # 임시 DB 폴더는 색인 검증(chromadb 열기)만으로도 파일 시각이 바뀌므로 출력 해시로
                    # 쓰지 않는다. 대신 마지막 검증 작업이 검증한 시점의 임시 DB 지문을 기록한다.
                    env=env,
                    notes=tuple(index_notes),
                ),
                Step(
                    corpus,
                    stage,
                    python_command(
                        SCRIPTS["embed"],
                        "verify",
                        "--corpus",
                        corpus,
                        "--input",
                        str(current_chunks),
                        "--db",
                        str(work.staging_db),
                    ),
                    label="색인 검증",
                    inputs=(current_chunks,),
                    notes=("모든 청크의 존재·활성·해시·벡터를 확인합니다(모델 불필요).",),
                ),
                Step(
                    corpus,
                    stage,
                    label="보존·컬렉션 검증",
                    action=functools.partial(check_staging_db, corpus, current_chunks, work),
                    inputs=(current_chunks, work.db_state, work.staging_db),
                    outputs=(work.staging_check,),
                ),
            ]
    return steps


def build_promote_step(run_dir: Path) -> Step:
    """운영 반영 작업. 계획 확정 후 plan을 받아 실행한다(출력 경로는 안전 검사 대상에서 뺀다)."""
    return Step(
        "all",
        PROMOTE,
        label="백업 후 교체",
        notes=(
            "운영 VectorDB는 knowledge/backups/<실행ID>/로 옮기고 임시 DB로 교체합니다.",
            "원본·처리 결과·새 첨부파일은 백업 후 교체하며, 실패하면 모두 롤백합니다.",
            "AI 서버를 먼저 종료하세요(Windows에서는 열린 DB를 옮길 수 없습니다).",
        ),
    )


def build_plan(
    args: argparse.Namespace, run_id: str | None = None, detected_device: str | None = None
) -> Plan:
    """검증을 통과한 옵션으로 실행 계획을 만든다. 파일을 만들지 않는다."""
    run_id = run_id or choose_run_id()
    run_dir = RUNS_DIR / run_id
    corpora = selected_corpora(args)
    stages = selected_stages(args)
    device, batch_size = resolve_embed_device(args.device, detected_device)
    steps: list[Step] = []
    for corpus in corpora:
        steps.extend(build_corpus_steps(corpus, stages, run_dir, args, device, batch_size))
    plan = Plan(run_id, run_dir, corpora, stages, device, batch_size, tuple(steps))
    if PROMOTE in stages:
        promote_step = build_promote_step(run_dir)
        plan = Plan(
            run_id,
            run_dir,
            corpora,
            stages,
            device,
            batch_size,
            (
                *steps,
                Step(**{**promote_step.__dict__, "action": functools.partial(promote, plan)}),
            ),
        )
    return plan


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def protected_paths() -> set[Path]:
    """파이프라인이 직접 쓰면 안 되는 운영 경로(운영 반영 단계 제외)."""
    protected: set[Path] = set()
    for paths in CORPUS_PATHS.values():
        protected.update({paths.raw, paths.documents, paths.chunks, paths.db})
    protected.add(CORPUS_PATHS["notices"].raw.parent / "attachments")
    return protected


def check_plan_safety(plan: Plan) -> list[str]:
    """운영 반영 외 모든 작업의 출력이 작업 폴더나 임시 DB 폴더 안에 있는지 확인한다."""
    problems: list[str] = []
    allowed = (plan.run_dir, STAGING_DB_DIR)
    protected = {path.resolve() for path in protected_paths()}
    for step in plan.steps:
        if step.stage == PROMOTE:
            continue
        for path in step.outputs:
            if path.resolve() in protected or not any(_is_within(path, root) for root in allowed):
                problems.append(f"[{step.title}] 운영 경로에 쓰려고 합니다: {display_path(path)}")
    return problems


def check_plan_inputs(plan: Plan) -> list[str]:
    """실행 전에 필요한 파일이 있는지 읽기만 해서 확인한다.

    앞 작업이 이번 실행에서 만들 파일은 '생성 예정'으로 보고 통과시킨다.

    Returns:
        문제 목록. 비었으면 통과.
    """
    problems: list[str] = []
    if not Path(sys.executable).is_file():
        problems.append(f"Python 실행 파일을 찾을 수 없습니다: {sys.executable}")
    scripts = {Path(step.command[1]) for step in plan.steps if step.command}
    for script in sorted(scripts):
        if not script.is_file():
            problems.append(f"스크립트가 없습니다: {display_path(script)}")
    if any(step.action for step in plan.steps) and not (CRAWLERS_DIR / "raw_store.py").is_file():
        problems.append("knowledge/crawlers/raw_store.py가 없습니다")

    planned: set[Path] = set()
    reported: set[Path] = set()
    for step in plan.steps:
        for path in step.inputs:
            if _is_within(path, STAGING_DB_DIR):
                continue  # 임시 DB는 이번 실행의 embed 단계가 만든다.
            if path not in planned and path not in reported and not path.is_file():
                reported.add(path)
                if step.stage == "preprocess":
                    hint = " 크롤링부터 실행하거나 원본을 준비하세요."
                else:
                    hint = " 앞 단계부터 실행하세요(--from-stage를 앞당기세요)."
                problems.append(
                    f"[{step.title}] 입력 파일이 없습니다: {display_path(path)}.{hint}"
                )
        planned.update(step.outputs)
    return problems


# ============================================================
# state.json: 실행 상태 기록과 재사용 판단
# ============================================================


class RunState:
    """``<run_dir>/state.json``. 작업별 상태·시각·소요 시간·입출력 해시·요약을 기록한다."""

    def __init__(self, path: Path, data: dict):
        self.path = path
        self.data = data

    @classmethod
    def create(cls, plan: Plan, options: dict) -> RunState:
        """새 실행 상태를 만든다."""
        data = {
            "run_id": plan.run_id,
            "created_at": _now(),
            "python": sys.executable,
            "options": options,
            "status": "created",
            "steps": {},
        }
        state = cls(plan.run_dir / "state.json", data)
        state.save()
        return state

    @classmethod
    def load(cls, run_dir: Path) -> RunState:
        """이전 실행 상태를 읽는다.

        Raises:
            PipelineError: 없거나 깨졌을 때.
        """
        path = run_dir / "state.json"
        if not path.is_file():
            raise PipelineError(f"실행 기록이 없습니다: {display_path(path)}")
        return cls(path, read_json(path))

    def save(self) -> None:
        """원자적으로 저장한다."""
        self.data["updated_at"] = _now()
        write_json(self.path, self.data)

    def record(self, step: Step) -> dict | None:
        """작업 기록."""
        return self.data["steps"].get(step.key)

    def reusable(self, step: Step) -> bool:
        """이전에 성공한 작업이고 입력·출력 파일이 그때와 같으면 True."""
        record = self.record(step)
        if not record or record.get("status") not in ("success", "skipped"):
            return False
        for group in ("inputs", "outputs"):
            for path, fingerprint in (record.get(group) or {}).items():
                if path_fingerprint(Path(path)) != fingerprint:
                    return False
        return True

    def start(self, step: Step) -> None:
        """작업 시작을 기록한다."""
        self.data["status"] = "running"
        self.data["steps"][step.key] = {
            "title": step.title,
            "status": "running",
            "started_at": _now(),
            "inputs": {str(path): path_fingerprint(path) for path in step.inputs},
        }
        self.save()

    def finish(self, step: Step, status: str, seconds: float, **fields) -> None:
        """작업 종료를 기록한다(출력 해시 포함)."""
        record = self.data["steps"][step.key]
        record.update(
            status=status,
            finished_at=_now(),
            seconds=round(seconds, 2),
            outputs={str(path): path_fingerprint(path) for path in step.outputs},
            **fields,
        )
        self.save()

    def skip(self, step: Step, reason: str) -> None:
        """건너뛴 작업을 기록한다."""
        self.data["steps"][step.key] = {
            "title": step.title,
            "status": "skipped",
            "reason": reason,
            "finished_at": _now(),
        }
        self.save()

    def set_status(self, status: str, **fields) -> None:
        """실행 전체 상태를 기록한다."""
        self.data.update(status=status, **fields)
        self.save()


# ============================================================
# 출력
# ============================================================


def display_path(path: Path) -> str:
    """프로젝트 루트 기준 상대 경로(루트 밖이면 절대 경로)를 돌려준다."""
    try:
        return Path(path).relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def format_command(command: Sequence[str]) -> str:
    """사람이 읽을 명령 문자열. 프로젝트 안 경로는 상대 경로로 줄인다."""
    shown = []
    for index, part in enumerate(command):
        if index == 0:
            shown.append("python")
            continue
        candidate = Path(part)
        if candidate.is_absolute():
            part = display_path(candidate)
        shown.append(part)
    if os.name == "nt":
        return subprocess.list2cmdline(shown)
    return shlex.join(shown)


def format_seconds(seconds: float) -> str:
    """초를 ``1분 2.3초`` 형식으로 바꾼다."""
    if seconds < 60:
        return f"{seconds:.1f}초"
    minutes, rest = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}분 {rest:.1f}초"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}시간 {minutes}분 {rest:.0f}초"


def print_plan(plan: Plan, dry_run: bool, resumed: bool = False) -> None:
    """실행 계획 요약을 출력한다."""
    print("=" * 72)
    print("four-leaf 검색 데이터 파이프라인" + (" [DRY-RUN]" if dry_run else ""))
    print("=" * 72)
    print(f"실행 ID   : {plan.run_id}" + (" (이어서 실행)" if resumed else ""))
    print(f"Python    : {sys.executable}")
    print(f"프로젝트  : {PROJECT_ROOT}")
    exists_note = " (dry-run이라 만들지 않음)" if dry_run and not plan.run_dir.exists() else ""
    print(f"작업 폴더 : {display_path(plan.run_dir)}{exists_note}")
    print(f"대상      : {', '.join(CORPUS_LABELS[c] for c in plan.corpora)}")
    print(f"단계      : {' → '.join(plan.stages)}")
    if "embed" in plan.stages:
        device = "auto (실행 시 감지)" if plan.device == AUTO else plan.device
        batch = "auto" if plan.batch_size == AUTO else plan.batch_size
        print(f"임베딩    : 장치 {device}, 배치 {batch}")
    print("-" * 72)


def rerun_hint(plan: Plan, step: Step) -> str:
    """실패한 작업부터 다시 실행하는 명령. 운영 반영(--promote)은 절대 자동으로 붙이지 않는다."""
    command = f"python run_pipeline.py --resume {plan.run_id}"
    if step.stage in STAGES:
        command += f" --from-stage {step.stage}"
    return command


def print_rerun_hint(plan: Plan, step: Step) -> None:
    """재실행 안내를 출력한다. 기본 명령은 운영 데이터를 바꾸지 않는다."""
    command = rerun_hint(plan, step)
    print(f"  다시 실행(운영 데이터 변경 없음): {command}")
    if PROMOTE in plan.stages:
        print(f"  운영 반영까지 하려면 --promote를 직접 붙이세요: {command} --promote")


# ============================================================
# 실행
# ============================================================

Runner = Callable[..., subprocess.CompletedProcess]


def child_env(step: Step) -> dict[str, str]:
    """자식 프로세스 환경 변수(현재 환경 + UTF-8 출력 + 단계별 추가 값)."""
    return {**os.environ, **CHILD_ENV, **step.env}


def _step_header(number: int, total: int, step: Step) -> None:
    print(f"\n[{number}/{total}] {step.title}")
    if step.command:
        print(f"  명령: {format_command(step.command)}")
    else:
        print("  내부 작업 (run_pipeline.py)")
    for path in step.inputs:
        print(f"  입력: {display_path(path)}")
    for path in step.outputs:
        print(f"  출력: {display_path(path)}")
    if step.env:
        print("  환경: " + " ".join(f"{key}={value}" for key, value in step.env.items()))
    for note in step.notes:
        print(f"  안내: {note}")


def run_steps(
    plan: Plan,
    dry_run: bool,
    runner: Runner = subprocess.run,
    clock: Callable[[], float] = time.perf_counter,
    state: RunState | None = None,
    force_from: str | None = None,
) -> int:
    """계획한 작업을 순서대로 실행한다. 실패하면 즉시 멈춘다.

    Args:
        plan: 실행 계획.
        dry_run: True면 작업을 보여주기만 한다.
        runner: 명령 실행 함수(테스트에서 바꿔 끼운다).
        clock: 시간 측정 함수.
        state: 실행 상태 기록. 있으면 앞쪽의 유효한 완료 작업을 재사용한다.
        force_from: 이 단계부터는 재사용하지 않고 다시 실행한다.

    Returns:
        종료 코드. 0 성공, 실패하면 그 작업의 종료 코드(내부 작업 실패는 1, 중단은 130).
    """
    total = len(plan.steps)
    started = clock()
    skipped_stages: dict[tuple[str, str], str] = {}
    reuse = state is not None
    timings: list[tuple[str, str, float]] = []
    stage_order = (*STAGES, PROMOTE)

    for number, step in enumerate(plan.steps, 1):
        # 재사용은 앞에서부터 연속된 유효 작업만. 하나라도 다시 실행하면 이후는 모두 다시 실행한다.
        if force_from and stage_order.index(step.stage) >= stage_order.index(force_from):
            reuse = False
        if reuse and step.stage != PROMOTE and state.reusable(step):
            print(f"\n[{number}/{total}] {step.title}\n  → 이전 실행 결과 재사용 (입력·출력 해시 일치)")
            record = state.record(step)
            if record.get("status") == "skipped" or (record.get("summary") or {}).get(
                "skip_remaining_stage"
            ):
                skipped_stages[(step.corpus, step.stage)] = record.get("reason") or (
                    record["summary"]["skip_remaining_stage"]
                )
            timings.append((step.title, "재사용", 0.0))
            continue
        reuse = False

        _step_header(number, total, step)
        if (step.corpus, step.stage) in skipped_stages:
            reason = skipped_stages[(step.corpus, step.stage)]
            print(f"  → 건너뜀: {reason}")
            if state and not dry_run:
                state.skip(step, reason)
            timings.append((step.title, "건너뜀", 0.0))
            continue
        if dry_run:
            print("  → dry-run: 실행하지 않음")
            continue

        if state:
            state.start(step)
        step_started = clock()
        summary = None
        try:
            if step.action is not None:
                summary = step.action() or None
                returncode = 0
            else:
                returncode = runner(
                    list(step.command),
                    cwd=PROJECT_ROOT,
                    env=child_env(step),
                    shell=False,
                    check=False,
                ).returncode
        except KeyboardInterrupt:
            if state:
                state.finish(step, "interrupted", clock() - step_started)
                state.set_status("interrupted")
            print(f"\n[중단] {step.title} 도중 사용자가 중단했습니다. 운영 데이터는 바꾸지 않았습니다.")
            print_rerun_hint(plan, step)
            return 130
        except Exception as exc:  # 내부 작업 오류도 상태를 기록하고 재실행 방법을 알린다.
            reason = str(exc) if isinstance(exc, (PipelineError, OSError)) else repr(exc)
            if state:
                state.finish(step, "failed", clock() - step_started, error=reason)
                state.set_status("failed", failed_step=step.key)
            print(f"\n[실패] {step.title}\n  원인: {reason}")
            if step.stage != PROMOTE:
                print("  운영 데이터는 바꾸지 않았습니다. 이후 단계는 실행하지 않습니다.")
            print_rerun_hint(plan, step)
            return 1
        elapsed = clock() - step_started
        if returncode != 0:
            if state:
                state.finish(step, "failed", elapsed, returncode=returncode)
                state.set_status("failed", failed_step=step.key)
            print(
                f"\n[실패] {step.title} — 종료 코드 {returncode} "
                f"({format_seconds(elapsed)}). 이후 단계는 실행하지 않습니다."
            )
            print("  원인은 위 로그를 확인하세요. 운영 데이터는 바꾸지 않았습니다.")
            print_rerun_hint(plan, step)
            return returncode
        if summary and summary.get("skip_remaining_stage"):
            skipped_stages[(step.corpus, step.stage)] = summary["skip_remaining_stage"]
        if state:
            state.finish(step, "success", elapsed, summary=summary)
        timings.append((step.title, "완료", elapsed))
        print(f"  → 완료 ({format_seconds(elapsed)})")

    print("\n" + "=" * 72)
    if dry_run:
        print(f"dry-run 완료: {total}개 작업 계획을 확인했습니다. 아무것도 실행하지 않았습니다.")
        print("=" * 72)
        return 0
    for title, result, seconds in timings:
        print(f"  {result:<4} {format_seconds(seconds):>10}  {title}")
    print(f"전체 완료: {total}개 작업, {format_seconds(clock() - started)}")
    if PROMOTE in plan.stages:
        print("운영 데이터 반영까지 끝났습니다. AI 서버를 다시 시작하세요.")
    else:
        print(f"결과: {display_path(plan.run_dir)} (운영 데이터는 바꾸지 않았습니다)")
        if "embed" in plan.stages:
            print(f"운영 반영: python run_pipeline.py --resume {plan.run_id} --promote")
    print("=" * 72)
    if state:
        state.set_status("promoted" if PROMOTE in plan.stages else "completed")
    return 0


def configure_stdout() -> None:
    """콘솔이 표현하지 못하는 문자가 있어도 출력 때문에 멈추지 않게 한다."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


def resolve_resume(args: argparse.Namespace) -> tuple[argparse.Namespace, RunState]:
    """--resume: 이전 실행 옵션으로 계획 옵션을 복원한다.

    단, --promote는 복원하지 않는다. 이번 명령에 --promote가 있을 때만 운영에 반영한다.

    Raises:
        PipelineError: 실행 기록이 없거나 이미 운영 반영까지 끝났을 때.
    """
    state = RunState.load(RUNS_DIR / args.resume)
    if state.data.get("status") == "promoted":
        raise PipelineError(f"{args.resume} 실행은 이미 운영 반영까지 끝났습니다. 새로 실행하세요")
    restored = argparse.Namespace(**{**vars(args), **state.data["options"]})
    # 운영 반영은 이번 명령에 --promote를 직접 붙였을 때만 한다(이전 실행 옵션을 물려받지 않음).
    restored.promote = bool(args.promote)
    original_start = selected_stages(restored)[0]
    if args.from_stage:
        if STAGES.index(args.from_stage) < STAGES.index(original_start):
            raise PipelineError(
                f"이 실행은 {original_start}부터 시작했습니다. --from-stage {args.from_stage}는 "
                "쓸 수 없습니다"
            )
    restored.from_stage = state.data["options"].get("from_stage")
    restored.skip_crawl = state.data["options"].get("skip_crawl")
    return restored, state


def main(argv: Sequence[str] | None = None, runner: Runner = subprocess.run) -> int:
    """옵션을 검증하고 계획을 만들어 실행한다.

    Returns:
        종료 코드. 0 성공, 1 입력 확인·실행 실패, 2 잘못된 옵션 또는 실행 차단.
    """
    configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.resume:
        errors = validate_resume_args(args)
        if errors:
            for error in errors:
                print(f"[옵션 오류] {error}", file=sys.stderr)
            return 2
    else:
        errors = validate_args(args)
        if errors:
            for error in errors:
                print(f"[옵션 오류] {error}", file=sys.stderr)
            return 2

    if not args.dry_run and not REAL_EXECUTION_ENABLED:
        print(
            "[실행 차단] 실제 사이트·모델로 검증하기 전이라 실제 실행을 막았습니다.\n"
            "계획 확인은 --dry-run을 붙여 실행하세요 (run_pipeline.py의 REAL_EXECUTION_ENABLED).",
            file=sys.stderr,
        )
        return 2

    state: RunState | None = None
    force_from = None
    try:
        if args.resume:
            plan_args, state = resolve_resume(args)
            errors = validate_args(plan_args)
            if errors:
                raise PipelineError(" / ".join(errors))
            force_from = args.from_stage
            run_id = args.resume
            if state.data["options"].get("promote") and not args.promote:
                print(
                    "[안내] 이전 실행은 --promote였지만 이번 명령에는 --promote가 없습니다. "
                    "운영 데이터는 바꾸지 않습니다."
                )
        else:
            plan_args = args
            run_id = choose_run_id()
    except PipelineError as exc:
        print(f"[실행 오류] {exc}", file=sys.stderr)
        return 1

    detected = None
    if not args.dry_run and "embed" in selected_stages(plan_args):
        if plan_args.device in (None, "auto"):
            detected = detect_device()
            print(f"임베딩 장치 자동 감지: {detected}")
    plan = build_plan(plan_args, run_id, detected)
    print_plan(plan, args.dry_run, resumed=bool(args.resume))

    problems = check_plan_safety(plan) + check_plan_inputs(plan)
    if problems:
        print("[실행 전 확인 실패]")
        for problem in problems:
            print(f"  - {problem}")
        print("아무 단계도 실행하지 않았습니다.")
        return 1

    if args.dry_run:
        return run_steps(plan, True, runner=runner, state=state, force_from=force_from)

    lock = None
    try:
        lock = acquire_lock(plan.run_id)
        if state is None:
            run_id, _ = allocate_run_dir(plan.run_id)
            if run_id != plan.run_id:
                plan = build_plan(plan_args, run_id, detected)
            state = RunState.create(plan, plan_options(plan_args))
        else:
            state.data["options"]["promote"] = plan_args.promote
            state.save()
        return run_steps(plan, False, runner=runner, state=state, force_from=force_from)
    except PipelineError as exc:
        print(f"[실행 오류] {exc}", file=sys.stderr)
        return 1
    finally:
        if lock is not None:
            release_lock(lock)


if __name__ == "__main__":
    raise SystemExit(main())
