"""공지사항·강의계획서 검색 데이터 파이프라인을 한 번에 실행한다.

단계: crawl → preprocess → chunk → check → embed

기존 스크립트(knowledge/crawlers, knowledge/preprocessing, knowledge/embeddings)를
지금 실행 중인 Python(sys.executable)으로 하나씩 호출한다. 경로는 실행 위치와 관계없이
이 파일이 있는 프로젝트 루트를 기준으로 한다.

현재는 데이터 보호 기능(원본 백업, 강의계획서 누적 병합, 임시 VectorDB 복사·승인 반영)이
완성되지 않아 실제 실행을 막고 --dry-run만 허용한다. --dry-run은 실행 계획을 출력하고
입력 파일이 있는지만 확인한다. 파일 생성, 데이터 변경, 네트워크 요청, 모델 로딩은 하지 않는다.

예시:
    python run_pipeline.py --dry-run --year 2026 --semester 2학기
    python run_pipeline.py --dry-run --corpus notices --min-date 2022-01-01
    python run_pipeline.py --dry-run --corpus syllabi --year 2026 --semester 1학기
    python run_pipeline.py --dry-run --corpus notices --from-stage chunk --check-only
    python run_pipeline.py --dry-run --corpus notices --skip-crawl --device cuda --offline
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# 데이터 보호 기능(백업, 누적 병합, 임시 DB 복사·승인 반영)이 완성되면 켠다.
REAL_EXECUTION_ENABLED = False

STAGES = ("crawl", "preprocess", "chunk", "check", "embed")
CORPORA = ("notices", "syllabi")
CORPUS_LABELS = {"notices": "공지사항", "syllabi": "강의계획서"}
STAGE_LABELS = {
    "crawl": "크롤링",
    "preprocess": "전처리",
    "chunk": "청킹",
    "check": "입력 검사",
    "embed": "임베딩",
}
SEMESTERS = ("1학기", "2학기", "계절학기(하계)", "계절학기(동계)")
MIN_YEAR = 2000
MAX_YEAR = 2100

SCRIPTS = {
    "crawl_notices": PROJECT_ROOT / "knowledge/crawlers/crawl_knu_notices.py",
    "crawl_syllabi": PROJECT_ROOT / "knowledge/crawlers/crawl_knu_syllabi.py",
    "preprocess_notices": PROJECT_ROOT / "knowledge/preprocessing/preprocess_notices.py",
    "preprocess_syllabi": PROJECT_ROOT / "knowledge/preprocessing/preprocess_syllabi.py",
    "chunk": PROJECT_ROOT / "knowledge/preprocessing/chunk_notices.py",
    "embed": PROJECT_ROOT / "knowledge/embeddings/embed_notices.py",
}

# 실행마다 만드는 작업 폴더와 임시 VectorDB 위치. 운영 데이터와 분리한다.
RUNS_DIR = PROJECT_ROOT / "knowledge/pipeline_runs"
STAGING_DB_DIR = PROJECT_ROOT / "knowledge/vectorstores/.staging"

DEVICE_BATCH_SIZES = {"cpu": 8, "cuda": 64}
AUTO = "<auto>"

# 자식 프로세스 출력이 Windows(cp949)에서 깨지거나 UnicodeEncodeError가 나지 않게 한다.
CHILD_ENV = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


@dataclass(frozen=True)
class CorpusPaths:
    """코퍼스의 운영(기준) 경로."""

    raw: Path
    documents: Path
    chunks: Path
    db: Path


CORPUS_PATHS = {
    "notices": CorpusPaths(
        raw=PROJECT_ROOT / "knowledge/raw/notices/knu_notices_all.jsonl",
        documents=PROJECT_ROOT / "knowledge/processed/notices/knu_documents.jsonl",
        chunks=PROJECT_ROOT / "knowledge/processed/notices/knu_notice_chunks.jsonl",
        db=PROJECT_ROOT / "knowledge/vectorstores/knu_notice_bge_m3",
    ),
    "syllabi": CorpusPaths(
        raw=PROJECT_ROOT / "knowledge/raw/syllabi/knu_cs_syllabi.jsonl",
        documents=PROJECT_ROOT / "knowledge/processed/syllabi/knu_syllabus_documents.jsonl",
        chunks=PROJECT_ROOT / "knowledge/processed/syllabi/knu_syllabus_chunks.jsonl",
        db=PROJECT_ROOT / "knowledge/vectorstores/knu_syllabi_bge_m3",
    ),
}


@dataclass(frozen=True)
class Step:
    """실행할 명령 하나.

    Attributes:
        corpus: ``notices`` 또는 ``syllabi``.
        stage: ``STAGES`` 중 하나.
        command: 인자 목록(shell을 거치지 않는다).
        inputs: 실행 전에 있어야 하는 파일.
        outputs: 이 단계가 만들거나 바꾸는 파일.
        env: 자식 프로세스에 더할 환경 변수.
        notes: 계획 출력 때 함께 보여줄 안내.
    """

    corpus: str
    stage: str
    command: tuple[str, ...]
    inputs: tuple[Path, ...] = ()
    outputs: tuple[Path, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    @property
    def title(self) -> str:
        """``공지사항 · 전처리(preprocess)`` 형식의 제목."""
        return f"{CORPUS_LABELS[self.corpus]} · {STAGE_LABELS[self.stage]}({self.stage})"


@dataclass(frozen=True)
class Plan:
    """실행 계획.

    Attributes:
        run_id: 실행 ID(시각 기반).
        run_dir: 이번 실행의 작업 폴더.
        corpora: 대상 코퍼스.
        stages: 실행할 단계.
        device: 임베딩 장치(``cpu``·``cuda``·``<auto>``).
        batch_size: 임베딩 배치 크기(``<auto>``면 실행 시 결정).
        steps: 실행 순서대로 정렬한 명령.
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


def build_parser() -> argparse.ArgumentParser:
    """명령줄 파서를 만든다."""
    parser = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description="공지사항·강의계획서 크롤링 → 전처리 → 청킹 → 입력 검사 → 임베딩",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "현재는 데이터 보호 기능이 완성되지 않아 --dry-run만 실행할 수 있습니다.\n"
            "예: python run_pipeline.py --dry-run --year 2026 --semester 2학기"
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
        help="이 단계부터 실행. 앞 단계 결과는 기존 운영 파일을 입력으로 쓴다",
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
    return STAGES[STAGES.index(start) : STAGES.index(end) + 1]


def validate_args(args: argparse.Namespace, today: date | None = None) -> list[str]:
    """옵션 조합을 실행 전에 검사한다. 파일이나 네트워크는 보지 않는다.

    Args:
        args: 파싱한 옵션.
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


# ============================================================
# 실행 계획
# ============================================================


def make_run_id(now: datetime | None = None) -> str:
    """시각 기반 실행 ID(``YYYYmmdd-HHMMSS``)를 만든다."""
    return (now or datetime.now()).strftime("%Y%m%d-%H%M%S")


def python_command(script: Path, *arguments: str) -> tuple[str, ...]:
    """지금 실행 중인 Python으로 스크립트를 실행하는 인자 목록을 만든다."""
    return (sys.executable, str(script), *arguments)


def resolve_embed_device(requested: str | None) -> tuple[str, str]:
    """임베딩 장치와 배치 크기를 정한다. ``auto``는 실행 직전에 감지하므로 표시만 남긴다.

    Args:
        requested: ``--device`` 값. None이면 auto.

    Returns:
        (장치, 배치 크기). auto면 둘 다 ``<auto>``.
    """
    if requested in DEVICE_BATCH_SIZES:
        return requested, str(DEVICE_BATCH_SIZES[requested])
    return AUTO, AUTO


def build_corpus_steps(
    corpus: str,
    stages: Sequence[str],
    run_dir: Path,
    run_id: str,
    args: argparse.Namespace,
    device: str,
    batch_size: str,
) -> list[Step]:
    """코퍼스 하나의 단계별 명령을 만든다.

    첫 단계의 입력은 운영 파일, 이후 단계의 입력은 이번 실행 작업 폴더의 결과다.
    """
    paths = CORPUS_PATHS[corpus]
    work = run_dir / corpus
    documents = work / "documents.jsonl"
    chunks = work / "chunks.jsonl"
    staging_db = STAGING_DB_DIR / f"{paths.db.name}-{run_id}"

    # 각 단계의 입력: 이번 실행에서 앞 단계가 돌면 그 결과, 아니면 운영 파일.
    current_documents = paths.documents
    current_chunks = paths.chunks
    steps: list[Step] = []

    for stage in stages:
        if stage == "crawl" and corpus == "notices":
            arguments = ("--min-date", args.min_date) if args.min_date else ()
            steps.append(
                Step(
                    corpus,
                    stage,
                    python_command(SCRIPTS["crawl_notices"], *arguments),
                    outputs=(paths.raw, paths.raw.parent / "attachments"),
                    notes=(
                        "증분(update) 모드만 사용합니다. --full(원본 삭제 후 재수집)은 쓰지 않습니다.",
                        "크롤러 출력 경로가 고정되어 있어 운영 원본에 바로 추가됩니다 "
                        "(실행 전 원본 백업은 보호 단계에서 구현).",
                    ),
                )
            )
        elif stage == "crawl":
            crawled = work / "crawled_syllabi.jsonl"
            steps.append(
                Step(
                    corpus,
                    stage,
                    python_command(
                        SCRIPTS["crawl_syllabi"],
                        "--year",
                        str(args.year),
                        "--semester",
                        args.semester,
                        "--output",
                        str(crawled),
                    ),
                    outputs=(crawled, paths.raw),
                    notes=(
                        "작업 폴더의 새 파일에 수집하므로 기존 원본을 덮어쓰지 않습니다.",
                        "수집 결과를 (연도, 학기, 강좌번호) 기준으로 기존 원본에 누적 병합합니다 "
                        "(병합은 보호 단계에서 구현).",
                        "Chrome 브라우저와 인터넷 연결이 필요합니다.",
                    ),
                )
            )
        elif stage == "preprocess":
            script = SCRIPTS[f"preprocess_{corpus}"]
            arguments = ["--input", str(paths.raw), "--output", str(documents)]
            if corpus == "syllabi":
                # 출력이 이번 실행 전용 작업 폴더이므로 교체해도 운영 데이터와 무관하다.
                arguments.append("--overwrite")
            steps.append(
                Step(
                    corpus,
                    stage,
                    python_command(script, *arguments),
                    inputs=(paths.raw,),
                    outputs=(documents, documents.with_suffix(".report.json")),
                )
            )
            current_documents = documents
        elif stage == "chunk":
            steps.append(
                Step(
                    corpus,
                    stage,
                    python_command(
                        SCRIPTS["chunk"],
                        "--input",
                        str(current_documents),
                        "--output",
                        str(chunks),
                    ),
                    inputs=(current_documents,),
                    outputs=(chunks, chunks.with_suffix(".report.json")),
                )
            )
            current_chunks = chunks
        elif stage == "check":
            steps.append(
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
                    inputs=(current_chunks,),
                    notes=("입력 형식만 검사합니다. 모델을 불러오지 않습니다.",),
                )
            )
        elif stage == "embed":
            arguments = [
                "index",
                "--corpus",
                corpus,
                "--input",
                str(current_chunks),
                "--db",
                str(staging_db),
                "--device",
                device,
                "--batch-size",
                batch_size,
            ]
            env: dict[str, str] = {}
            if args.offline:
                arguments.append("--offline")
                env["HF_HUB_OFFLINE"] = "1"
            notes = [
                f"운영 DB({display_path(paths.db)})를 임시 DB로 복사한 뒤 임시 DB에만 색인합니다 "
                "(복사는 보호 단계에서 구현).",
                "운영 DB 반영은 검증 후 별도 승인 옵션으로만 합니다.",
            ]
            if device == AUTO:
                notes.append(
                    "--device auto: 실행 직전에 CUDA를 감지해 cuda/배치 64 또는 cpu/배치 8을 씁니다."
                )
            steps.append(
                Step(
                    corpus,
                    stage,
                    python_command(SCRIPTS["embed"], *arguments),
                    inputs=(current_chunks,),
                    outputs=(staging_db,),
                    env=env,
                    notes=tuple(notes),
                )
            )
    return steps


def build_plan(args: argparse.Namespace, run_id: str | None = None) -> Plan:
    """검증을 통과한 옵션으로 실행 계획을 만든다. 파일을 만들지 않는다."""
    run_id = run_id or make_run_id()
    run_dir = RUNS_DIR / run_id
    corpora = selected_corpora(args)
    stages = selected_stages(args)
    device, batch_size = resolve_embed_device(args.device)
    steps: list[Step] = []
    for corpus in corpora:
        steps.extend(build_corpus_steps(corpus, stages, run_dir, run_id, args, device, batch_size))
    return Plan(run_id, run_dir, corpora, stages, device, batch_size, tuple(steps))


def check_plan_inputs(plan: Plan) -> list[str]:
    """실행 전에 필요한 파일이 있는지 읽기만 해서 확인한다.

    앞 단계가 이번 실행에서 만들 파일은 '생성 예정'으로 보고 통과시킨다.

    Returns:
        문제 목록. 비었으면 통과.
    """
    problems: list[str] = []
    if not Path(sys.executable).is_file():
        problems.append(f"Python 실행 파일을 찾을 수 없습니다: {sys.executable}")
    for script in sorted({Path(step.command[1]) for step in plan.steps}):
        if not script.is_file():
            problems.append(f"스크립트가 없습니다: {display_path(script)}")

    planned: set[Path] = set()
    reported: set[Path] = set()
    for step in plan.steps:
        for path in step.inputs:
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
# 출력
# ============================================================


def display_path(path: Path) -> str:
    """프로젝트 루트 기준 상대 경로(루트 밖이면 절대 경로)를 돌려준다."""
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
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


def print_plan(plan: Plan, dry_run: bool) -> None:
    """실행 계획 요약을 출력한다."""
    print("=" * 72)
    print("four-leaf 검색 데이터 파이프라인" + (" [DRY-RUN]" if dry_run else ""))
    print("=" * 72)
    print(f"실행 ID   : {plan.run_id}")
    print(f"Python    : {sys.executable}")
    print(f"프로젝트  : {PROJECT_ROOT}")
    print(f"작업 폴더 : {display_path(plan.run_dir)}" + (" (dry-run이라 만들지 않음)" if dry_run else ""))
    print(f"대상      : {', '.join(CORPUS_LABELS[c] for c in plan.corpora)}")
    print(f"단계      : {' → '.join(plan.stages)}")
    if "embed" in plan.stages:
        device = "auto (실행 시 감지)" if plan.device == AUTO else plan.device
        batch = "auto" if plan.batch_size == AUTO else plan.batch_size
        print(f"임베딩    : 장치 {device}, 배치 {batch}")
    print("-" * 72)


# ============================================================
# 실행
# ============================================================

Runner = Callable[..., subprocess.CompletedProcess]


def child_env(step: Step) -> dict[str, str]:
    """자식 프로세스 환경 변수(현재 환경 + UTF-8 출력 + 단계별 추가 값)."""
    return {**os.environ, **CHILD_ENV, **step.env}


def run_steps(
    plan: Plan,
    dry_run: bool,
    runner: Runner = subprocess.run,
    clock: Callable[[], float] = time.perf_counter,
) -> int:
    """계획한 단계를 순서대로 실행한다. 실패하면 즉시 멈춘다.

    Args:
        plan: 실행 계획.
        dry_run: True면 명령을 보여주기만 한다.
        runner: 명령 실행 함수(테스트에서 바꿔 끼운다).
        clock: 시간 측정 함수.

    Returns:
        종료 코드. 0 성공, 실패하면 그 단계의 종료 코드(중단은 130).
    """
    total = len(plan.steps)
    started = clock()
    for number, step in enumerate(plan.steps, 1):
        print(f"\n[{number}/{total}] {step.title}")
        print(f"  명령: {format_command(step.command)}")
        for path in step.inputs:
            print(f"  입력: {display_path(path)}")
        for path in step.outputs:
            print(f"  출력: {display_path(path)}")
        if step.env:
            print("  환경: " + " ".join(f"{key}={value}" for key, value in step.env.items()))
        for note in step.notes:
            print(f"  안내: {note}")

        if dry_run:
            print("  → dry-run: 실행하지 않음")
            continue

        step_started = clock()
        try:
            result = runner(
                list(step.command),
                cwd=PROJECT_ROOT,
                env=child_env(step),
                shell=False,
                check=False,
            )
        except KeyboardInterrupt:
            print(f"\n[중단] {step.title} 도중 사용자가 중단했습니다.")
            print_rerun_hint(plan, step)
            return 130
        except OSError as exc:
            print(f"\n[실패] {step.title}: 명령을 시작하지 못했습니다: {exc}")
            return 1
        elapsed = clock() - step_started
        if result.returncode != 0:
            print(
                f"\n[실패] {step.title} — 종료 코드 {result.returncode} "
                f"({format_seconds(elapsed)}). 이후 단계는 실행하지 않습니다."
            )
            print_rerun_hint(plan, step)
            return result.returncode
        print(f"  → 완료 ({format_seconds(elapsed)})")

    print("\n" + "=" * 72)
    if dry_run:
        print(f"dry-run 완료: {total}개 단계 계획을 확인했습니다. 아무것도 실행하지 않았습니다.")
    else:
        print(f"전체 완료: {total}개 단계, {format_seconds(clock() - started)}")
    print("=" * 72)
    return 0


def print_rerun_hint(plan: Plan, step: Step) -> None:
    """실패한 단계부터 다시 실행하는 명령을 안내한다."""
    print(
        "  다시 실행: python run_pipeline.py "
        f"--corpus {step.corpus} --from-stage {step.stage}"
        + (" --check-only" if plan.stages[-1] == "check" else "")
    )


def configure_stdout() -> None:
    """콘솔이 표현하지 못하는 문자가 있어도 출력 때문에 멈추지 않게 한다."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


def main(argv: Sequence[str] | None = None, runner: Runner = subprocess.run) -> int:
    """옵션을 검증하고 계획을 만들어 실행한다.

    Returns:
        종료 코드. 0 성공, 1 입력 확인·실행 실패, 2 잘못된 옵션 또는 실행 차단.
    """
    configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)

    errors = validate_args(args)
    if errors:
        for error in errors:
            print(f"[옵션 오류] {error}", file=sys.stderr)
        return 2

    if not args.dry_run and not REAL_EXECUTION_ENABLED:
        print(
            "[실행 차단] 원본 백업·강의계획서 누적 병합·임시 VectorDB 반영 등 데이터 보호 기능이\n"
            "아직 완성되지 않아 실제 실행을 막았습니다. 계획 확인은 --dry-run을 붙여 실행하세요.",
            file=sys.stderr,
        )
        return 2

    plan = build_plan(args)
    print_plan(plan, args.dry_run)

    problems = check_plan_inputs(plan)
    if problems:
        print("[실행 전 확인 실패]")
        for problem in problems:
            print(f"  - {problem}")
        print("아무 단계도 실행하지 않았습니다.")
        return 1

    return run_steps(plan, args.dry_run, runner=runner)


if __name__ == "__main__":
    raise SystemExit(main())
