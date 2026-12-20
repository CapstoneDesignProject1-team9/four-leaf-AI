"""run_pipeline.py의 CLI 검증·실행 계획·단계 제어 테스트.

실제 크롤링·임베딩은 하지 않는다. 명령 실행은 가짜 runner로 바꿔 끼운다.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from pathlib import Path
from unittest import mock

import pytest

import run_pipeline as rp

TODAY = date(2026, 12, 21)


def parse(*argv: str):
    return rp.build_parser().parse_args(list(argv))


def errors_for(*argv: str) -> list[str]:
    return rp.validate_args(parse(*argv), today=TODAY)


def run_main(*argv: str, runner=None) -> tuple[int, str, str]:
    calls = []

    def fake_runner(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = rp.main(list(argv), runner=runner or fake_runner)
    if runner is None:
        assert calls == [], "dry-run/차단 상태에서는 명령을 실행하면 안 된다"
    return code, out.getvalue(), err.getvalue()


def stage_pairs(plan) -> list[tuple[str, str]]:
    return [(step.corpus, step.stage) for step in plan.steps]


def crawler_step(plan, corpus):
    return next(
        step
        for step in plan.steps
        if step.corpus == corpus and step.stage == "crawl" and step.command
    )


# ---------------------------------------------------------------- 옵션 검증


def test_default_all_requires_syllabus_term():
    errors = errors_for("--dry-run")
    assert len(errors) == 1
    assert "--year --semester" in errors[0]


def test_valid_combinations_pass():
    assert errors_for("--dry-run", "--year", "2026", "--semester", "2학기") == []
    assert errors_for("--corpus", "notices", "--min-date", "2022-01-01") == []
    assert errors_for("--corpus", "syllabi", "--year", "2026", "--semester", "1학기") == []
    assert errors_for("--skip-crawl") == []
    assert errors_for("--from-stage", "chunk", "--check-only") == []
    assert errors_for("--from-stage", "embed", "--device", "cuda", "--offline") == []


def test_skip_crawl_and_from_stage_conflict():
    assert "함께 쓸 수 없습니다" in errors_for("--skip-crawl", "--from-stage", "chunk")[0]


def test_check_only_with_from_stage_embed_has_nothing_to_run():
    assert "실행할 단계가 없습니다" in errors_for("--check-only", "--from-stage", "embed")[0]


def test_syllabus_options_rejected_for_notices():
    errors = errors_for("--corpus", "notices", "--year", "2026")
    assert errors and "강의계획서 옵션" in errors[0]


def test_syllabus_options_rejected_without_crawl():
    errors = errors_for("--corpus", "syllabi", "--skip-crawl", "--year", "2026")
    assert errors and "크롤링에만" in errors[0]


def test_syllabus_crawl_requires_both_year_and_semester():
    errors = errors_for("--corpus", "syllabi", "--year", "2026")
    assert errors and "크롤링하려면 --semester를 지정" in errors[0]


def test_year_range_checked():
    errors = errors_for("--corpus", "syllabi", "--year", "1999", "--semester", "1학기")
    assert any("--year는" in error for error in errors)


def test_min_date_rules():
    assert "공지사항 옵션" in errors_for(
        "--corpus", "syllabi", "--year", "2026", "--semester", "1학기", "--min-date", "2022-01-01"
    )[0]
    no_crawl = errors_for("--corpus", "notices", "--skip-crawl", "--min-date", "2022-01-01")
    assert "크롤링에만" in no_crawl[0]
    assert "YYYY-MM-DD" in errors_for("--corpus", "notices", "--min-date", "2022/01/01")[0]
    assert "오늘" in errors_for("--corpus", "notices", "--min-date", "2027-01-01")[0]


def test_embed_options_rejected_with_check_only():
    errors = errors_for("--corpus", "notices", "--check-only", "--device", "cpu", "--offline")
    assert errors and "--device, --offline" in errors[0]


def test_invalid_choices_exit_by_argparse():
    for argv in (["--corpus", "everytime"], ["--from-stage", "merge"], ["--semester", "3학기"]):
        with redirect_stderr(io.StringIO()):
            try:
                parse(*argv)
            except SystemExit as exc:
                assert exc.code == 2
            else:
                raise AssertionError(f"{argv}가 통과하면 안 된다")


# ---------------------------------------------------------------- 실행 계획


def test_default_plan_runs_every_stage_for_both_corpora():
    plan = rp.build_plan(parse("--year", "2026", "--semester", "2학기"), run_id="RUN")
    assert plan.stages == rp.STAGES
    # 단계마다 실행 작업과 검증 작업이 짝을 이룬다.
    per_corpus = [
        ("crawl", "작업 공간 준비"),
        ("crawl", "크롤러 실행"),
        ("crawl", "결과 검증"),
        ("preprocess", "전처리 실행"),
        ("preprocess", "결과 검증"),
        ("chunk", "청킹 실행"),
        ("chunk", "결과 검증"),
        ("check", "입력 형식 검사"),
        ("check", "기존 VectorDB 보존 검사"),
        ("embed", "임시 DB 준비"),
        ("embed", "색인"),
        ("embed", "색인 검증"),
        ("embed", "보존·컬렉션 검증"),
    ]
    assert [(s.corpus, s.stage, s.label) for s in plan.steps] == [
        (corpus, stage, label) for corpus in rp.CORPORA for stage, label in per_corpus
    ]
    assert len({step.key for step in plan.steps}) == len(plan.steps)


def test_commands_use_current_python_without_shell_strings():
    plan = rp.build_plan(parse("--year", "2026", "--semester", "2학기"), run_id="RUN")
    for step in plan.steps:
        if step.action is not None:
            assert step.command == ()
            continue
        assert step.command[0] == sys.executable
        assert isinstance(step.command, tuple)
        assert Path(step.command[1]).is_absolute()


def test_notice_crawl_uses_update_mode_only():
    plan = rp.build_plan(parse("--corpus", "notices", "--min-date", "2022-01-01"), run_id="RUN")
    crawl = crawler_step(plan, "notices")
    assert crawl.command[-2:] == ("--min-date", "2022-01-01")
    for forbidden in ("--full", "--resume-full", "--repair-pdfs"):
        assert forbidden not in crawl.command


def test_syllabus_crawl_writes_to_run_dir_not_raw():
    plan = rp.build_plan(
        parse("--corpus", "syllabi", "--year", "2026", "--semester", "1학기"), run_id="RUN"
    )
    command = crawler_step(plan, "syllabi").command
    for option in ("--output", "--crawl-file", "--status-file"):
        path = Path(command[command.index(option) + 1])
        assert path.is_relative_to(rp.RUNS_DIR / "RUN")
        assert path != rp.CORPUS_PATHS["syllabi"].raw
    assert "--append" not in command and "--manual-details" not in command


def test_processed_outputs_and_db_stay_out_of_production_paths():
    plan = rp.build_plan(parse("--year", "2026", "--semester", "2학기"), run_id="RUN")
    production = {
        path
        for paths in rp.CORPUS_PATHS.values()
        for path in (paths.documents, paths.chunks, paths.db)
    }
    for step in plan.steps:
        if step.stage in {"preprocess", "chunk", "embed"}:
            for output in step.outputs:
                assert output not in production
        if step.stage == "embed" and step.command:
            db = Path(step.command[step.command.index("--db") + 1])
            assert db.is_relative_to(rp.STAGING_DB_DIR)


def test_later_stages_chain_run_outputs():
    plan = rp.build_plan(parse("--corpus", "notices", "--skip-crawl"), run_id="RUN")
    preprocess, chunk, check, index = (
        next(s for s in plan.steps if s.label == label)
        for label in ("전처리 실행", "청킹 실행", "입력 형식 검사", "색인")
    )
    assert chunk.inputs == (preprocess.outputs[0],)
    assert check.inputs == (chunk.outputs[0],)
    assert index.inputs == (chunk.outputs[0],)


def test_from_stage_uses_production_files_as_first_input():
    plan = rp.build_plan(parse("--corpus", "notices", "--from-stage", "chunk"), run_id="RUN")
    assert [s.stage for s in plan.steps] == ["chunk"] * 2 + ["check"] * 2 + ["embed"] * 4
    assert plan.steps[0].inputs == (rp.CORPUS_PATHS["notices"].documents,)
    plan = rp.build_plan(parse("--corpus", "syllabi", "--from-stage", "embed"), run_id="RUN")
    assert plan.steps[0].inputs == (rp.CORPUS_PATHS["syllabi"].chunks,)


def test_check_only_stops_before_embed():
    plan = rp.build_plan(parse("--skip-crawl", "--check-only"), run_id="RUN")
    assert plan.stages == ("preprocess", "chunk", "check")
    assert all(step.stage != "embed" for step in plan.steps)


def index_step(plan):
    return next(step for step in plan.steps if step.label == "색인")


def test_device_and_offline_options():
    plan = rp.build_plan(parse("--corpus", "notices", "--from-stage", "embed"), run_id="RUN")
    embed = index_step(plan)
    assert plan.device == rp.AUTO and "--offline" not in embed.command
    plan = rp.build_plan(
        parse("--corpus", "notices", "--from-stage", "embed", "--device", "cuda", "--offline"),
        run_id="RUN",
    )
    embed = index_step(plan)
    command = embed.command
    assert command[command.index("--device") + 1] == "cuda"
    assert command[command.index("--batch-size") + 1] == "64"
    assert "--offline" in command and embed.env == {"HF_HUB_OFFLINE": "1"}
    plan = rp.build_plan(
        parse("--corpus", "notices", "--from-stage", "embed", "--device", "cpu"), run_id="RUN"
    )
    assert index_step(plan).command[-1] == "8"


# ---------------------------------------------------------------- 입력 확인


def test_missing_first_input_is_reported_and_planned_outputs_are_not():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        fake = rp.CorpusPaths(
            raw=root / "raw.jsonl",
            documents=root / "documents.jsonl",
            chunks=root / "chunks.jsonl",
            db=root / "db",
            collection="test",
        )
        with mock.patch.dict(rp.CORPUS_PATHS, {"notices": fake}):
            plan = rp.build_plan(parse("--corpus", "notices", "--skip-crawl"), run_id="RUN")
            problems = rp.check_plan_inputs(plan)
            assert len(problems) == 1 and "raw.jsonl" in problems[0]

            fake.raw.write_text("{}\n", encoding="utf-8")
            assert rp.check_plan_inputs(plan) == []

            args = parse("--corpus", "notices", "--from-stage", "check")
            plan = rp.build_plan(args, run_id="RUN")
            problems = rp.check_plan_inputs(plan)
            assert len(problems) == 1 and "chunks.jsonl" in problems[0]


# ---------------------------------------------------------------- 실행 제어


def test_real_execution_is_blocked():
    code, out, err = run_main("--corpus", "notices")
    assert code == 2 and "실행 차단" in err and out == ""


def test_option_error_exit_code():
    code, _, err = run_main("--dry-run", "--skip-crawl", "--from-stage", "chunk")
    assert code == 2 and "[옵션 오류]" in err


def test_dry_run_creates_nothing_and_runs_nothing():
    before_runs = rp.RUNS_DIR.exists()
    before_staging = rp.STAGING_DB_DIR.exists()
    code, out, _ = run_main("--dry-run", "--year", "2026", "--semester", "2학기")
    assert code == 0
    assert "[26/26]" in out and "dry-run 완료" in out
    assert rp.RUNS_DIR.exists() == before_runs
    assert rp.STAGING_DB_DIR.exists() == before_staging


def commands_only(plan):
    return rp.Plan(**{**plan.__dict__, "steps": tuple(s for s in plan.steps if s.command)})


def test_run_steps_stops_on_first_failure():
    plan = commands_only(rp.build_plan(parse("--corpus", "notices", "--skip-crawl"), run_id="RUN"))
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        assert kwargs["shell"] is False
        assert kwargs["cwd"] == rp.PROJECT_ROOT
        assert kwargs["env"]["PYTHONUTF8"] == "1"
        return subprocess.CompletedProcess(command, 3 if len(calls) == 2 else 0)

    with redirect_stdout(io.StringIO()) as out:
        code = rp.run_steps(plan, dry_run=False, runner=runner)
    assert code == 3
    assert len(calls) == 2  # preprocess 성공, chunk 실패 후 check/embed는 실행하지 않음
    assert "--resume RUN --from-stage chunk" in out.getvalue()


def test_run_steps_reports_time_and_success():
    args = parse("--corpus", "notices", "--from-stage", "check", "--check-only")
    plan = commands_only(rp.build_plan(args, run_id="RUN"))
    ticks = iter([0.0, 1.0, 3.5, 4.0])

    def runner(command, **kwargs):
        return subprocess.CompletedProcess(command, 0)

    with redirect_stdout(io.StringIO()) as out:
        code = rp.run_steps(plan, dry_run=False, runner=runner, clock=lambda: next(ticks))
    assert code == 0
    assert "완료 (2.5초)" in out.getvalue()
    assert "전체 완료: 1개 작업, 4.0초" in out.getvalue()


def test_run_steps_handles_keyboard_interrupt():
    plan = rp.build_plan(parse("--corpus", "notices", "--skip-crawl"), run_id="RUN")

    def runner(command, **kwargs):
        raise KeyboardInterrupt

    with redirect_stdout(io.StringIO()) as out:
        code = rp.run_steps(plan, dry_run=False, runner=runner)
    assert code == 130 and "[중단]" in out.getvalue()


def test_format_seconds():
    assert rp.format_seconds(2.34) == "2.3초"
    assert rp.format_seconds(62.5) == "1분 2.5초"
    assert rp.format_seconds(3725) == "1시간 2분 5초"


# ================================================================ 2단계: 크롤링 데이터 보호


def test_preprocess_reads_merged_work_raw_after_crawl():
    plan = rp.build_plan(parse("--corpus", "notices"), run_id="RUN")
    preprocess = next(step for step in plan.steps if step.stage == "preprocess")
    work_raw = rp.work_paths(rp.RUNS_DIR / "RUN", "notices").raw
    assert preprocess.inputs == (work_raw,)
    assert preprocess.command[preprocess.command.index("--input") + 1] == str(work_raw)

    plan = rp.build_plan(parse("--corpus", "notices", "--skip-crawl"), run_id="RUN")
    assert plan.steps[0].inputs == (rp.CORPUS_PATHS["notices"].raw,)


def test_notice_crawler_writes_only_to_work_dir():
    plan = rp.build_plan(parse("--corpus", "notices"), run_id="RUN")
    command = crawler_step(plan, "notices").command
    work = rp.work_paths(rp.RUNS_DIR / "RUN", "notices")
    assert command[command.index("--output") + 1] == str(work.raw)
    assert command[command.index("--attachment-dir") + 1] == str(work.attachments)
    assert command[command.index("--status-file") + 1] == str(work.crawl_status)


def test_every_planned_output_stays_inside_run_or_staging_dirs():
    for argv in (
        ("--year", "2026", "--semester", "2학기"),
        ("--skip-crawl",),
        ("--corpus", "syllabi", "--from-stage", "chunk"),
    ):
        assert rp.check_plan_safety(rp.build_plan(parse(*argv), run_id="RUN")) == []

    plan = rp.build_plan(parse("--corpus", "notices", "--skip-crawl"), run_id="RUN")
    bad = rp.Step("notices", "chunk", ("x",), outputs=(rp.CORPUS_PATHS["notices"].chunks,))
    unsafe = rp.Plan(**{**plan.__dict__, "steps": (*plan.steps, bad)})
    problems = rp.check_plan_safety(unsafe)
    assert len(problems) == 1 and "운영 경로" in problems[0]


def test_run_id_collision_is_avoided(tmp_path):
    (tmp_path / "20261221-120000").mkdir()
    assert rp.choose_run_id("20261221-120000", tmp_path) == "20261221-120000-2"
    first = rp.allocate_run_dir("20261221-120000", tmp_path)
    second = rp.allocate_run_dir("20261221-120000", tmp_path)
    assert first[0] == "20261221-120000-2" and second[0] == "20261221-120000-3"
    assert first[1].is_dir() and second[1].is_dir()


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """운영 경로·작업 폴더를 모두 임시 디렉터리로 바꾼다."""
    production = tmp_path / "production"
    for corpus in rp.CORPORA:
        collection = rp.CORPUS_PATHS[corpus].collection
        monkeypatch.setitem(
            rp.CORPUS_PATHS,
            corpus,
            rp.CorpusPaths(
                raw=production / corpus / "raw.jsonl",
                documents=production / corpus / "documents.jsonl",
                chunks=production / corpus / "chunks.jsonl",
                db=production / corpus / "db",
                collection=collection,
            ),
        )
    monkeypatch.setattr(rp, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(rp, "STAGING_DB_DIR", tmp_path / "staging")
    monkeypatch.setattr(rp, "BACKUPS_DIR", tmp_path / "backups")
    return tmp_path


def jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), "utf-8")


def notice(post_id, content_hash=None):
    return {
        "post_id": post_id,
        "title": f"공지 {post_id}",
        "url": f"https://example.test/?wr_id={post_id}",
        "attachments": [],
        "content_hash": content_hash or f"h{post_id}",
    }


def course(code, semester="2학기", text="내용"):
    return {
        "year": "2026",
        "semester": semester,
        "course_code": code,
        "course_name": f"과목{code}",
        "syllabus": {"general": f"{code} {text}"},
        "content": f"{code} {text}",
    }


def status(work, value="ok", **fields):
    work.crawl_status.parent.mkdir(parents=True, exist_ok=True)
    work.crawl_status.write_text(json.dumps({"status": value, **fields}), "utf-8")


def test_seed_copies_production_and_verify_counts_changes(sandbox):
    production = rp.CORPUS_PATHS["notices"].raw
    jsonl(production, [notice("1"), notice("2")])
    before = production.read_bytes()
    work = rp.work_paths(sandbox / "runs" / "R", "notices")

    seed = rp.seed_work_raw("notices", work)
    assert seed["records"] == 2 and work.raw.read_bytes() == before

    # 크롤러가 작업 복사본만 갱신했다고 가정: 1건 수정, 1건 신규
    jsonl(work.raw, [notice("1"), notice("2", "h2-new"), notice("3")])
    status(work, stats={"failed": 0})
    summary = rp.verify_crawl_result("notices", work)
    assert (summary["new"], summary["updated"], summary["unchanged"]) == (1, 1, 1)
    comparison = json.loads(work.crawl_report.read_text("utf-8"))["comparison"]
    assert (comparison["new"], comparison["updated"], comparison["unchanged"]) == (1, 1, 1)
    assert production.read_bytes() == before  # 운영 원본은 그대로
    assert json.loads(work.crawl_report.read_text("utf-8"))["comparison"]["after"] == 3


@pytest.mark.parametrize(
    ("crawler_status", "message"),
    [(None, "상태 파일이 없습니다"), ("running", "'running'"), ("failed", "'failed'")],
)
def test_verify_rejects_abnormal_crawler_status(sandbox, crawler_status, message):
    jsonl(rp.CORPUS_PATHS["notices"].raw, [notice("1")])
    work = rp.work_paths(sandbox / "runs" / "R", "notices")
    rp.seed_work_raw("notices", work)
    if crawler_status:
        status(work, crawler_status, reason="테스트")
    with pytest.raises(rp.PipelineError, match=message):
        rp.verify_crawl_result("notices", work)


def test_verify_rejects_lost_empty_corrupted_and_changed_data(sandbox):
    production = rp.CORPUS_PATHS["notices"].raw
    jsonl(production, [notice("1"), notice("2")])
    work = rp.work_paths(sandbox / "runs" / "R", "notices")
    rp.seed_work_raw("notices", work)
    status(work)

    jsonl(work.raw, [notice("1")])
    with pytest.raises(rp.PipelineError, match="사라졌습니다"):
        rp.verify_crawl_result("notices", work)

    work.raw.write_text("", "utf-8")
    with pytest.raises(rp.PipelineError, match="비었습니다"):
        rp.verify_crawl_result("notices", work)

    work.raw.write_text('{"post_id": "1"\n', "utf-8")
    with pytest.raises(rp.PipelineError, match="손상"):
        rp.verify_crawl_result("notices", work)

    jsonl(work.raw, [notice("1"), notice("2"), {"title": "식별자 없음", "url": "u"}])
    with pytest.raises(rp.PipelineError, match="필수 필드"):
        rp.verify_crawl_result("notices", work)

    jsonl(work.raw, [notice("1"), notice("2")])
    jsonl(production, [notice("1"), notice("2"), notice("9")])  # 실행 중 운영 원본 변경
    with pytest.raises(rp.PipelineError, match="운영 원본이 바뀌었습니다"):
        rp.verify_crawl_result("notices", work)


def test_seed_rejects_corrupted_production_and_leaves_it_untouched(sandbox):
    production = rp.CORPUS_PATHS["notices"].raw
    production.parent.mkdir(parents=True)
    production.write_text('{"post_id": "1", "title": "a", "url": "u"}\n{깨짐\n', "utf-8")
    before = production.read_bytes()
    work = rp.work_paths(sandbox / "runs" / "R", "notices")
    with pytest.raises(rp.PipelineError, match="운영 원본을 읽지 못했습니다"):
        rp.seed_work_raw("notices", work)
    assert production.read_bytes() == before
    assert not work.raw.exists()


def test_syllabus_seed_without_production_warns_and_records(sandbox, capsys):
    db = rp.CORPUS_PATHS["syllabi"].db
    db.mkdir(parents=True)  # 원본 없이 색인된 운영 VectorDB가 있는 상황
    work = rp.work_paths(sandbox / "runs" / "R", "syllabi")
    rp.seed_work_raw("syllabi", work)
    out = capsys.readouterr().out
    seed = json.loads(work.seed.read_text("utf-8"))
    assert seed["production_exists"] is False and seed["production_db_exists"] is True
    assert "원본이 없습니다" in out and "VectorDB" in out
    assert json.loads(work.seed.read_text("utf-8"))["production_exists"] is False

    jsonl(work.raw, [course("A1")])
    status(work, counts={"failed": 0})
    summary = rp.verify_crawl_result("syllabi", work)
    assert summary["new"] == 1 and summary["before"] == 0


def test_syllabus_verify_keeps_other_semesters_and_rejects_duplicates(sandbox):
    production = rp.CORPUS_PATHS["syllabi"].raw
    jsonl(production, [course("A1", "1학기"), course("A1")])
    work = rp.work_paths(sandbox / "runs" / "R", "syllabi")
    rp.seed_work_raw("syllabi", work)
    status(work, counts={"failed": 0})

    jsonl(work.raw, [course("A1")])  # 1학기 데이터가 사라짐
    with pytest.raises(rp.PipelineError, match="사라졌습니다"):
        rp.verify_crawl_result("syllabi", work)

    jsonl(work.raw, [course("A1", "1학기"), course("A1"), course("A1")])
    with pytest.raises(rp.PipelineError, match="중복"):
        rp.verify_crawl_result("syllabi", work)

    jsonl(work.raw, [course("A1", "1학기"), course("A1", text="수정"), course("B1")])
    comparison = rp.verify_crawl_result("syllabi", work)
    assert (comparison["new"], comparison["updated"], comparison["unchanged"]) == (1, 1, 1)


def fake_crawler(records_by_corpus, crawler_status="ok"):
    """크롤러 명령 대신 작업 폴더의 --output과 --status-file만 갱신하는 가짜 runner."""
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        script = Path(command[1]).name
        if script.startswith("crawl_knu_"):
            corpus = "notices" if "notices" in script else "syllabi"
            output = Path(command[command.index("--output") + 1])
            existing = output.read_text("utf-8") if output.exists() else ""
            added = "".join(
                json.dumps(r, ensure_ascii=False) + "\n" for r in records_by_corpus[corpus]
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(existing + added, "utf-8")
            state = Path(command[command.index("--status-file") + 1])
            state.write_text(json.dumps({"status": crawler_status}), "utf-8")
            return subprocess.CompletedProcess(command, 0 if crawler_status == "ok" else 3)
        return subprocess.CompletedProcess(command, 0)

    return runner, calls


def crawl_only(plan):
    return rp.Plan(**{**plan.__dict__, "steps": tuple(s for s in plan.steps if s.stage == "crawl")})


def snapshot(root):
    return {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_crawl_stage_end_to_end_with_fake_crawler_keeps_production(sandbox):
    jsonl(rp.CORPUS_PATHS["notices"].raw, [notice("1")])
    jsonl(rp.CORPUS_PATHS["syllabi"].raw, [course("A1", "1학기")])
    before = snapshot(sandbox / "production")

    args = parse("--year", "2026", "--semester", "2학기", "--check-only")
    run_id, run_dir = rp.allocate_run_dir("RUN")
    plan = crawl_only(rp.build_plan(args, run_id))
    runner, calls = fake_crawler({"notices": [notice("2")], "syllabi": [course("B1")]})
    with redirect_stdout(io.StringIO()) as out:
        code = rp.run_steps(plan, dry_run=False, runner=runner)

    assert code == 0, out.getvalue()
    assert snapshot(sandbox / "production") == before
    assert len(calls) == 2  # 공지·강의계획서 크롤러
    for corpus, expected in (("notices", 2), ("syllabi", 2)):
        report = json.loads(rp.work_paths(run_dir, corpus).crawl_report.read_text("utf-8"))
        assert report["comparison"]["after"] == expected and report["comparison"]["new"] == 1
    assert "신규 1" in out.getvalue()


def test_crawl_stage_stops_on_incomplete_crawler_and_keeps_production(sandbox):
    jsonl(rp.CORPUS_PATHS["notices"].raw, [notice("1")])
    before = snapshot(sandbox / "production")
    run_id, _ = rp.allocate_run_dir("RUN")
    plan = rp.build_plan(parse("--corpus", "notices"), run_id)
    runner, calls = fake_crawler({"notices": [notice("2")]}, crawler_status="incomplete")
    with redirect_stdout(io.StringIO()) as out:
        code = rp.run_steps(plan, dry_run=False, runner=runner)
    assert code == 3
    assert len(calls) == 1  # 크롤러 이후 단계는 실행하지 않음
    assert snapshot(sandbox / "production") == before
    assert f"--resume {run_id} --from-stage crawl" in out.getvalue()


def test_internal_step_failure_stops_pipeline(sandbox):
    production = rp.CORPUS_PATHS["notices"].raw
    production.parent.mkdir(parents=True)
    production.write_text("{깨짐\n", "utf-8")
    run_id, _ = rp.allocate_run_dir("RUN")
    plan = rp.build_plan(parse("--corpus", "notices"), run_id)
    runner, calls = fake_crawler({"notices": []})
    with redirect_stdout(io.StringIO()) as out:
        code = rp.run_steps(plan, dry_run=False, runner=runner)
    assert code == 1 and calls == []
    assert "운영 데이터는 바꾸지 않았습니다" in out.getvalue()
