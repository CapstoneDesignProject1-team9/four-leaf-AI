"""run_pipeline.py의 CLI 검증·실행 계획·단계 제어 테스트.

실제 크롤링·임베딩은 하지 않는다. 명령 실행은 가짜 runner로 바꿔 끼운다.
"""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from pathlib import Path
from unittest import mock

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
    assert stage_pairs(plan) == [("notices", s) for s in rp.STAGES] + [
        ("syllabi", s) for s in rp.STAGES
    ]


def test_commands_use_current_python_without_shell_strings():
    plan = rp.build_plan(parse("--year", "2026", "--semester", "2학기"), run_id="RUN")
    for step in plan.steps:
        assert step.command[0] == sys.executable
        assert isinstance(step.command, tuple)
        assert Path(step.command[1]).is_absolute()


def test_notice_crawl_uses_update_mode_only():
    plan = rp.build_plan(parse("--corpus", "notices", "--min-date", "2022-01-01"), run_id="RUN")
    crawl = plan.steps[0]
    assert crawl.command[2:] == ("--min-date", "2022-01-01")
    for forbidden in ("--full", "--resume-full", "--repair-pdfs"):
        assert forbidden not in crawl.command


def test_syllabus_crawl_writes_to_run_dir_not_raw():
    plan = rp.build_plan(
        parse("--corpus", "syllabi", "--year", "2026", "--semester", "1학기"), run_id="RUN"
    )
    command = plan.steps[0].command
    output = Path(command[command.index("--output") + 1])
    assert output.is_relative_to(rp.RUNS_DIR / "RUN")
    assert output != rp.CORPUS_PATHS["syllabi"].raw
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
        if step.stage == "embed":
            db = Path(step.command[step.command.index("--db") + 1])
            assert db.is_relative_to(rp.STAGING_DB_DIR)


def test_later_stages_chain_run_outputs():
    plan = rp.build_plan(parse("--corpus", "notices", "--skip-crawl"), run_id="RUN")
    preprocess, chunk, check, embed = plan.steps
    assert chunk.inputs == (preprocess.outputs[0],)
    assert check.inputs == (chunk.outputs[0],)
    assert embed.inputs == (chunk.outputs[0],)


def test_from_stage_uses_production_files_as_first_input():
    plan = rp.build_plan(parse("--corpus", "notices", "--from-stage", "chunk"), run_id="RUN")
    assert [s.stage for s in plan.steps] == ["chunk", "check", "embed"]
    assert plan.steps[0].inputs == (rp.CORPUS_PATHS["notices"].documents,)
    plan = rp.build_plan(parse("--corpus", "syllabi", "--from-stage", "embed"), run_id="RUN")
    assert plan.steps[0].inputs == (rp.CORPUS_PATHS["syllabi"].chunks,)


def test_check_only_stops_before_embed():
    plan = rp.build_plan(parse("--skip-crawl", "--check-only"), run_id="RUN")
    assert plan.stages == ("preprocess", "chunk", "check")
    assert all(step.stage != "embed" for step in plan.steps)


def test_device_and_offline_options():
    plan = rp.build_plan(parse("--corpus", "notices", "--from-stage", "embed"), run_id="RUN")
    embed = plan.steps[0]
    assert plan.device == rp.AUTO and "--offline" not in embed.command
    plan = rp.build_plan(
        parse("--corpus", "notices", "--from-stage", "embed", "--device", "cuda", "--offline"),
        run_id="RUN",
    )
    embed = plan.steps[0]
    command = embed.command
    assert command[command.index("--device") + 1] == "cuda"
    assert command[command.index("--batch-size") + 1] == "64"
    assert "--offline" in command and embed.env == {"HF_HUB_OFFLINE": "1"}
    plan = rp.build_plan(
        parse("--corpus", "notices", "--from-stage", "embed", "--device", "cpu"), run_id="RUN"
    )
    assert plan.steps[0].command[-1] == "8"


# ---------------------------------------------------------------- 입력 확인


def test_missing_first_input_is_reported_and_planned_outputs_are_not():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        fake = rp.CorpusPaths(
            raw=root / "raw.jsonl",
            documents=root / "documents.jsonl",
            chunks=root / "chunks.jsonl",
            db=root / "db",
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
    assert "[10/10]" in out and "dry-run 완료" in out
    assert rp.RUNS_DIR.exists() == before_runs
    assert rp.STAGING_DB_DIR.exists() == before_staging


def test_run_steps_stops_on_first_failure():
    plan = rp.build_plan(parse("--corpus", "notices", "--skip-crawl"), run_id="RUN")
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
    assert "--from-stage chunk" in out.getvalue()


def test_run_steps_reports_time_and_success():
    args = parse("--corpus", "notices", "--from-stage", "check", "--check-only")
    plan = rp.build_plan(args, run_id="RUN")
    ticks = iter([0.0, 1.0, 3.5, 4.0])

    def runner(command, **kwargs):
        return subprocess.CompletedProcess(command, 0)

    with redirect_stdout(io.StringIO()) as out:
        code = rp.run_steps(plan, dry_run=False, runner=runner, clock=lambda: next(ticks))
    assert code == 0
    assert "완료 (2.5초)" in out.getvalue()
    assert "전체 완료: 1개 단계, 4.0초" in out.getvalue()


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
