"""평가 실행 기록(실험 추적)과 웹 결과 페이지용 JSON 내보내기.

evaluate.py는 실행할 때마다 *_condition_summary.csv를 덮어쓴다. 그래서 실행이 끝날 때
조건별 핵심 지표만 eval/runs/<날짜>_<이름>.json으로 따로 남겨, 학습 설정·프롬프트를 바꿨을 때
점수가 어떻게 변했는지 비교할 수 있게 한다.

사용법 (four-leaf-AI/에서):
    # 이미 있는 요약 CSV를 실행 기록으로 남기기
    python eval/tracking.py record --summary eval/student_condition_summary.csv --name "v3 60문항" --date 2026-11-07
    # 프런트엔드 /results 페이지용 JSON 만들기
    python eval/tracking.py export --out ../four-leaf-frontend/src/data/results.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
RUNS_DIR = EVAL_DIR / "runs"
HUMAN_DIR = EVAL_DIR / "human_eval"

CONDITIONS = [
    "Base Model",
    "Base Model + RAG",
    "Base Model + Student LoRA",
    "Base Model + Student LoRA + RAG",
]
# 실행 기록과 결과 페이지에 싣는 Claude 채점 지표. 1~5점 척도, 환각률·ROUGE-L은 0~1.
TRACKED_METRICS = [
    "Overall Score",
    "Accuracy",
    "Groundedness",
    "Completeness",
    "Usefulness",
    "Hallucination Rate",
    "ROUGE-L",
    "Generation Latency (s)",
]
HUMAN_FIELDS = [
    "n_items",
    "accuracy_mean",
    "correct_pct",
    "abstain_pct",
    "other_semester_pct",
    "hallucination_pct",
    "no_majority_pct",
]


def _read(path: Path) -> list[dict[str, str]]:
    """CSV를 dict 목록으로 읽는다(BOM 허용)."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _num(value: str | None) -> float | None:
    """문자열을 소수 넷째 자리까지의 숫자로 바꾼다. 비었거나 숫자가 아니면 None."""
    try:
        return round(float(value), 4) if value not in (None, "") else None
    except ValueError:
        return None


def _git_commit() -> str | None:
    """현재 커밋의 짧은 해시. git이 없으면 None."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=EVAL_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def summarize(summary_csv: Path) -> tuple[dict[str, dict[str, float | None]], int | None]:
    """요약 CSV에서 전체 주제(ALL)·Claude 채점의 조건별 지표 평균을 뽑는다."""
    conditions: dict[str, dict[str, float | None]] = {}
    n_items = None
    for row in _read(summary_csv):
        if row.get("Topic") != "ALL" or row.get("Score Source") != "Claude":
            continue
        if row["Metric"] not in TRACKED_METRICS:
            continue
        conditions.setdefault(row["Model"], {})[row["Metric"]] = _num(row["Mean"])
        if row["Metric"] == "Overall Score":
            n_items = int(float(row["N"]))
    return conditions, n_items


def record_run(
    summary_csv: Path,
    name: str,
    *,
    date: str | None = None,
    note: str = "",
    judge_model: str | None = None,
    commit: str | None = None,
    runs_dir: Path = RUNS_DIR,
) -> Path:
    """요약 CSV 하나를 실행 기록 JSON으로 저장하고 그 경로를 돌려준다."""
    conditions, n_items = summarize(summary_csv)
    if not conditions:
        raise ValueError(f"Claude 채점 요약(Topic=ALL)이 없습니다: {summary_csv}")
    created = date or datetime.now().strftime("%Y-%m-%d %H:%M")
    slug = re.sub(r"[^0-9A-Za-z가-힣]+", "-", name).strip("-") or "run"
    stamp = re.sub(r"[^0-9]", "", created)[:12]
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{stamp}_{slug}.json"
    record = {
        "id": path.stem,
        "name": name,
        "created_at": created,
        "git_commit": commit or _git_commit(),
        "summary_file": summary_csv.name,
        "n_items": n_items,
        "judge_model": judge_model,
        "note": note,
        "conditions": conditions,
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _human() -> dict:
    """사람 평가 요약·검정·평가자 일치도. 파일이 없으면 빈 값."""
    summary_path = HUMAN_DIR / "student_human_summary.csv"
    if not summary_path.exists():
        return {}
    summary = {}
    for row in _read(summary_path):
        summary.setdefault(row["scope"], {})[row["model"]] = {
            k: _num(row.get(k)) for k in HUMAN_FIELDS
        }
    tests = [
        {
            "scope": r["scope"],
            "metric": r["metric"],
            "contrast": r["contrast"],
            "n": _num(r["n_items"]),
            "mean_diff": _num(r["mean_diff"]),
            "cohen_dz": _num(r["cohen_dz"]),
            "holm_p": _num(r["holm_p"]),
        }
        for r in _read(HUMAN_DIR / "student_human_tests.csv")
    ]
    agreement = [
        {"metric": r["metric"], "statistic": r["statistic"], "value": _num(r["value"])}
        for r in _read(HUMAN_DIR / "student_human_agreement.csv")
        if r["model"] == "all" and r["raters"] == "all"
    ]
    return {"summary": summary, "tests": tests, "agreement": agreement}


def export(out: Path, summary_csv: Path, tests_csv: Path) -> dict:
    """결과 페이지가 읽는 JSON 한 개를 만든다."""
    claude, n_items = summarize(summary_csv)
    topics: dict[str, dict[str, float | None]] = {}
    for row in _read(summary_csv):
        if (
            row.get("Score Source") == "Claude"
            and row["Metric"] == "Overall Score"
            and row["Topic"] != "ALL"
        ):
            topics.setdefault(row["Topic"], {})[row["Model"]] = _num(row["Mean"])
    tests = [
        {
            "metric": r["Metric"],
            "hypothesis": r["Hypothesis"],
            "n": _num(r["N"]),
            "mean_diff": _num(r["Mean Difference"]),
            "ci_low": _num(r["CI95_Lower"]),
            "ci_high": _num(r["CI95_Upper"]),
            "cohen_dz": _num(r["Cohen_dz"]),
            "p_holm": _num(r["p_Holm"]),
        }
        for r in _read(tests_csv)
        if r.get("Score Source") == "Claude" and r["Metric"] in TRACKED_METRICS
    ]
    runs = sorted(
        (json.loads(p.read_text(encoding="utf-8")) for p in RUNS_DIR.glob("*.json")),
        key=lambda r: r["created_at"],
    )
    data = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "conditions": CONDITIONS,
        "metrics": TRACKED_METRICS,
        "claude": {"n_items": n_items, "overall": claude, "topics": topics, "tests": tests},
        "human": _human(),
        "runs": runs,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def main() -> None:
    """명령(record, export)을 실행한다."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="요약 CSV를 실행 기록으로 저장")
    rec.add_argument("--summary", type=Path, default=EVAL_DIR / "student_condition_summary.csv")
    rec.add_argument("--name", required=True)
    rec.add_argument("--date", help="YYYY-MM-DD (기본: 지금)")
    rec.add_argument("--note", default="")
    rec.add_argument("--judge-model")
    rec.add_argument("--commit", help="결과를 만든 커밋 (지난 실행을 기록할 때)")
    exp = sub.add_parser("export", help="결과 페이지용 JSON 생성")
    exp.add_argument("--out", type=Path, required=True)
    exp.add_argument("--summary", type=Path, default=EVAL_DIR / "student_condition_summary.csv")
    exp.add_argument("--tests", type=Path, default=EVAL_DIR / "student_hypothesis_tests.csv")
    args = parser.parse_args()
    if args.command == "record":
        path = record_run(
            args.summary,
            args.name,
            date=args.date,
            note=args.note,
            judge_model=args.judge_model,
            commit=args.commit,
        )
        print(f"실행 기록 저장: {path}")
    else:
        data = export(args.out, args.summary, args.tests)
        print(f"결과 JSON 저장: {args.out} (실행 기록 {len(data['runs'])}개)")


if __name__ == "__main__":
    main()
