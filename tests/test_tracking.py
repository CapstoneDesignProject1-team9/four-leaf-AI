import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tracking", ROOT / "eval" / "tracking.py")
tracking = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tracking)

HEADER = "Dataset,Score Source,Model,Topic,Metric,N,Mean\n"


def test_record_run_keeps_only_claude_all_topic(tmp_path):
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        HEADER
        + "student,Claude,Base Model,ALL,Overall Score,60,1.35\n"
        + "student,Claude,Base Model + RAG,ALL,Overall Score,60,2.8\n"
        + "student,Claude,Base Model,curriculum,Overall Score,10,9\n"  # 주제별 행은 제외
        + "student,Human,Base Model,ALL,Overall Score,60,9\n"  # 사람 점수 행은 제외
        + "student,Claude,Base Model,ALL,Clarity,60,9\n",  # 추적하지 않는 지표는 제외
        encoding="utf-8",
    )
    path = tracking.record_run(
        csv_path, "실험 A", date="2026-12-04", commit="abc1234", runs_dir=tmp_path / "runs"
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "20261204_실험-A.json"
    assert record["n_items"] == 60 and record["git_commit"] == "abc1234"
    assert record["conditions"] == {
        "Base Model": {"Overall Score": 1.35},
        "Base Model + RAG": {"Overall Score": 2.8},
    }
