import importlib.util
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "knowledge/preprocessing/preprocess_notices.py"
spec = importlib.util.spec_from_file_location("preprocess_notices_test", SOURCE)
pre = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pre)


def test_manual_transcription_replaces_broken_ocr(tmp_path, monkeypatch):
    monkeypatch.setattr(pre, "OCR_OVERRIDE_DIR", tmp_path)
    (tmp_path / "1.md").write_text("졸업학점 140학점", encoding="utf-8")
    raw = tmp_path / "raw.jsonl"
    rows = [
        {"post_id": "1", "title": "졸업요건", "url": "u1", "ocr_text": "140확점"},
        {"post_id": "2", "title": "다른 공지", "url": "u2", "ocr_text": "그대로"},
        {
            "post_id": "https://x/board.php?bo_table=a&wr_id=1",
            "title": "URL id",
            "ocr_text": "깨짐",
        },
    ]
    raw.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )

    documents, _ = pre.prepare(raw)
    by_post = {d["metadata"]["post_id"]: d for d in documents}

    assert by_post["1"]["text"] == "졸업학점 140학점"
    assert by_post["1"]["metadata"]["text_extraction"] == "manual"
    assert by_post["2"]["text"] == "그대로"
    assert by_post["2"]["metadata"]["text_extraction"] == "ocr"
    assert by_post["https://x/board.php?bo_table=a&wr_id=1"]["text"] == "졸업학점 140학점"
