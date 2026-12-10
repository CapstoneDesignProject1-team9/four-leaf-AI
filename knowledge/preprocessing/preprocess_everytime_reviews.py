"""에브리타임 강의평을 전처리한다. 표준 라이브러리만 쓰고 원본은 고치지 않는다.

HTML 태그·제어 문자를 지우고 이메일·주민번호·전화번호를 가린 뒤, 강의평마다 해시를 붙인다.
지금 튜터 RAG는 공지·강의계획서만 쓰므로 이 데이터는 검색에 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import tempfile
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "knowledge/raw/everytime_lectures/reviews.jsonl"
DEFAULT_OUTPUT = ROOT / "knowledge/processed/everytime_lectures/reviews_clean.jsonl"
VERSION = "everytime-preprocess-v1"

EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.UNICODE)
PHONE = re.compile(
    r"(?<!\d)(?:(?:\+82[ .-]?(?:0)?|0)(?:1[016789]|2|[3-6][1-5]|70))"
    r"[ .-]?\d{3,4}[ .-]?\d{4}(?!\d)"
)
RESIDENT_ID = re.compile(r"(?<!\d)\d{6}[ -]?[1-8]\d{6}(?!\d)")


def digest(value: str) -> str:
    """문자열의 SHA-256 해시를 구한다.

    Args:
        value: 원문.

    Returns:
        16진수 해시.
    """
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize(value: str) -> str:
    """HTML 엔티티·태그를 풀고 공백·줄바꿈·제어 문자를 정리한다.

    Args:
        value: 강의평 원문.

    Returns:
        정리한 문자열.
    """
    text = unicodedata.normalize("NFC", html.unescape(value))
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</?(?:p|div|span|b|strong|i|em)\b[^>]*>", "", text, flags=re.I)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "").replace("\u200b", "").replace("\u00a0", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def mask_personal_data(text: str) -> tuple[str, dict]:
    """이메일·주민번호·전화번호를 자리표시자로 가린다.

    Args:
        text: 강의평.

    Returns:
        (가린 문자열, 종류별 가린 개수). 0개인 종류는 뺀다.
    """
    counts = {}
    for name, pattern, token in (
        ("email", EMAIL, "[EMAIL]"),
        ("resident_id", RESIDENT_ID, "[RESIDENT_ID]"),
        ("phone", PHONE, "[PHONE]"),
    ):
        text, counts[name] = pattern.subn(token, text)
    return text, {name: count for name, count in counts.items() if count}


def optional_text(value) -> str | None:
    """문자열이면 정리해서, 비었거나 문자열이 아니면 None."""
    return normalize(value) if isinstance(value, str) and normalize(value) else None


def numeric(value, *, integer=False):
    """평점·추천 수 같은 숫자 필드를 검증한다.

    Args:
        value: 원본 값.
        integer: 정수여야 하는지. 아니면 0~5 사이 실수(평점)로 본다.

    Returns:
        검증한 숫자. 잘못된 값이면 None.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    if integer:
        return int(value) if float(value).is_integer() else None
    return float(value) if value <= 5 else None


def clean_record(row: dict) -> dict:
    """강의평 레코드 하나를 검증하고 정리한다.

    Args:
        row: 원본 레코드.

    Returns:
        정리한 레코드(개인정보를 가리고 해시를 붙임).

    Raises:
        ValueError: 강의 ID나 본문이 잘못됐을 때. 메시지가 제외 사유 코드다.
    """
    lecture_id = str(row.get("lecture_id") or "")
    if not re.fullmatch(r"[0-9]+", lecture_id):
        raise ValueError("invalid_lecture_id")
    if not isinstance(row.get("content"), str):
        raise ValueError("invalid_content_type")
    content_before_mask = normalize(row["content"])
    if not content_before_mask:
        raise ValueError("empty_content")
    semester = optional_text(row.get("semester"))
    review_id = optional_text(row.get("review_id"))
    source_hash = optional_text(row.get("source_hash"))
    # Identity is determined BEFORE masking; distinct private data must not
    # collapse two unrelated reviews into a single record.
    identity = (
        review_id
        or source_hash
        or digest(json.dumps([semester, content_before_mask], ensure_ascii=False))
    )
    content, masks = mask_personal_data(content_before_mask)
    result = {
        "schema_version": 1,
        "preprocessing_version": VERSION,
        "document_id": "everytime_" + digest(lecture_id + "\n" + identity),
        "lecture_id": lecture_id,
        "review_id": review_id,
        "course_name": optional_text(row.get("course_name")),
        "professor": optional_text(row.get("professor")),
        "semester": semester,
        "rating": numeric(row.get("rating")),
        "recommendation_count": numeric(row.get("recommendation_count"), integer=True),
        "content": content,
        "content_hash": digest(content),
        "source_type": "everytime_review",
        # Canonical known source: never copy session/query tokens into output.
        "source_url": f"https://everytime.kr/lecture/view/{lecture_id}?tab=article",
        "source_hash": source_hash,
        "crawled_at": optional_text(row.get("crawled_at")),
        "recommendation_updated_at": optional_text(row.get("recommendation_updated_at")),
        "pii_masks": masks,
    }
    flags = []
    for field in ("course_name", "professor", "semester", "rating", "recommendation_count"):
        if result[field] is None:
            flags.append("missing_or_invalid_" + field)
    if not review_id and not source_hash:
        flags.append("content_based_identity")
    result["quality_flags"] = flags
    return result


def prepare(source: Path) -> tuple[list[dict], dict]:
    """원본 JSONL 전체를 정리한다. 잘못된 줄은 사유를 세고 건너뛴다.

    같은 강의평이 여러 번 있으면 한 번만 쓰고, 내용이 다르면 충돌로 센다.

    Args:
        source: 원본 JSONL.

    Returns:
        (정리한 레코드, 건수·제외 사유 보고서).
    """
    records = {}
    rejected = Counter()
    blank = duplicates = conflicts = input_count = 0
    examples = []
    # Iterate lines so a malformed input row cannot invalidate good rows.
    with source.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                blank += 1
                continue
            input_count += 1
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("not_object")
                clean = clean_record(raw)
            except (json.JSONDecodeError, ValueError) as exc:
                reason = "invalid_json" if isinstance(exc, json.JSONDecodeError) else str(exc)
                rejected[reason] += 1
                if len(examples) < 100:
                    examples.append({"line": number, "reason": reason})
                continue
            key = clean["document_id"]
            if key in records:
                duplicates += 1
                if records[key]["content_hash"] != clean["content_hash"]:
                    conflicts += 1
            # Append-ordered snapshots: last input occurrence wins, including
            # updated ratings/votes. Preserve distinct IDs with identical text.
            records[key] = clean
    rows = [records[key] for key in sorted(records)]
    masks = Counter()
    flags = Counter()
    for row in rows:
        masks.update(row["pii_masks"])
        flags.update(row["quality_flags"])
    report = {
        "schema_version": 1,
        "preprocessing_version": VERSION,
        "input_records": input_count,
        "blank_lines": blank,
        "output_reviews": len(rows),
        "duplicates_removed": duplicates,
        "duplicate_content_conflicts": conflicts,
        "rejected_records": sum(rejected.values()),
        "rejection_reasons": dict(rejected),
        "rejected_line_examples": examples,
        "quality_flags": dict(flags),
        "masked_reviews": sum(bool(row["pii_masks"]) for row in rows),
        "pii_mask_counts": dict(masks),
        "unique_lectures": len({row["lecture_id"] for row in rows}),
        "short_reviews_retained_under_20_chars": sum(len(row["content"]) < 20 for row in rows),
        "max_content_characters": max((len(row["content"]) for row in rows), default=0),
        "limitations": [
            "Pattern-based PII masking is not a guarantee of full anonymization.",
            "Names, student IDs, addresses and indirect identifiers require separate review.",
            "Same lecture/review ID: last input row wins; distinct review IDs remain separate.",
            "Missing professor is preserved; no faculty/course identity is inferred.",
        ],
    }
    assert input_count == len(rows) + duplicates + sum(rejected.values())
    return rows, report


def file_hash(path: Path) -> str:
    """파일 내용의 SHA-256 해시를 구한다. 원본이 바뀌지 않았는지 확인할 때 쓴다.

    Args:
        path: 파일 경로.

    Returns:
        16진수 해시.
    """
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_write(path: Path, text: str) -> None:
    """파일을 임시 파일에 쓴 뒤 바꿔치기해, 중간에 실패해도 반쯤 쓴 파일이 남지 않게 한다.

    Args:
        path: 출력 경로.
        text: 쓸 내용.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def run(source: Path, output: Path, report_path: Path) -> dict:
    """전처리를 실행하고 출력과 보고서를 저장한다.

    Args:
        source: 원본 JSONL.
        output: 출력 JSONL.
        report_path: 보고서 JSON.

    Returns:
        보고서.

    Raises:
        ValueError: 경로가 겹치거나 원본을 덮어쓰려 할 때.
        RuntimeError: 처리 중 원본 파일이 바뀌었을 때.
    """
    source, output, report_path = [
        path.expanduser().resolve() for path in (source, output, report_path)
    ]
    if len({source, output, report_path}) != 3:
        raise ValueError("입력·출력·보고서 경로는 모두 달라야 합니다.")
    for destination in (output, report_path):
        if destination.exists() and source.samefile(destination):
            raise ValueError("원본과 같은 파일을 덮어쓸 수 없습니다.")
    before_hash = file_hash(source)
    rows, report = prepare(source)
    if file_hash(source) != before_hash:
        raise RuntimeError("처리 중 원본이 변경됐습니다. 수집을 중단하고 다시 실행하세요.")
    if not rows:
        raise ValueError("유효한 리뷰가 없어 기존 결과를 보존하고 중단합니다.")
    report.update(
        input_sha256=before_hash,
        input_path=str(source),
        output_path=str(output),
        generated_at=datetime.now(UTC).isoformat(),
    )
    output_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    report["output_sha256"] = digest(output_text)
    atomic_write(output, output_text)
    atomic_write(report_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main(argv=None) -> int:
    """명령줄 진입점.

    Args:
        argv: 인자 목록. None이면 ``sys.argv``.

    Returns:
        종료 코드.
    """
    parser = argparse.ArgumentParser(description="에타 리뷰 전처리: 원본 보존, 청킹·임베딩 없음")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report_path = args.report or args.output.with_suffix(".report.json")
    try:
        report = run(args.input, args.output, report_path)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"전처리 실패: {exc}")
        return 1
    print(
        f"입력 {report['input_records']} / 출력 {report['output_reviews']} / "
        f"중복 제거 {report['duplicates_removed']} / 제외 {report['rejected_records']}"
    )
    print(f"개인정보 패턴 마스킹 리뷰: {report['masked_reviews']}개")
    print(f"결과: {args.output.resolve()}\n보고서: {report_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
