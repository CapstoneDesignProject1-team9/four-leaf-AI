"""크롤링 원본 JSONL의 검증·누적 병합·상태 기록 도구. 표준 라이브러리만 쓴다.

공지 크롤러, 강의계획서 크롤러, run_pipeline.py가 함께 쓴다.

- ``read_jsonl``: 깨진 줄이 있으면 줄 번호와 함께 실패한다(조용히 건너뛰지 않는다).
- ``merge_syllabi``: (연도, 학기, 강좌번호)로 강의계획서를 누적 병합한다. 다른 학기는 보존하고,
  같은 강좌는 갱신하며, 더 불완전한 새 수집 결과로 기존 레코드를 덮어쓰지 않는다.
- ``compare_notices``·``compare_syllabi``: 병합 전후를 비교해 신규·수정·유지·중복·누락을 센다.
- ``write_status``: 크롤러 실행 상태를 JSON으로 남긴다. 시작할 때 ``running``을 써 두므로
  프로세스가 강제로 끝나면 ``running``이 남아 비정상 종료를 알 수 있다.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# 크롤러 종료 코드 (argparse 오류는 2)
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_INCOMPLETE = 3
EXIT_INTERRUPTED = 130

STATUS_RUNNING = "running"
STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_INCOMPLETE = "incomplete"
STATUS_INTERRUPTED = "interrupted"
STATUS_EMPTY = "empty"

STATUS_EXIT_CODES = {
    STATUS_OK: EXIT_OK,
    STATUS_FAILED: EXIT_FAILED,
    STATUS_EMPTY: EXIT_FAILED,
    STATUS_INCOMPLETE: EXIT_INCOMPLETE,
    STATUS_INTERRUPTED: EXIT_INTERRUPTED,
}


class RawDataError(ValueError):
    """원본 JSONL이 손상됐거나 병합 결과가 안전하지 않을 때."""


# ============================================================
# 파일 입출력
# ============================================================


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """JSONL을 읽는다. 빈 줄은 건너뛰고, 깨진 줄이 있으면 실패한다.

    Args:
        path: JSONL 경로.

    Returns:
        레코드 목록.

    Raises:
        RawDataError: JSON 오류이거나 객체가 아닌 줄이 있을 때(줄 번호 포함).
        OSError: 파일을 읽지 못했을 때.
    """
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RawDataError(f"{path}: {number}번째 줄 JSON 오류: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise RawDataError(f"{path}: {number}번째 줄이 JSON 객체가 아닙니다")
            records.append(record)
    return records


def _atomic_write_text(path: Path, text: str) -> None:
    """같은 폴더의 임시 파일에 쓴 뒤 바꿔치기한다. 실패하면 기존 파일이 그대로 남는다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False, suffix=".tmp"
        ) as file:
            temporary = file.name
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and Path(temporary).exists():
            Path(temporary).unlink()


def write_jsonl_atomic(path: Path, records: Iterable[dict[str, Any]]) -> None:
    """레코드를 JSONL로 원자적으로 저장한다."""
    text = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records
    )
    _atomic_write_text(path, text)


def write_json_atomic(path: Path, payload: Any) -> None:
    """JSON 파일을 원자적으로 저장한다."""
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def file_sha256(path: Path) -> str:
    """파일 내용의 SHA-256."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def backup_file(path: Path) -> Path | None:
    """파일을 바꾸기 전에 ``<이름>.bak``으로 복사해 둔다.

    Returns:
        백업 경로. 원본이 없으면 None.
    """
    path = Path(path)
    if not path.exists():
        return None
    backup = path.with_name(path.name + ".bak")
    shutil.copy2(path, backup)
    return backup


# ============================================================
# 실행 상태
# ============================================================


def write_status(path: Path | None, status: str, **fields: Any) -> None:
    """크롤러 실행 상태를 기록한다. ``path``가 None이면 아무것도 하지 않는다."""
    if path is None:
        return
    payload = {
        "status": status,
        "exit_code": STATUS_EXIT_CODES.get(status),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        **fields,
    }
    write_json_atomic(path, payload)


def read_status(path: Path) -> dict[str, Any] | None:
    """상태 파일을 읽는다. 없거나 깨졌으면 None."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


# ============================================================
# 공지사항
# ============================================================

NOTICE_VOLATILE_FIELDS = ("crawled_at", "page")


def notice_key(record: dict[str, Any]) -> str:
    """공지 식별자(post_id). 없으면 빈 문자열."""
    return str(record.get("post_id") or "").strip()


def notice_fingerprint(record: dict[str, Any]) -> str:
    """공지 내용 비교값. 크롤러의 content_hash가 있으면 그대로 쓴다."""
    if record.get("content_hash"):
        return str(record["content_hash"])
    stable = {k: v for k, v in record.items() if k not in NOTICE_VOLATILE_FIELDS}
    return hashlib.sha256(
        json.dumps(stable, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def validate_notices(records: Iterable[dict[str, Any]]) -> list[str]:
    """공지 레코드의 필수 필드를 검사한다.

    Returns:
        문제 목록(레코드 순번 포함). 비었으면 통과.
    """
    issues: list[str] = []
    for index, record in enumerate(records, 1):
        if not notice_key(record):
            issues.append(f"{index}번째 공지: post_id가 없습니다")
        if not str(record.get("url") or "").strip():
            issues.append(f"{index}번째 공지: url이 없습니다")
        if "title" not in record:
            issues.append(f"{index}번째 공지: title이 없습니다")
        if not isinstance(record.get("attachments", []), list):
            issues.append(f"{index}번째 공지: attachments가 배열이 아닙니다")
    return issues


@dataclass
class Comparison:
    """병합 전후 비교 결과.

    Attributes:
        before: 기존 레코드 수(줄 수).
        after: 병합 후 레코드 수(줄 수).
        new: 새로 생긴 키.
        updated: 내용이 바뀐 키.
        unchanged: 그대로인 키.
        duplicates: 병합 결과 안에서 같은 키가 반복된 횟수.
        lost: 기존에 있었는데 병합 결과에서 사라진 키 목록.
    """

    before: int = 0
    after: int = 0
    new: int = 0
    updated: int = 0
    unchanged: int = 0
    duplicates: int = 0
    lost: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON 보고서용 dict."""
        return asdict(self)


def _compare(before, after, key_fn, fingerprint_fn) -> Comparison:
    old = {}
    for record in before:
        key = key_fn(record)
        if key:
            old[key] = fingerprint_fn(record)
    seen: dict[Any, str] = {}
    duplicates = 0
    for record in after:
        key = key_fn(record)
        if not key:
            continue
        if key in seen:
            duplicates += 1
        seen[key] = fingerprint_fn(record)
    result = Comparison(before=len(before), after=len(after), duplicates=duplicates)
    for key, fingerprint in seen.items():
        if key not in old:
            result.new += 1
        elif old[key] != fingerprint:
            result.updated += 1
        else:
            result.unchanged += 1
    result.lost = sorted(_format_key(key) for key in old if key not in seen)
    return result


def _format_key(key: Any) -> str:
    return "/".join(key) if isinstance(key, tuple) else str(key)


def compare_notices(before: list[dict], after: list[dict]) -> Comparison:
    """기존 공지와 병합 결과를 post_id로 비교한다."""
    return _compare(before, after, notice_key, notice_fingerprint)


# ============================================================
# 강의계획서
# ============================================================

SEMESTER_ALIASES = {
    "1st semester": "1학기",
    "first semester": "1학기",
    "2nd semester": "2학기",
    "second semester": "2학기",
    "summer semester": "계절학기(하계)",
    "winter semester": "계절학기(동계)",
}


def _text(value: Any) -> str:
    if value is None or isinstance(value, (dict, list)):
        return ""
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def normalize_semester(value: Any) -> str:
    """영문 학기 표기를 한국어로 바꾼다. preprocess_syllabi.py와 같은 규칙."""
    semester = _text(value)
    return SEMESTER_ALIASES.get(semester.casefold(), semester)


def syllabus_key(record: dict[str, Any]) -> tuple[str, str, str] | None:
    """(연도, 학기, 강좌번호). 강좌번호가 없으면 None. preprocess_syllabi.py와 같은 규칙."""
    code = _text(record.get("course_code")).upper()
    if not code:
        return None
    year = _text(record.get("year")) or "unknown"
    semester = normalize_semester(record.get("semester")) or "unknown"
    return year, semester, code


def syllabus_tab_count(record: dict[str, Any]) -> int:
    """내용이 있는 강의계획서 탭 수."""
    syllabus = record.get("syllabus")
    if not isinstance(syllabus, dict):
        return 0
    return sum(1 for value in syllabus.values() if _text(value))


def syllabus_has_content(record: dict[str, Any]) -> bool:
    """탭 본문이나 content 중 하나라도 내용이 있는지."""
    return syllabus_tab_count(record) > 0 or bool(_text(record.get("content")))


def _completeness(record: dict[str, Any]) -> tuple[int, int]:
    return syllabus_tab_count(record), len(str(record.get("content") or ""))


def syllabus_fingerprint(record: dict[str, Any]) -> str:
    """강의계획서 레코드 전체 비교값."""
    return hashlib.sha256(
        json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def validate_syllabus(record: dict[str, Any]) -> list[str]:
    """새로 수집한 강의계획서 한 건을 검사한다.

    Returns:
        문제 목록. 비었으면 통과.
    """
    issues = []
    for name in ("course_code", "course_name", "year", "semester"):
        if not _text(record.get(name)):
            issues.append(f"{name} 없음")
    if "syllabus" in record and not isinstance(record["syllabus"], dict):
        issues.append("syllabus가 객체가 아님")
    if not syllabus_has_content(record):
        issues.append("강의계획서 본문 없음")
    return issues


@dataclass
class MergeStats:
    """강의계획서 병합 결과 건수.

    Attributes:
        existing_records: 기존 원본 줄 수.
        existing_courses: 기존 원본의 서로 다른 강좌 수.
        crawled_records: 이번에 수집한 줄 수.
        new: 새로 추가한 강좌.
        updated: 내용이 바뀌어 갱신한 강좌.
        unchanged: 이번에 다시 수집했지만 그대로인 강좌.
        kept_existing: 새 결과가 기존보다 불완전해 기존을 유지한 강좌.
        duplicates: 같은 강좌가 반복돼 하나로 합친 횟수(기존+수집).
        invalid: 필수 값이 없어 병합하지 않은 수집 레코드.
        preserved_without_key: 강좌번호가 없어 비교하지 못하고 그대로 보존한 기존 레코드.
        merged: 병합 결과 줄 수.
        issues: 병합하지 않은 레코드의 사유.
    """

    existing_records: int = 0
    existing_courses: int = 0
    crawled_records: int = 0
    new: int = 0
    updated: int = 0
    unchanged: int = 0
    kept_existing: int = 0
    duplicates: int = 0
    invalid: int = 0
    preserved_without_key: int = 0
    merged: int = 0
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON 보고서용 dict."""
        return asdict(self)

    def summary(self) -> str:
        """한 줄 요약."""
        return (
            f"기존 {self.existing_courses}개 강좌 → 병합 {self.merged}줄 "
            f"(신규 {self.new}, 수정 {self.updated}, 유지 {self.unchanged}, "
            f"기존 유지 {self.kept_existing}, 중복 정리 {self.duplicates}, 실패 {self.invalid})"
        )


def merge_syllabi(
    existing: list[dict[str, Any]], crawled: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], MergeStats]:
    """새로 수집한 강의계획서를 기존 원본에 누적 병합한다.

    - 키는 (연도, 학기, 강좌번호)다. 다른 학기·다른 강좌의 기존 레코드는 그대로 남긴다.
    - 같은 강좌는 새 레코드로 바꾼다. 단, 새 레코드의 탭 수가 기존보다 적으면 기존을 유지한다.
    - 기존 원본 안의 중복은 더 완전한 레코드 하나로 합친다.
    - 필수 값이 없거나 본문이 빈 수집 레코드는 병합하지 않는다.
    - 순서: 기존 순서를 유지하고 신규 강좌는 수집 순서대로 뒤에 붙인다.

    Returns:
        (병합 결과, 건수).

    Raises:
        RawDataError: 병합 결과에서 기존 강좌가 빠지는 등 불변 조건이 깨졌을 때.
    """
    stats = MergeStats(existing_records=len(existing), crawled_records=len(crawled))
    merged: list[dict[str, Any]] = []
    positions: dict[tuple[str, str, str], int] = {}

    for record in existing:
        key = syllabus_key(record)
        if key is None:
            stats.preserved_without_key += 1
            merged.append(record)
            continue
        if key in positions:
            stats.duplicates += 1
            current = merged[positions[key]]
            if _completeness(record) >= _completeness(current):
                merged[positions[key]] = record
            continue
        positions[key] = len(merged)
        merged.append(record)
    existing_keys = set(positions)
    stats.existing_courses = len(existing_keys)

    touched: dict[tuple[str, str, str], str] = {}
    for index, record in enumerate(crawled, 1):
        problems = validate_syllabus(record)
        key = syllabus_key(record)
        if problems or key is None:
            stats.invalid += 1
            stats.issues.append(f"수집 {index}번째: {', '.join(problems) or '강좌번호 없음'}")
            continue
        if key in touched:
            stats.duplicates += 1
        if key not in positions:
            positions[key] = len(merged)
            merged.append(record)
            touched[key] = "new"
            continue
        current = merged[positions[key]]
        if syllabus_tab_count(record) < syllabus_tab_count(current):
            if touched.get(key) != "new":
                touched[key] = "kept"
            continue
        if syllabus_fingerprint(record) == syllabus_fingerprint(current):
            touched.setdefault(key, "unchanged")
            continue
        merged[positions[key]] = record
        if touched.get(key) != "new":
            touched[key] = "updated"

    for outcome in touched.values():
        if outcome == "new":
            stats.new += 1
        elif outcome == "updated":
            stats.updated += 1
        elif outcome == "kept":
            stats.kept_existing += 1
        else:
            stats.unchanged += 1
    stats.merged = len(merged)

    merged_keys = {syllabus_key(record) for record in merged} - {None}
    if not existing_keys <= merged_keys:
        raise RawDataError("병합 결과에서 기존 강좌가 빠졌습니다")
    expected = stats.existing_courses + stats.new + stats.preserved_without_key
    if stats.merged != expected:
        raise RawDataError(f"병합 건수 불일치: 결과 {stats.merged}, 예상 {expected}")
    return merged, stats


def compare_syllabi(before: list[dict], after: list[dict]) -> Comparison:
    """기존 강의계획서와 병합 결과를 (연도, 학기, 강좌번호)로 비교한다."""
    return _compare(before, after, syllabus_key, syllabus_fingerprint)


def count_without_key(records: Iterable[dict[str, Any]], corpus: str) -> int:
    """식별자가 없는 레코드 수."""
    key_fn = notice_key if corpus == "notices" else syllabus_key
    return sum(1 for record in records if not key_fn(record))
