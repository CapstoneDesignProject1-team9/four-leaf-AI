"""경북대 IT대학 강의계획서(공개)를 Selenium으로 수집한다.

연도·학기·학과를 골라 조회한 뒤 과목마다 강의계획서 팝업의 탭(개요, 주차별 계획 등)을 읽는다.

저장 방식 (누적 병합):
    1. 이번 수집 결과는 먼저 임시 파일(--crawl-file, 기본: 출력 옆
       ``<이름>.crawl-<시각>.jsonl``)에만 쓴다. 기존 원본(--output)은 건드리지 않는다.
    2. 수집이 정상적으로 끝나면 (연도, 학기, 강좌번호) 기준으로 기존 원본에 병합한다.
       같은 강좌는 갱신하고, 다른 학기·다른 강좌는 그대로 보존하며, 중복은 하나로 합친다.
       새 결과가 기존보다 불완전하면(탭 수가 적으면) 기존 레코드를 유지한다.
    3. 병합 전 기존 원본은 ``<이름>.bak``으로 복사하고, 병합 결과는 원자적으로 교체한다.
    수집이 실패·중단되거나 결과가 비면 병합하지 않고 임시 파일을 남긴다.
    (예전의 덮어쓰기 동작은 없어졌고 --append는 호환용으로만 남았다.)

종료 코드:
    0 정상, 1 실패(조회·브라우저 오류, 결과 없음, 기존 원본 손상), 2 잘못된 인자,
    3 불완전(일부 강좌 실패, 병합은 됨), 130 사용자 중단.
    --status-file을 주면 같은 내용을 JSON으로 남긴다.

실행:
    python knowledge/crawlers/crawl_knu_syllabi.py --year 2026 --semester 2학기
"""

from __future__ import annotations

import argparse
import hashlib
import json
import queue
import re
import sys
import threading
import time
from datetime import date, datetime
from pathlib import Path

import raw_store
from selenium import webdriver
from selenium.common.exceptions import (
    StaleElementReferenceException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as ec
from selenium.webdriver.support.ui import WebDriverWait

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT_ROOT / "knowledge" / "raw" / "syllabi" / "knu_cs_syllabi.jsonl"
START_URL = "https://knuin.knu.ac.kr/public/stddm/lectPlnInqr.knu"
DEFAULT_TIMEOUT = 30
IT_COLLEGE_DEPARTMENTS = (
    "글로벌소프트웨어융합전공",
    "심화컴퓨팅전공",
    "인공지능컴퓨팅전공",
    "컴퓨터학부",
    "플랫폼소프트웨어전공",
)
GRID_ID = "grid01"
GRID_COLUMNS = {
    "year": 0,
    "semester": 1,
    "grade": 2,
    "category": 3,
    "college": 4,
    "department": 5,
    "course_code": 6,
    "course_name": 7,
    "credits": 8,
    "lecture_hours": 9,
    "practice_hours": 10,
    "instructor": 11,
    "class_time": 12,
    "actual_time": 13,
    "classroom": 14,
    "room": 15,
    "capacity": 16,
    "enrolled": 17,
}
SYLLABUS_TABS = {
    "general": "tabs1",
    "core_competencies": "tabs2",
    "evaluation_methods": "tabs3",
    "disability_support": "tabs4",
    "weekly_schedule": "tabs5",
    "course_evaluation": "tabs6",
}
COURSE_FIELDS = tuple(GRID_COLUMNS)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """명령줄 인자를 읽는다."""
    parser = argparse.ArgumentParser(description="경북대학교 IT대학 강의계획서 수집기")
    parser.add_argument("--year", type=int, default=date.today().year, help="개설연도")
    parser.add_argument(
        "--semester", default="2학기", help="개설학기 (예: 1학기, 2학기, 계절학기(하계))"
    )
    parser.add_argument(
        "--department",
        action="append",
        choices=IT_COLLEGE_DEPARTMENTS,
        help="조회할 IT대학 학과/전공. 생략하면 지정된 5개 모두 조회 (여러 번 지정 가능)",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT, help="누적 병합할 강의계획서 원본 JSONL"
    )
    parser.add_argument(
        "--crawl-file",
        type=Path,
        help="이번 수집 결과를 먼저 쓸 임시 JSONL (기본: 출력 옆 <이름>.crawl-<시각>.jsonl). "
        "이미 있으면 실패한다",
    )
    parser.add_argument("--status-file", type=Path, help="실행 상태(JSON)를 기록할 파일")
    parser.add_argument("--max-courses", type=int, default=0, help="최대 강좌 수 (0은 제한 없음)")
    parser.add_argument("--delay", type=float, default=0.25, help="과목 간 대기 시간(초)")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="요소 대기 시간(초)")
    parser.add_argument("--headless", action="store_true", help="브라우저 창 없이 실행")
    parser.add_argument(
        "--manual-details",
        action="store_true",
        help="브라우저에서 강의를 더블클릭하면 상세 내용을 자동 수집하고 창을 닫음",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="(호환용, 효과 없음) 이제 항상 기존 원본에 누적 병합한다",
    )
    return parser.parse_args(argv)


def make_driver(headless: bool = False) -> webdriver.Chrome:
    """크롬 드라이버를 만든다.

    Args:
        headless: 창 없이 실행할지.

    Returns:
        한국어·넓은 창으로 설정한 드라이버.
    """
    options = webdriver.ChromeOptions()
    options.add_argument("--lang=ko-KR")
    options.add_argument("--window-size=1600,1100")
    options.add_argument("--disable-notifications")
    if headless:
        options.add_argument("--headless=new")
    return webdriver.Chrome(options=options)


def wait_for_id(driver: webdriver.Chrome, element_id: str, timeout: int):
    """id로 요소가 나타날 때까지 기다린다.

    Args:
        driver: 드라이버.
        element_id: 요소 id.
        timeout: 최대 대기 시간(초).

    Returns:
        찾은 요소.
    """
    return WebDriverWait(driver, timeout).until(ec.presence_of_element_located((By.ID, element_id)))


def choose_websquare_option(
    driver: webdriver.Chrome, element_id: str, value: str, timeout: int
) -> None:
    """WebSquare 콤보박스(select 또는 커스텀 목록)에서 값을 고른다.

    Args:
        driver: 드라이버.
        element_id: 콤보박스 id.
        value: 고를 항목의 표시 이름.
        timeout: 최대 대기 시간(초).

    Raises:
        TimeoutException: 시간 안에 항목을 찾지 못했을 때.
    """
    wait_for_id(driver, element_id, timeout)
    tag_name = driver.execute_script(
        "const element = document.getElementById(arguments[0]); return element && element.tagName.toLowerCase();",
        element_id,
    )
    if tag_name == "select":
        script = """
          const select = document.getElementById(arguments[0]);
          if (!select) return false;
          const normalize = value => (value || '').replace(/\\s+/g, ' ').trim();
          const wanted = normalize(arguments[1]);
          const option = Array.from(select.options).find(item =>
            normalize(item.textContent) === wanted || normalize(item.value) === wanted
          );
          if (!option) return false;
          select.value = option.value;
          option.selected = true;
          select.dispatchEvent(new Event('input', { bubbles: true }));
          select.dispatchEvent(new Event('change', { bubbles: true }));
          return true;
        """
        for attempt in range(3):
            try:
                WebDriverWait(
                    driver,
                    timeout,
                    ignored_exceptions=(StaleElementReferenceException,),
                ).until(
                    lambda current: current.execute_script(
                        """
                        const select = document.getElementById(arguments[0]);
                        if (!select) return false;
                        const normalize = value => (value || '').replace(/\\s+/g, ' ').trim();
                        const wanted = normalize(arguments[1]);
                        return Array.from(select.options).some(item =>
                          normalize(item.textContent) === wanted || normalize(item.value) === wanted
                        );
                        """,
                        element_id,
                        value,
                    )
                )
                if driver.execute_script(script, element_id, value):
                    return
            except StaleElementReferenceException:
                if attempt == 2:
                    raise
                time.sleep(0.2)
        raise TimeoutException(f"{element_id}에서 '{value}' 선택지를 찾지 못했습니다.")

    for _ in range(3):
        try:
            element = wait_for_id(driver, element_id, timeout)
            element.click()
            options = driver.find_elements(
                By.XPATH, f"//*[normalize-space(.)={json.dumps(value, ensure_ascii=False)}]"
            )
            for option in options:
                if option.is_displayed() and option.is_enabled():
                    option.click()
                    return
            element.send_keys(value)
            element.send_keys(Keys.ENTER)
            return
        except StaleElementReferenceException:
            time.sleep(0.2)
    raise StaleElementReferenceException(
        f"{element_id}이 계속 갱신되어 '{value}'를 선택하지 못했습니다."
    )


def set_search_filters(driver: webdriver.Chrome, year: int, semester: str, timeout: int) -> None:
    """개설연도·학기·대학 조회 조건을 넣는다. 반영되지 않으면 세 번까지 다시 시도한다.

    Args:
        driver: 드라이버.
        year: 개설연도.
        semester: 개설학기.
        timeout: 최대 대기 시간(초).
    """
    for attempt in range(3):
        try:
            year_input = wait_for_id(driver, "schEstblYear___input", timeout)
            year_input.click()
            year_input.clear()
            year_input.send_keys(str(year))
            actual_year = driver.execute_script(
                "const input = document.getElementById('schEstblYear___input'); return input && input.value"
            )
            if actual_year != str(year):
                driver.execute_script(
                    """
                    const input = document.getElementById('schEstblYear___input');
                    input.value = arguments[0];
                    input.dispatchEvent(new Event('input', { bubbles: true }));
                    input.dispatchEvent(new Event('change', { bubbles: true }));
                    """,
                    str(year),
                )
            wait_for_id(driver, "schEstblYear___input", timeout).send_keys(Keys.TAB)
            actual_year = driver.execute_script(
                "const input = document.getElementById('schEstblYear___input'); return input && input.value"
            )
            if actual_year != str(year):
                raise RuntimeError(f"개설연도 입력 실패: 기대값={year}, 입력값={actual_year}")
            break
        except StaleElementReferenceException:
            if attempt == 2:
                raise
            time.sleep(0.2)
    choose_websquare_option(driver, "schEstblSmstrSctcd", semester, timeout)
    choose_websquare_option(driver, "schSbjetCd1", "대학", timeout)
    choose_websquare_option(driver, "schSbjetCd2", "IT대학", timeout)


def search_department(
    driver: webdriver.Chrome, department: str, timeout: int
) -> list[dict[str, str]]:
    """학과 하나를 조회해 과목 목록을 읽는다.

    Args:
        driver: 드라이버.
        department: 학과 이름.
        timeout: 최대 대기 시간(초).

    Returns:
        과목 행 목록. 각 행에 ``_department_filter``를 붙인다.
    """
    choose_websquare_option(driver, "schSbjetCd3", department, timeout)
    click_search(driver, timeout)
    rows = collect_all_rows(driver, timeout)
    for row in rows:
        row["_department_filter"] = department
    return rows


def click_search(driver: webdriver.Chrome, timeout: int) -> None:
    """조회 버튼을 누르고 목록이 바뀔 때까지 기다린다.

    Args:
        driver: 드라이버.
        timeout: 최대 대기 시간(초).
    """
    previous_codes = tuple(row["course_code"] for row in read_rendered_rows(driver))
    wait_for_id(driver, "btnSearch", timeout)
    driver.execute_script(
        "const button = document.getElementById('btnSearch'); if (!button) throw new Error('조회 버튼을 찾지 못했습니다'); button.click();"
    )
    if previous_codes:
        WebDriverWait(driver, timeout).until(
            lambda current: (
                tuple(row["course_code"] for row in read_rendered_rows(current)) != previous_codes
            )
        )
    else:
        WebDriverWait(driver, timeout).until(
            lambda current: current.find_elements(
                By.CSS_SELECTOR, f"[id^='{GRID_ID}_cell_'][id$='_6']"
            )
        )


def read_rendered_rows(driver: webdriver.Chrome) -> list[dict[str, str]]:
    """그리드에 지금 그려진 행만 읽는다(가상 스크롤이라 일부만 그려진다).

    Args:
        driver: 드라이버.

    Returns:
        과목 행 목록(그리드 행 번호 포함).
    """
    cells = driver.find_elements(By.CSS_SELECTOR, f"[id^='{GRID_ID}_cell_'][id$='_6']")
    indexes = set()
    for cell in cells:
        try:
            cell_id = cell.get_attribute("id") or ""
        except StaleElementReferenceException:
            continue
        match = re.match(rf"{GRID_ID}_cell_(\d+)_6$", cell_id)
        if match:
            indexes.add(int(match.group(1)))

    rows = []
    for index in sorted(indexes):
        row = {}
        for field, column in GRID_COLUMNS.items():
            try:
                element = driver.find_element(By.ID, f"{GRID_ID}_cell_{index}_{column}")
                row[field] = " ".join(element.text.split())
            except WebDriverException:
                row[field] = ""
        if row.get("course_code") and "컴퓨터학부" in row.get("department", ""):
            row["_grid_index"] = str(index)
            rows.append(row)
    return rows


def collect_all_rows(driver: webdriver.Chrome, timeout: int) -> list[dict[str, str]]:
    """그리드가 가상 렌더링을 사용해도 스크롤해 전체 강좌를 읽습니다."""
    rows_by_code: dict[str, dict[str, str]] = {}
    body = wait_for_id(driver, f"{GRID_ID}_body_tbody", timeout)
    container = driver.execute_script(
        """
        let node = arguments[0];
        while (node && node !== document.body) {
          if (node.scrollHeight > node.clientHeight + 5) return node;
          node = node.parentElement;
        }
        return arguments[0];
        """,
        body,
    )
    last_top = -1
    while True:
        for row in read_rendered_rows(driver):
            rows_by_code[row["course_code"]] = row
        top, height, view = driver.execute_script(
            "return [arguments[0].scrollTop, arguments[0].scrollHeight, arguments[0].clientHeight]",
            container,
        )
        if top + view >= height - 2 or top == last_top:
            break
        last_top = top
        driver.execute_script(
            "arguments[0].scrollTop = Math.min(arguments[0].scrollTop + arguments[0].clientHeight * 0.8, arguments[0].scrollHeight)",
            container,
        )
        time.sleep(0.2)
    driver.execute_script("arguments[0].scrollTop = 0", container)
    return list(rows_by_code.values())


def open_course_detail(driver: webdriver.Chrome, row: dict[str, str], timeout: int):
    """과목 행을 더블클릭해 강의계획서 새 창을 열고 그 창으로 옮긴다.

    Args:
        driver: 드라이버.
        row: 과목 행.
        timeout: 최대 대기 시간(초).

    Returns:
        (원래 창, 강의계획서 창) 핸들.
    """
    main_handle = driver.current_window_handle
    handles_before = set(driver.window_handles)
    cell = driver.find_element(By.ID, f"{GRID_ID}_cell_{row['_grid_index']}_0")
    ActionChains(driver).double_click(cell).perform()
    try:
        WebDriverWait(driver, timeout).until(
            lambda current: len(set(current.window_handles) - handles_before) > 0
        )
    except TimeoutException:
        return None
    detail_handle = (set(driver.window_handles) - handles_before).pop()
    driver.switch_to.window(detail_handle)
    wait_for_id(driver, "popupContent", timeout)
    return main_handle, detail_handle


def read_syllabus_tabs(driver: webdriver.Chrome, timeout: int) -> dict[str, str]:
    """강의계획서 팝업의 탭을 차례로 눌러 내용을 읽는다.

    Args:
        driver: 강의계획서 창으로 옮긴 드라이버.
        timeout: 최대 대기 시간(초).

    Returns:
        탭 이름 → 본문. 열리지 않은 탭은 빈 문자열.
    """
    details = {}
    for name, suffix in SYLLABUS_TABS.items():
        tab_id = f"popupContent_tabCon_tab_{suffix}_tabHTML"
        try:
            tab = WebDriverWait(driver, timeout).until(ec.element_to_be_clickable((By.ID, tab_id)))
            tab.click()
            time.sleep(0.15)
            details[name] = driver.find_element(By.ID, "popupContent").text.strip()
        except TimeoutException:
            details[name] = ""
    return details


def close_course_detail(driver: webdriver.Chrome, handles: tuple[str, str]) -> None:
    """강의계획서 창을 닫고 원래 창으로 돌아간다.

    Args:
        driver: 드라이버.
        handles: ``open_course_detail`` 결과.
    """
    main_handle, detail_handle = handles
    if detail_handle in driver.window_handles:
        driver.switch_to.window(detail_handle)
        driver.close()
    if main_handle in driver.window_handles:
        driver.switch_to.window(main_handle)


def save_item(output, row: dict[str, str], details: dict[str, str]) -> None:
    """과목 하나를 JSONL에 한 줄로 저장한다.

    Args:
        output: 열린 출력 파일.
        row: 과목 행.
        details: 탭 이름 → 본문.
    """
    content = "\n\n".join(f"[{name}]\n{text}" for name, text in details.items() if text)
    item = {field: row.get(field, "") for field in COURSE_FIELDS}
    item.update(
        {
            "department_filter": row.get("_department_filter", ""),
            "syllabus": {name: details.get(name, "") for name in SYLLABUS_TABS},
            "content": content,
            "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "url": START_URL,
        }
    )
    output.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    output.flush()


def course_metadata_from_syllabus(details: dict[str, str]) -> dict[str, str]:
    """강의계획서 개요 탭에서 강좌번호·과목명·학점 등 메타데이터를 읽는다.

    목록 행이 비어 있을 때(수동 모드) 강의계획서 본문으로 과목을 알아내는 데 쓴다.

    Args:
        details: 탭 이름 → 본문.

    Returns:
        과목 필드 dict. 찾지 못한 값은 빈 문자열.
    """
    text = " ".join(details.get("general", "").split())
    metadata = {field: "" for field in COURSE_FIELDS}

    identity_patterns = (
        r"\bCode\s+([A-Z0-9-]+)\s+Course\s+Title\s+(.+?)\s+Credits\b",
        r"(?:교과목\s*코드|강좌번호)\s+([A-Z0-9-]+)\s+교과목명\s+(.+?)\s+(?:학점|이수구분)",
    )
    for pattern in identity_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            metadata["course_code"] = match.group(1).strip()
            metadata["course_name"] = match.group(2).strip()
            break
    if not metadata["course_code"]:
        return metadata

    field_patterns = {
        "year": (r"\bYear\s+(\d{4})\b", r"개설연도\s+(\d{4})\b"),
        "semester": (
            r"\bTerm\s+(.+?)\s+Course\s+Code\b",
            r"개설학기\s+(.+?)\s+(?:강좌번호|교과목\s*코드)\b",
        ),
        "category": (
            r"Course Categories\s+(.+?)\s+Classroom\b",
            r"교과목구분\s+(.+?)\s+강의언어\b",
        ),
        "instructor": (
            r"\bInstructor\s+(.+?)\s+Class\s+Time\b",
            r"담당교수\s+(.+?)\s+강의시간\b",
        ),
        "class_time": (
            r"\bClass\s+Time\s+(.+?)\s+Classroom\b",
            r"강의시간\s+(.+?)\s+강의실\b",
        ),
        "classroom": (
            r"\bClass\s+Time\s+.+?\s+Classroom\s+(.+?)\s+Subtitle\s+Support\b",
            r"강의실\s+(.+?)\s+장애학생\b",
        ),
    }
    for field, patterns in field_patterns.items():
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                metadata[field] = match.group(1).strip()
                break

    if re.search(r"College of IT Engineering|개설대학\s+IT대학", text, re.IGNORECASE):
        metadata["college"] = "IT대학"
    if re.search(r"School of Computer Science and Engineering|컴퓨터학부", text, re.IGNORECASE):
        metadata["department"] = "컴퓨터학부"

    credits = re.search(
        r"(?:\bCredits\b|학점)\s+(\d+)\s*-\s*(\d+)\s*-\s*(\d+)", text, re.IGNORECASE
    )
    if credits:
        metadata["credits"], metadata["lecture_hours"], metadata["practice_hours"] = (
            credits.groups()
        )

    room = re.search(r"(?:^|\s)([A-Z]?\d{3}[A-Z]?)\s*$", metadata["classroom"])
    if room:
        metadata["room"] = room.group(1)
        metadata["classroom"] = metadata["classroom"][: room.start(1)].strip()
    return metadata


def course_identity_from_syllabus(details: dict[str, str]) -> dict[str, str]:
    """강의계획서에서 강좌번호와 과목명만 뽑는다.

    Args:
        details: 탭 이름 → 본문.

    Returns:
        찾은 값만 담은 dict.
    """
    metadata = course_metadata_from_syllabus(details)
    return {key: metadata[key] for key in ("course_code", "course_name") if metadata[key]}


def normalize_semester(value: str) -> str:
    """영문 학기 표기를 한국어로 바꾸고 공백·대소문자를 맞춘다."""
    normalized = " ".join((value or "").split()).lower()
    aliases = {
        "1st semester": "1학기",
        "first semester": "1학기",
        "2nd semester": "2학기",
        "second semester": "2학기",
    }
    return aliases.get(normalized, normalized)


def course_key(row: dict[str, str]) -> tuple[str, str, str] | None:
    """중복 판정용 강좌 키를 만든다.

    Args:
        row: 과목 행 또는 저장된 레코드.

    Returns:
        (연도, 학기, 강좌번호). 강좌번호가 없으면 None.
    """
    code = (row.get("course_code") or "").strip()
    if not code:
        return None
    return (
        (row.get("year") or "").strip(),
        normalize_semester(row.get("semester", "")),
        code,
    )


def load_existing_course_keys(path: Path) -> set[tuple[str, str, str]]:
    """이미 저장한 과목의 키를 읽는다. 이어서 수집할 때 건너뛰는 데 쓴다.

    Args:
        path: 출력 JSONL.

    Returns:
        강좌 키 집합. 파일이 없으면 빈 집합.
    """
    keys: set[tuple[str, str, str]] = set()
    if not path.exists():
        return keys
    with path.open(encoding="utf-8") as source:
        for line in source:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            metadata = course_metadata_from_syllabus(item.get("syllabus", {}))
            row = dict(metadata)
            row.update({key: value for key, value in item.items() if value})
            key = course_key(row)
            if key:
                keys.add(key)
    return keys


def listen_for_manual_commands(
    commands: queue.Queue[str], ready_for_command: threading.Event
) -> None:
    """수동 모드에서 터미널 입력(Enter=다음 학과, q=종료)을 받아 큐에 넣는다.

    별도 스레드에서 돈다.

    Args:
        commands: 명령을 넣을 큐.
        ready_for_command: 입력을 받을 차례가 되면 켜지는 이벤트.
    """
    while True:
        ready_for_command.wait()
        ready_for_command.clear()
        try:
            command = input("현재 학과 완료: Enter=다음 학과, q=종료: ").strip().lower()
        except EOFError:
            command = "q"
        commands.put(command)
        if command == "q":
            return


def collect_manual_details(
    driver: webdriver.Chrome,
    output,
    department: str,
    rows: list[dict[str, str]],
    timeout: int,
    max_courses: int,
    total_saved: int,
    commands: queue.Queue[str],
    ready_for_command: threading.Event,
    saved_course_keys: set[tuple[str, str, str]],
) -> tuple[int, bool]:
    """수동 모드: 사람이 브라우저에서 연 강의계획서 창을 감지해 저장한다.

    Args:
        driver: 드라이버.
        output: 열린 출력 파일.
        department: 지금 학과.
        rows: 학과 과목 목록.
        timeout: 최대 대기 시간(초).
        max_courses: 최대 저장 과목 수(0이면 제한 없음).
        total_saved: 지금까지 저장한 수.
        commands: 터미널 명령 큐.
        ready_for_command: 입력 차례 이벤트.
        saved_course_keys: 이미 저장한 강좌 키.

    Returns:
        (저장한 총수, 전체 종료 여부).
    """
    main_handle = driver.current_window_handle
    rows_by_code = {row.get("course_code"): row for row in rows}
    processed_handles: set[str] = set()
    print(
        f"{department}: 브라우저에서 강의를 더블클릭하면 자동 저장 후 상세 창을 닫습니다.",
        flush=True,
    )
    ready_for_command.set()

    while max_courses <= 0 or total_saved < max_courses:
        try:
            open_handles = set(driver.window_handles)
        except WebDriverException:
            return total_saved, True
        for detail_handle in open_handles - {main_handle} - processed_handles:
            processed_handles.add(detail_handle)
            try:
                if detail_handle not in driver.window_handles:
                    continue
                driver.switch_to.window(detail_handle)
                wait_for_id(driver, "popupContent", timeout)
                details = read_syllabus_tabs(driver, timeout)
                driver.switch_to.window(main_handle)
                metadata = course_metadata_from_syllabus(details)
                row = {key: value for key, value in metadata.items() if value}
                catalog_row = rows_by_code.get(metadata.get("course_code"), {})
                row.update({key: value for key, value in catalog_row.items() if value})
                row.update(
                    {
                        key: metadata[key]
                        for key in ("course_code", "course_name")
                        if metadata.get(key)
                    }
                )
                row["_department_filter"] = department
                key = course_key(row)
                if key is None:
                    print("  [건너뜀: 강좌 코드를 읽지 못함]", flush=True)
                    continue
                if key in saved_course_keys:
                    print(f"  [중복 건너뜀] {row['course_code']}", flush=True)
                    continue
                save_item(output, row, details)
                saved_course_keys.add(key)
                total_saved += 1
                print(
                    f"  [자동 저장 후 창 닫음] {row.get('course_code', '과목 정보')} "
                    f"({total_saved}개 저장)",
                    flush=True,
                )
            except (TimeoutException, WebDriverException) as exc:
                if "no such window" not in str(exc).lower():
                    print(
                        f"  [상세 읽기 실패] {exc.msg if isinstance(exc, WebDriverException) else exc}",
                        flush=True,
                    )
            finally:
                try:
                    current_handles = set(driver.window_handles)
                    if detail_handle in current_handles:
                        driver.switch_to.window(detail_handle)
                        driver.close()
                    if main_handle in set(driver.window_handles):
                        driver.switch_to.window(main_handle)
                except WebDriverException:
                    pass

        if max_courses > 0 and total_saved >= max_courses:
            return total_saved, False
        try:
            command = commands.get(timeout=0.25)
        except queue.Empty:
            continue
        if command == "q":
            return total_saved, True
        if command in ("", "next", "n"):
            return total_saved, False
        print("Enter는 다음 학과, q는 종료입니다.", flush=True)
        ready_for_command.set()

    return total_saved, False


def default_crawl_file(output: Path) -> Path:
    """출력 옆에 겹치지 않는 임시 수집 파일 경로를 만든다."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = output.with_name(f"{output.stem}.crawl-{stamp}.jsonl")
    number = 2
    while candidate.exists():
        candidate = output.with_name(f"{output.stem}.crawl-{stamp}-{number}.jsonl")
        number += 1
    return candidate


def merge_into_output(
    output: Path, crawl_file: Path, expected_sha256: str | None
) -> raw_store.MergeStats:
    """임시 수집 파일을 기존 원본에 누적 병합한다.

    Args:
        output: 기존 원본(없으면 새로 만든다).
        crawl_file: 이번 수집 결과.
        expected_sha256: 수집 시작 때 원본의 해시. 그 사이 원본이 바뀌었으면 병합하지 않는다.

    Returns:
        병합 건수.

    Raises:
        raw_store.RawDataError: 원본이 손상·변경됐거나 유효한 수집 결과가 없을 때.
    """
    if output.exists():
        if expected_sha256 is None or raw_store.file_sha256(output) != expected_sha256:
            raise raw_store.RawDataError(
                f"수집하는 동안 원본이 바뀌었습니다: {output}. 다시 실행하세요"
            )
        existing = raw_store.read_jsonl(output)
    elif expected_sha256 is not None:
        raise raw_store.RawDataError(f"수집하는 동안 원본이 사라졌습니다: {output}")
    else:
        existing = []
    crawled = raw_store.read_jsonl(crawl_file)
    merged, stats = raw_store.merge_syllabi(existing, crawled)
    if crawled and stats.invalid == len(crawled):
        raise raw_store.RawDataError("유효한 수집 결과가 없어 원본에 병합하지 않았습니다")
    backup = raw_store.backup_file(output)
    raw_store.write_jsonl_atomic(output, merged)
    if backup:
        print(f"[백업] {backup}")
    return stats


def main(argv: list[str] | None = None) -> int:
    """강의계획서를 임시 파일에 수집한 뒤 기존 원본에 누적 병합한다.

    Returns:
        종료 코드. 0 정상, 1 실패, 3 불완전, 130 중단.
    """
    args = parse_args(argv)
    output = args.output.resolve()
    auto_crawl_file = args.crawl_file is None
    crawl_file = default_crawl_file(output) if auto_crawl_file else args.crawl_file.resolve()
    status_info = {
        "year": args.year,
        "semester": args.semester,
        "output": str(output),
        "crawl_file": str(crawl_file),
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }

    def finish(status: str, reason: str = "", **fields) -> int:
        raw_store.write_status(args.status_file, status, reason=reason, **status_info, **fields)
        if reason:
            print(f"[{status}] {reason}", file=sys.stderr if status != "ok" else sys.stdout)
        return raw_store.STATUS_EXIT_CODES[status]

    raw_store.write_status(args.status_file, raw_store.STATUS_RUNNING, **status_info)
    if crawl_file.exists():
        return finish(raw_store.STATUS_FAILED, f"임시 수집 파일이 이미 있습니다: {crawl_file}")

    # 브라우저를 열기 전에 기존 원본이 읽히는지 확인한다. 손상됐으면 수집하지 않는다.
    existing_sha256 = None
    if output.exists():
        try:
            existing_count = len(raw_store.read_jsonl(output))
        except (OSError, raw_store.RawDataError) as exc:
            return finish(raw_store.STATUS_FAILED, f"기존 원본을 읽지 못했습니다: {exc}")
        existing_sha256 = raw_store.file_sha256(output)
        print(f"기존 원본: {output} ({existing_count}줄)", flush=True)
    else:
        status_info["existing_missing"] = True
        print(f"[경고] 기존 원본이 없습니다. 수집 결과로 새로 만듭니다: {output}", flush=True)

    crawl_file.parent.mkdir(parents=True, exist_ok=True)
    counts = {"rows_found": 0, "attempted": 0, "saved": 0, "failed": 0, "unavailable": 0}
    driver = make_driver(args.headless and not args.manual_details)
    stage = "페이지 열기"
    try:
        driver.set_page_load_timeout(args.timeout)
        driver.get(START_URL)
        stage = "연도·학기·대학 선택"
        set_search_filters(driver, args.year, args.semester, args.timeout)
        departments = args.department or list(IT_COLLEGE_DEPARTMENTS)
        total_saved = 0
        total_attempted = 0
        seen_course_codes: set[str] = set()
        saved_course_keys = load_existing_course_keys(output)
        commands: queue.Queue[str] = queue.Queue()
        ready_for_command = threading.Event()
        if args.manual_details:
            threading.Thread(
                target=listen_for_manual_commands,
                args=(commands, ready_for_command),
                daemon=True,
            ).start()

        # "x": 이미 있는 파일은 절대 덮어쓰지 않는다.
        with crawl_file.open("x", encoding="utf-8", newline="\n") as output_file:
            for department in departments:
                stage = f"{department} 선택 및 조회"
                rows = search_department(driver, department, args.timeout)
                counts["rows_found"] += len(rows)
                print(
                    f"검색 완료: {args.year} {args.semester}, {department} {len(rows)}개 강좌",
                    flush=True,
                )
                if args.manual_details:
                    total_saved, should_stop = collect_manual_details(
                        driver,
                        output_file,
                        department,
                        rows,
                        args.timeout,
                        args.max_courses,
                        total_saved,
                        commands,
                        ready_for_command,
                        saved_course_keys,
                    )
                    if should_stop or (args.max_courses > 0 and total_saved >= args.max_courses):
                        break
                    continue

                for row in rows:
                    if row["course_code"] in seen_course_codes:
                        continue
                    if args.max_courses > 0 and total_attempted >= args.max_courses:
                        break
                    seen_course_codes.add(row["course_code"])
                    total_attempted += 1
                    number = total_attempted
                    print(
                        f"[{number}] {row['course_code']} {row['course_name']} ({department})",
                        flush=True,
                    )
                    handles = open_course_detail(driver, row, args.timeout)
                    if handles is None:
                        # 강의계획서를 등록하지 않은 강좌도 여기로 온다. 실패로 세지 않는다.
                        counts["unavailable"] += 1
                        print("  [강의계획서 없음 또는 열기 실패]")
                        continue
                    try:
                        details = read_syllabus_tabs(driver, args.timeout)
                        if not any(text.strip() for text in details.values()):
                            counts["failed"] += 1
                            print("  [상세 내용 없음: 저장하지 않음]")
                        else:
                            save_item(output_file, row, details)
                            total_saved += 1
                            print(f"  [임시 저장] {crawl_file}")
                    except (TimeoutException, WebDriverException) as exc:
                        counts["failed"] += 1
                        print(f"  [상세 읽기 실패] {exc}")
                    finally:
                        close_course_detail(driver, handles)
                    time.sleep(max(args.delay, 0))
                if args.max_courses > 0 and total_attempted >= args.max_courses:
                    break
        counts["attempted"] = total_attempted
        counts["saved"] = total_saved
    except KeyboardInterrupt:
        return finish(
            raw_store.STATUS_INTERRUPTED,
            f"사용자가 중단했습니다. 기존 원본은 그대로이며 수집분은 {crawl_file}에 남아 있습니다",
            counts=counts,
        )
    except TimeoutException as exc:
        return finish(
            raw_store.STATUS_FAILED,
            f"[시간 초과: {stage}] {exc}. 기존 원본은 바꾸지 않았습니다",
            counts=counts,
        )
    except WebDriverException as exc:
        return finish(
            raw_store.STATUS_FAILED,
            f"[Selenium 오류: {stage}] {exc.msg}. 기존 원본은 바꾸지 않았습니다",
            counts=counts,
        )
    except Exception as exc:
        finish(
            raw_store.STATUS_FAILED,
            f"[예상하지 못한 오류: {stage}] {type(exc).__name__}: {exc}",
            counts=counts,
        )
        raise
    finally:
        driver.quit()

    if counts["rows_found"] == 0:
        return finish(
            raw_store.STATUS_EMPTY,
            f"{args.year} {args.semester} 조회 결과가 없습니다. 기존 원본은 바꾸지 않았습니다",
            counts=counts,
        )
    if counts["saved"] == 0:
        return finish(
            raw_store.STATUS_EMPTY,
            "저장한 강의계획서가 없습니다. 기존 원본은 바꾸지 않았습니다",
            counts=counts,
        )

    try:
        merge_stats = merge_into_output(output, crawl_file, existing_sha256)
    except (OSError, raw_store.RawDataError) as exc:
        return finish(
            raw_store.STATUS_FAILED,
            f"병합 실패: {exc}. 기존 원본은 바꾸지 않았고 수집분은 {crawl_file}에 남아 있습니다",
            counts=counts,
        )
    print(f"[병합] {merge_stats.summary()}")
    for issue in merge_stats.issues:
        print(f"  [병합 제외] {issue}")

    status = raw_store.STATUS_OK
    reason = ""
    if counts["failed"] or merge_stats.invalid:
        status = raw_store.STATUS_INCOMPLETE
        reason = (
            f"상세 수집 실패 {counts['failed']}개, 병합 제외 {merge_stats.invalid}개. "
            "성공한 강좌만 병합했습니다"
        )
    elif auto_crawl_file:
        crawl_file.unlink()
    print(f"완료: {counts['saved']}개 강좌 수집, 저장 위치: {output}")
    return finish(status, reason, counts=counts, merge=merge_stats.to_dict())


if __name__ == "__main__":
    raise SystemExit(main())
