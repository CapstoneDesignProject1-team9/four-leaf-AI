"""질문·공지 제목에서 학기를 읽는다. 공지 메타데이터에 게시일이 없어 제목이 유일한 단서다."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

SEASON_NAMES = {"1": "1학기", "여름": "여름계절학기", "2": "2학기", "겨울": "겨울계절학기"}

_YEAR = r"(?<!\d)(20\d{2})(?!\d)"
_SEP = r"\s*(?:학년도|년도|학년|년)?\s*[-.]?\s*(?:제\s*)?"
_FULL = re.compile(_YEAR + _SEP + r"([12])\s*학기")
_FULL_SEASONAL = re.compile(_YEAR + _SEP + r"(여름|하계|겨울|동계)\s*(?:계절|학기)")
_SEASON_ONLY = re.compile(r"(?<!\d)([12])\s*학기")
_SEASONAL_ONLY = re.compile(r"(여름|하계|겨울|동계)\s*(?:계절|학기)")
_SEASON_ORDER = ("1", "여름", "2", "겨울")  # 한 학년도 안의 순서
_ALIASES = {"하계": "여름", "동계": "겨울"}
_YEAR_ONLY = re.compile(_YEAR)
# 학번은 시기가 아니라 입학 기수다("2023학번 이상 필독"). 학기를 읽기 전에 지운다.
_COHORT = re.compile(r"(?<!\d)20\d{2}\s*(?:~\s*20\d{2}\s*)?학번")
# 입학년도별 교육과정·졸업요건("◆2023학년도 기준◆")은 그 학번에 계속 적용되므로 시기 무관으로 본다.
_STANDARD = re.compile(r"(?=.*(?:교육과정|졸업요건|졸업기준))(?=.*(?:기준|적용))")
# 졸업 기수("26년 2월 예정자"): 2월 졸업은 전년도 2학기, 8월 졸업은 그해 1학기.
_GRADUATION = re.compile(r"(?<!\d)(?:20)?(\d{2})\s*[년.]\s*([28])\s*월\s*(?:졸업\s*)?예정자")
_RELATIVE = {
    0: re.compile(r"이번\s*학기|금\s*학기|현재\s*학기"),
    1: re.compile(r"다음\s*학기"),
    -1: re.compile(r"(?:지난|저번)\s*학기"),
}


@dataclass(frozen=True)
class Term:
    """학년도와 학기.

    Attributes:
        year: 학년도.
        season: ``"1"``, ``"2"``, ``"여름"``, ``"겨울"`` 중 하나. ``None``이면 연도만 안다.
    """

    year: int
    season: str | None = None

    def label(self) -> str:
        """사람이 읽는 이름을 만든다.

        Returns:
            예: ``"2026학년도 2학기"``, 연도만 있으면 ``"2026학년도"``.
        """
        if self.season is None:
            return f"{self.year}학년도"
        return f"{self.year}학년도 {SEASON_NAMES[self.season]}"

    def shift(self, n: int) -> Term:
        """정규 학기(1·2학기) 기준으로 n학기 앞뒤의 학기를 구한다.

        Args:
            n: 옮길 학기 수. 음수면 과거.

        Returns:
            옮긴 학기. 계절학기에서 시작하면 바로 앞 정규 학기를 기준으로 센다.
        """
        index = self.year * 2 + (0 if self.season in ("1", "여름") else 1) + n
        return Term(index // 2, "1" if index % 2 == 0 else "2")

    def order(self) -> tuple[int, int]:
        """최신순 정렬 키를 만든다.

        Returns:
            (연도, 학기 순서). 연도만 있으면 그해의 맨 앞으로 본다.
        """
        return self.year, -1 if self.season is None else _SEASON_ORDER.index(self.season)

    def matches(self, other: Term) -> bool:
        """두 학기가 같은 시기를 가리키는지 확인한다.

        Args:
            other: 비교할 학기.

        Returns:
            연도가 같고, 학기가 같거나 어느 한쪽이 연도만 있으면 True.
        """
        if self.year != other.year:
            return False
        return self.season is None or other.season is None or self.season == other.season


def current_term(today: date | None = None) -> Term:
    """오늘 기준 학기를 정한다.

    방학 중에는 다가오는 학기 공지(수강신청 등)를 찾으므로 1~6월은 1학기, 7~12월은 2학기로 본다.

    Args:
        today: 기준 날짜. 없으면 오늘.

    Returns:
        기준 학기.
    """
    today = today or date.today()
    return Term(today.year, "1" if today.month <= 6 else "2")


def _explicit(text: str) -> Term | None:
    """'2026학년도 2학기', '2025 겨울계절' 처럼 연도와 학기가 함께 적힌 학기."""
    if m := _FULL.search(text) or _FULL_SEASONAL.search(text):
        return Term(int(m.group(1)), _ALIASES.get(m.group(2), m.group(2)))
    return None


def _graduation(text: str) -> Term | None:
    """졸업 기수 표현이 가리키는 마지막 학기."""
    if m := _GRADUATION.search(text):
        year = 2000 + int(m.group(1))
        return Term(year - 1, "2") if m.group(2) == "2" else Term(year, "1")
    return None


def _year_only(text: str) -> Term | None:
    """학기 없이 연도만 있는 시기."""
    if m := _YEAR_ONLY.search(text):
        return Term(int(m.group(1)))
    return None


def parse_title(text: str) -> Term | None:
    """공지 제목이나 강의계획서 개설 학기에서 학기를 읽는다.

    Args:
        text: 공지 제목, 또는 강의계획서의 ``"{연도} {학기}"``.

    Returns:
        읽은 학기. 연도가 없거나 입학년도별 기준표처럼 시기와 무관하면 None.
    """
    text = _COHORT.sub("", text)
    if term := _explicit(text):
        return term
    if _STANDARD.match(text):
        return None
    return _graduation(text) or _year_only(text)


def parse_question(text: str, today: date | None = None) -> Term | None:
    """학생 질문이 가리키는 학기를 읽는다.

    '다음 학기'처럼 상대적인 표현과 연도 없는 '2학기'는 오늘 기준 학기에서 계산한다.

    Args:
        text: 학생 질문.
        today: 기준 날짜. 없으면 오늘.

    Returns:
        질문이 가리키는 학기. 학기를 말하지 않았으면 None.
    """
    now = current_term(today)
    text = _COHORT.sub("", text)
    if term := _explicit(text):
        return term
    for offset, pattern in _RELATIVE.items():
        if pattern.search(text):
            return now.shift(offset)
    if m := _SEASON_ONLY.search(text) or _SEASONAL_ONLY.search(text):
        return Term(now.year, _ALIASES.get(m.group(1), m.group(1)))
    return _graduation(text) or _year_only(text)
