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
# 졸업 기수 공지("26년 2월 예정자", "2027.2월 졸업예정자"): 2월 졸업은 전년도 2학기, 8월 졸업은 그해 1학기.
# 입학년도별 교육과정·졸업요건("◆2023학년도 기준◆")은 그 학번에 계속 적용되므로 시기 무관으로 본다.
_STANDARD = re.compile(r"(?=.*(?:교육과정|졸업요건|졸업기준))(?=.*(?:기준|적용))")
_GRADUATION = re.compile(r"(?<!\d)(?:20)?(\d{2})\s*[년.]\s*([28])\s*월\s*(?:졸업\s*)?예정자")
_RELATIVE = {
    0: re.compile(r"이번\s*학기|금\s*학기|현재\s*학기"),
    1: re.compile(r"다음\s*학기"),
    -1: re.compile(r"(?:지난|저번)\s*학기"),
}


@dataclass(frozen=True)
class Term:
    year: int
    season: str | None = None  # None이면 연도만 안다.

    def label(self) -> str:
        if self.season is None:
            return f"{self.year}학년도"
        return f"{self.year}학년도 {SEASON_NAMES[self.season]}"

    def shift(self, n: int) -> Term:
        """정규 학기(1·2) 기준으로 n학기 앞뒤."""
        index = self.year * 2 + (0 if self.season in ("1", "여름") else 1) + n
        return Term(index // 2, "1" if index % 2 == 0 else "2")

    def order(self) -> tuple[int, int]:
        """최신순 정렬용. 연도만 있으면 그해의 맨 앞."""
        return self.year, -1 if self.season is None else _SEASON_ORDER.index(self.season)

    def matches(self, other: Term) -> bool:
        if self.year != other.year:
            return False
        return self.season is None or other.season is None or self.season == other.season


def _season(text: str) -> str:
    return _ALIASES.get(text, text)


def current_term(today: date | None = None) -> Term:
    """1~6월은 1학기, 7~12월은 2학기. 방학 중에는 다가오는 학기 공지(수강신청 등)를 찾기 때문."""
    today = today or date.today()
    return Term(today.year, "1" if today.month <= 6 else "2")


def parse_title(text: str) -> Term | None:
    """공지 제목·강의계획서 개설 학기에서 학기를 읽는다. 연도가 없으면 None(시기 무관)."""
    text = _COHORT.sub("", text)
    if m := _FULL.search(text) or _FULL_SEASONAL.search(text):
        return Term(int(m.group(1)), _season(m.group(2)))
    if _STANDARD.match(text):
        return None
    if term := _graduation(text):
        return term
    if m := _YEAR_ONLY.search(text):
        return Term(int(m.group(1)))
    return None


def _graduation(text: str) -> Term | None:
    if m := _GRADUATION.search(text):
        year = 2000 + int(m.group(1))
        return Term(year - 1, "2") if m.group(2) == "2" else Term(year, "1")
    return None


def parse_question(text: str, today: date | None = None) -> Term | None:
    """질문이 특정 학기를 가리키면 그 학기, 아니면 None."""
    now = current_term(today)
    text = _COHORT.sub("", text)
    if m := _FULL.search(text) or _FULL_SEASONAL.search(text):
        return Term(int(m.group(1)), _season(m.group(2)))
    for offset, pattern in _RELATIVE.items():
        if pattern.search(text):
            return now.shift(offset)
    if m := _SEASON_ONLY.search(text) or _SEASONAL_ONLY.search(text):
        return Term(now.year, _season(m.group(1)))
    if term := _graduation(text):
        return term
    if m := _YEAR_ONLY.search(text):
        return Term(int(m.group(1)))
    return None
