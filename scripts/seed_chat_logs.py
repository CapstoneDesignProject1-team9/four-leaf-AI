"""교수자 대시보드 시연용 학생 질문을 chat_logs에 넣거나 지운다.

시드 행은 model_name='seed'로 표시되어 실제 기록과 구분된다. 생성 시각은 최근 30일에 고르게 흩어 둔다.

사용법 (four-leaf-AI/에서, DB_* 환경 변수 또는 .env 설정 필요):
    python scripts/seed_chat_logs.py          # 시드 질문 추가(기존 시드는 지우고 다시 넣음)
    python scripts/seed_chat_logs.py --clear  # 시드 질문만 삭제
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.storage.chat_logs import _connect, initialize_chat_log_store  # noqa: E402

# 같은 개념을 여러 학생이 조금씩 다르게 묻도록 넣어 두어, 어드바이저의 묶음별 건수가 의미 있게 나오게 한다.
SEED_QUESTIONS = {
    "컴퓨터구조": [
        "캐시 직접 매핑이랑 세트 연관 매핑 차이가 뭐야?",
        "직접 매핑 캐시랑 완전 연관 캐시는 뭐가 달라요?",
        "세트 연관 캐시에서 way가 정확히 뭔지 모르겠어요",
        "2-way 세트 연관 캐시에서 주소를 태그, 인덱스, 오프셋으로 나누는 법 알려줘",
        "캐시 주소 분할할 때 인덱스 비트 수는 어떻게 구해?",
        "블록 크기가 16바이트면 오프셋은 몇 비트야?",
        "캐시 히트율 계산하는 방법 알려줘",
        "평균 메모리 접근 시간(AMAT) 계산 공식 알려줘",
        "캐시 미스 종류(compulsory, conflict, capacity) 설명해줘",
        "conflict miss랑 capacity miss 구분이 헷갈려요",
        "write-back이랑 write-through 캐시 차이점이 뭐예요?",
        "write-back에서 dirty bit는 왜 필요해?",
        "파이프라인 데이터 해저드는 포워딩으로 어떻게 해결해?",
        "포워딩 경로가 EX/MEM에서 오는 경우랑 MEM/WB에서 오는 경우 차이 알려줘",
        "파이프라인에서 stall이 언제 생기는지 모르겠어",
        "load-use 해저드는 포워딩으로도 왜 해결이 안 돼?",
        "load 다음에 바로 그 레지스터 쓰면 몇 사이클 멈춰요?",
        "구조적 해저드랑 제어 해저드 차이 알려줘",
        "분기 예측이 왜 필요한지 설명해줘",
        "2비트 분기 예측기가 1비트보다 나은 이유가 뭐야?",
        "MIPS 명령어 lw sw 형식이 헷갈려요",
        "MIPS R형 I형 J형 명령어 구분하는 법 알려줘",
        "MIPS 단일 사이클 데이터패스에서 제어 신호가 어떻게 정해져?",
        "RegDst, ALUSrc, MemtoReg 신호가 각각 뭘 하는 거야?",
        "TLB가 가상주소를 물리주소로 바꾸는 과정 알려줘",
        "CPI랑 클럭 속도로 성능 계산하는 문제 어떻게 풀어?",
        "암달의 법칙으로 성능 향상 계산하는 법 알려줘",
        "컴퓨터구조 중간고사 범위가 어디까지야?",
        "컴퓨터구조 과제 3번 제출 기한 언제예요?",
    ],
    "운영체제": [
        "데드락 발생 4가지 조건이 뭐야?",
        "데드락 예방이랑 회피 차이가 뭐예요?",
        "은행원 알고리즘에서 안전 상태 판단하는 법 모르겠어",
        "세마포어랑 뮤텍스 차이점 알려줘",
        "이진 세마포어랑 뮤텍스는 같은 거야?",
        "생산자-소비자 문제를 세마포어로 푸는 코드 설명해줘",
        "LRU 페이지 교체 알고리즘 구현 방법이 궁금해요",
        "FIFO 페이지 교체에서 벨레이디의 모순이 뭐야?",
        "페이지 폴트 횟수 세는 문제 푸는 법 알려줘",
        "프로세스랑 스레드 차이가 뭐야?",
        "컨텍스트 스위칭 때 정확히 뭐가 저장돼?",
        "라운드 로빈 스케줄링에서 타임 퀀텀은 어떻게 정해?",
        "SJF랑 SRTF 차이가 헷갈려요",
        "평균 대기 시간 계산하는 간트 차트 문제 어떻게 풀어?",
        "운영체제 과제에서 fork 결과가 왜 두 번 출력돼?",
        "운영체제 기말고사 범위 알려줘",
    ],
    "자료구조": [
        "AVL 트리 회전 LL LR 차이 설명해줘",
        "AVL 트리에서 RL 회전은 언제 해?",
        "AVL 트리 균형 인수 계산이 헷갈려요",
        "해시 충돌 해결 방법에는 뭐가 있어?",
        "선형 조사법이랑 이차 조사법 차이 알려줘",
        "체이닝 방식 해시 테이블 구현 방법 궁금해요",
        "힙 정렬 시간복잡도가 왜 nlogn이야?",
        "최대 힙에서 삭제할 때 어떻게 재정렬돼?",
        "이진 탐색 트리에서 자식이 둘인 노드 삭제하는 법 알려줘",
        "트리 순회 전위 중위 후위 순서가 헷갈려요",
        "중위 순회랑 후위 순회 결과로 트리 복원하는 법 알려줘",
        "연결 리스트로 스택 구현하는 법 알려줘",
        "원형 큐에서 가득 찬 상태는 어떻게 판단해?",
        "자료구조 실습 과제 제출 형식이 어떻게 돼?",
        "자료구조 중간고사 범위가 어디까지예요?",
    ],
    "알고리즘": [
        "다익스트라 알고리즘이 음수 간선에서 안 되는 이유가 뭐야?",
        "벨만-포드랑 다익스트라 차이 알려줘",
        "동적 계획법이랑 분할 정복 차이가 헷갈려요",
        "배낭 문제 DP 테이블 채우는 법 모르겠어",
        "LCS 점화식 설명해줘",
        "퀵 정렬 최악의 경우가 언제 생겨?",
        "마스터 정리로 시간복잡도 구하는 법 알려줘",
        "크루스칼이랑 프림 알고리즘 차이가 뭐야?",
        "위상 정렬은 언제 쓰는 거야?",
        "그리디 알고리즘이 최적해를 보장하는 조건이 뭐야?",
    ],
    "학사": [
        "2026학년도 2학기 휴학 신청 기간 알려줘",
        "수강정정 기간에는 뭘 할 수 있어?",
        "수강정정 기간 언제야?",
        "국가장학금 2차 신청은 언제야?",
        "졸업요건 확인서는 언제까지 제출해야 해?",
        "2023학번 심컴 졸업학점 몇 학점이야?",
        "글솝 졸업요건 알려줘",
        "복수전공 신청 자격이 어떻게 돼?",
        "지도교수 변경하려면 어떻게 해?",
        "종합설계프로젝트 팀 구성은 어떻게 해?",
        "현장실습 학점 인정 기준이 뭐야?",
        "TOPCIT 성적표 제출은 필수야?",
    ],
}


def clear_seed() -> int:
    """시드로 넣은 질문(model_name='seed')만 지운다.

    Returns:
        지운 행 수.
    """
    with _connect() as connection:
        return connection.execute("DELETE FROM chat_logs WHERE model_name = 'seed'").rowcount


def insert_seed() -> int:
    """시연용 학생 질문을 최근 30일에 고르게 나눠 넣는다.

    Returns:
        넣은 질문 수.
    """
    questions = [q for qs in SEED_QUESTIONS.values() for q in qs]
    with _connect() as connection:
        for i, question in enumerate(questions):
            hours_ago = (i * 30 * 24) // len(questions)
            connection.execute(
                """
                INSERT INTO chat_logs(session_id, question, answer, model_name, status,
                                      created_at, answered_at)
                VALUES (%s, %s, '(시연용 예시 데이터)', 'seed', 'answered',
                        now() - make_interval(hours => %s), now() - make_interval(hours => %s))
                """,
                (f"seed_{i % 7}", question, hours_ago, hours_ago),
            )
    return len(questions)


def main() -> None:
    """기존 시드를 지우고 다시 넣는다. ``--clear``면 지우기만 한다."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--clear", action="store_true", help="시드 질문만 삭제")
    args = parser.parse_args()
    initialize_chat_log_store()
    removed = clear_seed()
    if args.clear:
        print(f"시드 질문 {removed}건을 삭제했습니다.")
        return
    print(f"기존 시드 {removed}건을 지우고 {insert_seed()}건을 넣었습니다.")


if __name__ == "__main__":
    main()
