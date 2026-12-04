# 평가 파이프라인

같은 60문항(`student_eval_dataset.json`)에 대해 조건별 답변을 만들고, Claude 채점·ROUGE-L·RAGAS·사람 평가로 비교합니다. 같은 질문 ID를 조건 간 대응시켜 paired 검정을 합니다.

## 비교 조건 (학생용)

`--mode all`은 아래 4조건을 생성합니다.

| 조건 | 내용 |
| --- | --- |
| Base Model | Llama 3.1 8B Instruct만 |
| Base Model + RAG | 서비스와 같은 검색(벡터+BM25, 학기 필터) 결과를 넣음 |
| Base Model + Student LoRA | RAFT로 학습한 LoRA만 |
| Base Model + Student LoRA + RAG | 실제 서비스 구성 |

Professor LoRA 조건(`--mode professor_lora`)과 교수자용 데이터셋은 초기 실험 기록으로 남아 있습니다. 현재 교수자 기능은 LoRA 대신 Claude 어드바이저를 씁니다.

## 답변 생성

`generate_answers.py`는 데이터셋 JSON의 각 문항 `models` 필드에 조건별 답변을 채워 그 파일에 다시 저장합니다. 결과를 남겨 두려면 데이터셋을 복사해서 그 파일을 지정하세요(예: `raft10.json`, `raft20.json`은 RAFT 학습 설정별 결과).

| `--backend` | 쓰는 곳 |
| --- | --- |
| `transformers-rag` | GPU 서버에서 Transformers + PEFT로 생성하고, 검색은 `app/chains/rag_chain.py`를 그대로 사용 (주로 사용) |
| `vllm` (기본) | 실행 중인 vLLM(`VLLM_CHAT_COMPLETIONS_URL`)과 AI 서버(`RAG_API_URL`)로 생성 |
| `transformers`, `rag-local` | RAG 없는 조건만, 또는 로컬 검색 + vLLM |

```bash
cp eval/student_eval_dataset.json eval/my_run.json
STUDENT_LORA_PATH=./adapter_student_llama \
python eval/generate_answers.py --backend transformers-rag --dataset eval/my_run.json --mode all
```

- `--mode student_lora_rag`처럼 한 조건만 다시 만들 수 있고, `--start-from N`으로 중단한 곳부터 이어 갑니다.
- 서비스와 같게 greedy 디코딩과 `VLLM_FREQUENCY_PENALTY`(기본 0.3)를 씁니다.
- GPU 서버(SLURM)에서 벡터DB·임베딩 캐시를 옮기는 절차는 [A6000_RAG_SETUP.md](A6000_RAG_SETUP.md)를 보세요.

## 자동 채점

```bash
EVAL_DATASET_PATH=eval/my_run.json python eval/evaluate.py
```

Claude(`ANTHROPIC_API_KEY`, 모델은 `ANTHROPIC_MODEL`)가 항목별로 채점하고, RAGAS는 검색 문맥이 저장된 RAG 조건에만 계산합니다. 응답이 비어 있거나 `[ERROR]`로 시작하면 제외합니다.

## 실험 기록과 결과 페이지

`evaluate.py`는 CSV를 매번 덮어쓰지만, 학생용 평가가 끝나면 조건별 핵심 지표(종합·정확성·근거성·환각률·ROUGE-L 등)를 `eval/runs/<날짜>_<이름>.json`에 한 건씩 따로 남깁니다. 실행 이름은 `EVAL_RUN_NAME`, 메모는 `EVAL_RUN_NOTE`로 정합니다.

```bash
EVAL_RUN_NAME="RAFT 10% e3" EVAL_DATASET_PATH=eval/my_run.json python eval/evaluate.py
# 지난 결과를 기록으로 남길 때
python eval/tracking.py record --summary eval/student_condition_summary.csv --name "v3 60문항" --date 2026-11-07
# 프런트엔드 /results 페이지 데이터 갱신 (사람 평가·가설 검정·실행 기록을 JSON 하나로)
python eval/tracking.py export --out ../four-leaf-frontend/src/data/results.json
```

## 자동 생성되는 CSV

| 파일 | 내용 |
|---|---|
| `student_eval_results.csv` / `professor_eval_results.csv` | 문항별 모델 응답, Claude 평가 항목별 점수, ROUGE-L, RAGAS, 환각 여부, 생성 latency |
| `student_condition_summary.csv` / `professor_condition_summary.csv` | 조건별(학생은 주제별 포함) 평균·표준편차·중앙값·사분위수·95% 신뢰구간 |
| `student_hypothesis_tests.csv` / `professor_hypothesis_tests.csv` | 사전 지정 대비의 paired t-test, Wilcoxon, Holm 보정 p값, 평균차, Cohen's dz, 신뢰구간. human 점수가 있으면 사람 평가 결과도 포함 |
| `student_human_scores_by_item.csv` / `professor_human_scores_by_item.csv` | 문항·모델·평가 차원별 평가자 평균 |
| `student_human_rater_agreement.csv` / `professor_human_rater_agreement.csv` | 평가자 점수가 충분히 입력된 경우 Fleiss’ kappa |
| `student_human_judge_correlation.csv` / `professor_human_judge_correlation.csv` | 사람 점수와 Claude 점수의 Pearson·Spearman 상관, p값 및 문항 단위 bootstrap 신뢰구간 |

학생용 가설 검정은 Base 대비 RAG 효과, RAG 없는 Student LoRA 효과, 결합 조건 대 Base, RAG×Student LoRA 상호작용을 계산합니다. 출력되는 모든 쌍별 통계가 연구 가설은 아니므로, 보고서에는 사전에 정한 주요 대비를 중심으로 적습니다.

## 사람 평가 (학생용)

학생용 인간평가는 **정확성(1~5)과 응답 유형(1 정답·부분정답 / 2 답변 유보 / 3 다른 학기 정보 사용 / 4 근거 없는 사실 날조)** 두 가지만 기록합니다. 기준과 절차는 [HUMAN_EVAL_GUIDE.md](HUMAN_EVAL_GUIDE.md)를 따릅니다.

```bash
python eval/human_eval.py sheet     # 맹검 시트·템플릿·키 생성 (응답 생성 완료 후)
python eval/human_eval.py analyze   # eval/human_eval/ratings/*.csv 분석
```

분석 결과(`student_human_by_item.csv`, `student_human_summary.csv`, `student_human_tests.csv`, `student_human_agreement.csv`)는 `eval/human_eval/`에 저장됩니다. 이전 형식의 `student_human_evaluation.csv`(정확성·유용성·간결성·유창성)는 v2 30문항 평가 기록으로 남겨 둡니다.

## 해석 범위

Claude 채점은 자동 보조 평가이며 논문 주장의 유일한 근거로 사용하지 않습니다. 사람 평가를 주요 결과로 보고, 평가자 간 일치도와 사전 지정 통계 대비를 함께 확인하세요. latency는 생성 API 왕복시간을 저장하며 평가자 호출 시간과 구분합니다. 생성 latency가 없는 기존 응답은 요약에서 제외됩니다.
