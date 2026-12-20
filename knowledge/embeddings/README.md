# 공지·강의계획서 임베딩 및 검색

공지·강의계획서 청크를 BGE-M3로 임베딩해 ChromaDB에 저장하고, 검색을 시험하는 도구입니다. 입력은 `knowledge/processed/notices/knu_notice_chunks.jsonl`, `knowledge/processed/syllabi/knu_syllabus_chunks.jsonl`입니다.

## 설치 및 실행

프로젝트 루트에서, 루트 README대로 설치한 가상환경으로 실행합니다(ChromaDB 1.0.20).

```bash
python knowledge/embeddings/embed_notices.py check
python knowledge/embeddings/embed_notices.py index
python knowledge/embeddings/embed_notices.py verify   # 색인 결과 검증(모델 불필요)
python knowledge/embeddings/embed_notices.py search "수강정정 신청 방법은?"
```

GPU 서버(SLURM)에서는 `sbatch run_embed.sh`로 실행할 수 있습니다.

처음에는 약 2.3GB의 모델 가중치와 관련 파일을 다운로드합니다. 다운로드 시간과 최초 로딩 시간은 검색 시간과 구분하세요.
DB는 `knowledge/vectorstores/knu_notice_bge_m3`, 모델 캐시는 `.cache/embedding_models`에 생성됩니다.
두 폴더는 Git에 올리지 않습니다.

## 강의계획서 색인

공지와 같은 BGE-M3 모델을 사용하되 입력 파일, ChromaDB 경로, 컬렉션은 별도로 유지합니다.
저장소 루트에서 전처리 → 기존 청커 → 임베딩 순서로 실행하세요.

```bash
python knowledge/preprocessing/preprocess_syllabi.py --overwrite
python knowledge/preprocessing/chunk_notices.py \
  --input knowledge/processed/syllabi/knu_syllabus_documents.jsonl \
  --output knowledge/processed/syllabi/knu_syllabus_chunks.jsonl
python knowledge/embeddings/embed_notices.py check --corpus syllabi
python knowledge/embeddings/embed_notices.py index --corpus syllabi
python knowledge/embeddings/embed_notices.py search "자연어처리개론 강의 내용" --corpus syllabi
```

강의계획서 DB는 `knowledge/vectorstores/knu_syllabi_bge_m3`, 컬렉션은
`knu_syllabi_bge_m3_v1`입니다. 공지 DB인 `knu_notice_bge_m3`와 분리되어 있습니다.

## 동작

- BGE-M3의 1024차원 dense 벡터, 정규화, cosine 거리를 사용합니다.
- CPU에서 기본 8개씩 처리합니다. `--batch-size 4` 등으로 메모리 사용을 조절할 수 있습니다.
- 동일 명령으로 재실행하면 저장된 청크는 재사용합니다. 바뀐 메타데이터만 갱신할 때도 재임베딩하지 않습니다.
- 모델 revision을 첫 실행에서 기록하며, 이후 저장·검색은 동일 revision을 사용합니다.
- 파일은 전체 스냅샷으로 취급합니다. 성공 후 입력에 없는 예전 청크는 비활성화해 검색에서 제외하며, 물리적으로 삭제하지 않습니다.
- 전체 파일 검증이 먼저 수행됩니다. 작업 중단 시 완료된 배치는 보존되고, 완료 전까지 검색은 차단됩니다.
- `index` 실행 중에는 크롤링/청킹 결과 파일을 교체하거나 같은 DB에 다른 `index`를 실행하지 마세요.
- 입력이 한도를 초과하면 내용을 자동으로 잘라 저장하지 않고 오류로 알려줍니다.
- `verify`는 모든 입력 청크가 DB에 활성 상태로 있고 해시·벡터(1024차원, 정규화)·컬렉션 메타데이터가 맞는지 확인합니다. `run_pipeline.py`가 임시 DB 검증에 씁니다.
- `search`는 질문·관련 청크·출처를 확인하는 검색 테스트입니다. 아직 LLM 답변을 생성하지 않습니다.
- 검색 거리는 정답 확률이 아닙니다. 상위 결과에 정답 공지가 들어오는지 원문과 비교하세요.

다른 입력/DB를 사용하려면 각 실행에 `--input 경로`, `--db 경로`를 전달하세요.
네트워크 없이 캐시된 모델만 사용하려면 `--offline`을 추가하세요.

## 실제 질문 테스트

수집된 공지에 답이 있는 질문부터 비교하세요.

```bash
python knowledge/embeddings/embed_notices.py search "수강정정 신청 방법" --top-k 5
python knowledge/embeddings/embed_notices.py search "다문화가정 장학금 신청 안내" --top-k 5
python knowledge/embeddings/embed_notices.py search "연구실 안전교육 이수 방법" --top-k 5
```

이 질문들은 테스트 예시이며 정량적 정확도 평가 세트는 아닙니다.

## 앱 검색

이 스크립트의 `search`는 벡터 검색만 합니다. 실제 서버(`app/chains/rag_chain.py`)는 여기에 더해 다음을 합니다.

- 공지·강의계획서 두 컬렉션의 벡터 검색과 BM25(글자 2-gram) 키워드 검색 결과를 RRF로 합칩니다.
- 질문에서 해석한 기준 학기와 맞지 않는 공지는 빼고, 지난 학기 공지는 순위를 낮춥니다.
- 한 공지에서 최대 2개 청크까지만 넣고 상위 5개(`RAG_TOP_K`)를 답변에 씁니다.

그래서 `search` 결과와 서비스 답변의 근거가 다를 수 있습니다. 두 컬렉션의 임베딩 모델 revision은 같게 유지하세요.
