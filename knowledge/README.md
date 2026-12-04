# knowledge/ — 검색 데이터

AI 튜터가 검색하는 공지·강의계획서 데이터를 만드는 코드와 결과물입니다. 서버는 이 폴더의 문서를 직접 읽지 않고, `vectorstores/`의 ChromaDB만 엽니다.

```text
knowledge/
├── crawlers/          # 공지(crawl_knu_notices.py), 강의계획서(crawl_knu_syllabi.py), 에브리타임
├── raw/               # 수집 원본 JSONL·첨부파일 (Git 제외)
├── preprocessing/     # 전처리(preprocess_*.py)와 청킹(chunk_*.py)
├── ocr_overrides/     # OCR이 깨진 이미지 공지를 사람이 옮겨 적은 텍스트 (<게시글번호>.md)
├── processed/         # 전처리·청킹 결과와 보고서 (Git 제외)
├── embeddings/        # BGE-M3 임베딩·ChromaDB 색인 (embed_notices.py)
└── vectorstores/      # knu_notice_bge_m3, knu_syllabi_bge_m3 (Git 제외, S3에서 받음)
```

- 실행 순서와 명령은 [루트 README 3장](../README.md#3-검색-데이터-만들기)에 있습니다.
- 색인 옵션과 동작은 [embeddings/README.md](embeddings/README.md)를 보세요.
- 공지를 바꿨으면 전처리부터 다시 돌리고 `embed_notices.py index`로 색인합니다. 색인은 바뀐 청크만 새로 임베딩합니다.

## OCR 대체 텍스트

졸업요건표처럼 이미지로만 올라온 공지는 OCR 결과가 깨져서 검색되지 않는 경우가 있습니다. 이럴 때는 이미지를 보고 내용을 `ocr_overrides/<게시글번호>.md`에 옮겨 적습니다. 전처리가 이 파일이 있으면 OCR 결과 대신 사용하고 `text_extraction="manual"`로 표시합니다. 게시글 번호는 공지 URL의 `wr_id` 값입니다.
