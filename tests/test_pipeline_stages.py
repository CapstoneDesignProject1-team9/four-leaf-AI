"""run_pipeline.py 3~6단계 테스트: 결과 검증, VectorDB 보존·임시 DB·운영 반영, 재실행, 통합 실행.

실제 사이트·모델·운영 데이터는 쓰지 않는다.
- 운영 경로·작업 폴더·백업 폴더는 모두 임시 디렉터리로 바꾼다(sandbox, 자동 적용).
- 크롤러는 작업 폴더 파일만 갱신하는 가짜로 바꾼다.
- 전처리·청킹·check는 실제 스크립트를 별도 프로세스로 실행한다.
- 색인·검증은 tests/pipeline_fake_embed.py(실제 embed_notices.py + 해시 벡터)로 실행한다.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

import run_pipeline as rp

ROOT = Path(rp.__file__).resolve().parent
FAKE_EMBED = ROOT / "tests/pipeline_fake_embed.py"


# ================================================================ 공용 도구


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    """운영 경로·작업 폴더·백업·잠금을 모두 임시 디렉터리로 바꾼다(모든 테스트에 적용)."""
    production = tmp_path / "production"
    for corpus in rp.CORPORA:
        monkeypatch.setitem(
            rp.CORPUS_PATHS,
            corpus,
            rp.CorpusPaths(
                raw=production / corpus / "raw.jsonl",
                documents=production / corpus / "documents.jsonl",
                chunks=production / corpus / "chunks.jsonl",
                db=production / corpus / "db",
                collection=rp.CORPUS_PATHS[corpus].collection,
            ),
        )
    monkeypatch.setattr(rp, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(rp, "STAGING_DB_DIR", tmp_path / "staging")
    monkeypatch.setattr(rp, "BACKUPS_DIR", tmp_path / "backups")
    return tmp_path


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), "utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def notice(post_id: str, body: str = "장학금 신청 안내") -> dict:
    content = f"{post_id}번 공지입니다. {body}. 신청 기간과 제출 서류를 확인하세요."
    return {
        "post_id": post_id,
        "title": f"공지 {post_id}",
        "url": f"https://example.test/notice?wr_id={post_id}",
        "date": "2026-12-01",
        "content": content,
        "attachments": [],
        "content_hash": sha(content),
    }


def course(code: str, semester: str = "2학기", text: str = "자료구조와 알고리즘") -> dict:
    return {
        "year": "2026",
        "semester": semester,
        "course_code": code,
        "course_name": f"과목{code}",
        "url": f"https://example.test/syllabus/{code}",
        "syllabus": {"general": f"{code} {text} 강의계획", "weekly_schedule": "1주차 소개"},
    }


def run_script(*arguments, env: dict | None = None) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [sys.executable, *map(str, arguments)],
        cwd=ROOT,
        env={**os.environ, **rp.CHILD_ENV, **(env or {})},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def build_production(root: Path, corpus: str, records: list[dict]) -> None:
    """실제 전처리·청킹 스크립트와 가짜 임베더로 '운영' 원본·처리 결과·DB를 만든다."""
    raw = root / corpus / "raw.jsonl"
    documents = root / corpus / "documents.jsonl"
    chunks = root / corpus / "chunks.jsonl"
    write_jsonl(raw, records)
    extra = ["--overwrite"] if corpus == "syllabi" else []
    run_script(rp.SCRIPTS[f"preprocess_{corpus}"], "--input", raw, "--output", documents, *extra)
    run_script(rp.SCRIPTS["chunk"], "--input", documents, "--output", chunks)
    run_script(
        FAKE_EMBED, "index", "--corpus", corpus, "--input", chunks, "--db", root / corpus / "db"
    )


@pytest.fixture(scope="module")
def production_template(tmp_path_factory) -> Path:
    """운영 데이터 견본(모듈에서 한 번만 만든다): 공지 2건, 2026/1학기 강좌 2개."""
    root = tmp_path_factory.mktemp("production-template")
    build_production(root, "notices", [notice("900001"), notice("900002", "수강신청 안내")])
    build_production(root, "syllabi", [course("A1", "1학기"), course("A2", "1학기")])
    return root


@pytest.fixture
def production(sandbox, production_template) -> Path:
    target = sandbox / "production"
    shutil.copytree(production_template, target)
    return target


def snapshot(root: Path) -> dict:
    return {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


class FakeTools:
    """run_pipeline의 명령 실행기 대체.

    - 크롤러: 작업 폴더의 --output에 레코드를 덧붙이고 상태 파일만 쓴다(네트워크 없음).
    - 전처리·청킹·check: 실제 스크립트를 실행한다.
    - index·verify: 가짜 임베더(tests/pipeline_fake_embed.py)로 실행한다(모델 없음).
    """

    def __init__(self, crawled=None, crawler_status="ok", embed_fail=None, interrupt_on=None):
        self.crawled = crawled or {}
        self.crawler_status = crawler_status
        self.embed_fail = embed_fail
        self.interrupt_on = interrupt_on
        self.calls: list[tuple[str, str]] = []
        self.logs: list[str] = []

    def __call__(self, command, **kwargs):
        assert kwargs["shell"] is False and kwargs["cwd"] == rp.PROJECT_ROOT
        script = Path(command[1]).name
        sub = command[2] if script == "embed_notices.py" else ""
        self.calls.append((script, sub))
        if self.interrupt_on == (script, sub):
            raise KeyboardInterrupt
        if script.startswith("crawl_knu_"):
            return self.crawl(command)
        env = dict(kwargs["env"])
        if script == "embed_notices.py" and sub in ("index", "verify"):
            command = [command[0], str(FAKE_EMBED), *command[2:]]
            if self.embed_fail:
                env["FAKE_EMBED_FAIL"] = self.embed_fail
        result = subprocess.run(
            command,
            cwd=kwargs["cwd"],
            env=env,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.logs.append(result.stdout + result.stderr)
        return result

    def crawl(self, command):
        corpus = "notices" if "notices" in Path(command[1]).name else "syllabi"
        output = Path(command[command.index("--output") + 1])
        records = [json.loads(json.dumps(r)) for r in self.crawled.get(corpus, [])]
        if corpus == "notices":
            attachments = Path(command[command.index("--attachment-dir") + 1])
            for record in records:
                for attachment in record["attachments"]:
                    path = attachments / record["post_id"] / attachment["name"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"%PDF fake")
                    attachment["local_path"] = str(path)  # 프로젝트 밖이면 크롤러도 절대 경로
        existing = output.read_text("utf-8") if output.exists() else ""
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            existing + "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), "utf-8"
        )
        stats = {"stats": {"failed": 0}} if corpus == "notices" else {"counts": {"failed": 0}}
        Path(command[command.index("--status-file") + 1]).write_text(
            json.dumps({"status": self.crawler_status, **stats}), "utf-8"
        )
        return subprocess.CompletedProcess(command, 0 if self.crawler_status == "ok" else 3)

    def ran(self, script: str, sub: str = "") -> bool:
        return any(call == (script, sub) for call in self.calls)


def run_real(monkeypatch, *argv: str, tools: FakeTools | None = None) -> tuple[int, str]:
    """실행 차단을 푼 상태로 main을 실행한다(명령은 FakeTools가 처리)."""
    monkeypatch.setattr(rp, "REAL_EXECUTION_ENABLED", True)
    monkeypatch.setattr(rp, "detect_device", lambda: "cpu")  # torch를 불러오지 않는다
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        code = rp.main(list(argv), runner=tools or FakeTools())
    return code, out.getvalue()


def only_run_id() -> str:
    runs = [p.name for p in rp.RUNS_DIR.iterdir() if p.is_dir()]
    assert len(runs) == 1, runs
    return runs[0]


def state_of(run_id: str) -> dict:
    return json.loads((rp.RUNS_DIR / run_id / "state.json").read_text("utf-8"))


def notice_attachment(post_id: str) -> dict:
    record = notice(post_id, "첨부 확인")
    record["attachments"] = [
        {
            "name": "안내문.pdf",
            "url": f"https://example.test/download?wr_id={post_id}",
            "text": "첨부파일 본문: 제출 서류 목록",
            "text_extraction": "pdf",
        }
    ]
    return record


# ================================================================ 3단계: 전처리·청킹 결과 검증


META = {"post_id": "1", "url": "u", "title": "t"}


def make_docs(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "w" / "raw.jsonl"
    documents = tmp_path / "w" / "documents.jsonl"
    write_jsonl(raw, [notice("1")])
    write_jsonl(
        documents,
        [
            {"document_id": "d1", "text": "본문", "metadata": META},
            {"document_id": "d2", "text": "첨부", "metadata": META},
        ],
    )
    return raw, documents


def chunk(chunk_id: str, document_id: str = "d1", text: str = "본문 청크", **metadata) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "chunk_text": text,
        "content_hash": sha(text),
        "metadata": {"post_id": "1", "url": "u", **metadata},
    }


def test_validate_documents_passes_and_counts(tmp_path):
    raw, documents = make_docs(tmp_path)
    summary = rp.validate_documents("notices", raw, documents)
    assert summary["input_records"] == 1 and summary["documents"] == 2 and summary["posts"] == 1


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda docs: docs.append(dict(docs[0])), "중복 document_id"),
        (lambda docs: docs[0]["metadata"].pop("title"), "metadata.title 없음"),
        (lambda docs: docs[1].update(text="  "), "text 없음"),
        (lambda docs: docs[0].pop("metadata"), "metadata 없음"),
        (lambda docs: docs.clear(), "전처리 결과가 비었습니다"),
    ],
)
def test_validate_documents_rejects_bad_output(tmp_path, mutate, message):
    raw, documents = make_docs(tmp_path)
    records = read_jsonl(documents)
    mutate(records)
    write_jsonl(documents, records)
    with pytest.raises(rp.PipelineError, match=message):
        rp.validate_documents("notices", raw, documents)


def test_validate_documents_rejects_corrupt_jsonl_empty_input_and_report_mismatch(tmp_path):
    raw, documents = make_docs(tmp_path)
    documents.write_text(documents.read_text("utf-8") + "{깨진 줄\n", "utf-8")
    with pytest.raises(rp.PipelineError, match="전처리 결과을 읽지 못했습니다"):
        rp.validate_documents("notices", raw, documents)

    raw, documents = make_docs(tmp_path)
    documents.with_suffix(".report.json").write_text(json.dumps({"documents": 5}), "utf-8")
    with pytest.raises(rp.PipelineError, match="보고서의 문서 수"):
        rp.validate_documents("notices", raw, documents)

    raw.write_text("", "utf-8")
    with pytest.raises(rp.PipelineError, match="전처리 입력이 비었습니다"):
        rp.validate_documents("notices", raw, documents)


def test_validate_chunks_passes(tmp_path):
    _, documents = make_docs(tmp_path)
    chunks = tmp_path / "w" / "chunks.jsonl"
    write_jsonl(chunks, [chunk("c1"), chunk("c2", "d2", "첨부 청크")])
    assert rp.validate_chunks("notices", documents, chunks) == {
        "documents": 2,
        "chunks": 2,
        "posts": 1,
    }


@pytest.mark.parametrize(
    "records, message",
    [
        ([chunk("c1"), chunk("c1"), chunk("c2", "d2")], "중복 chunk_id"),
        ([chunk("c1"), {**chunk("c2", "d2"), "content_hash": "x"}], "content_hash 불일치"),
        ([chunk("c1"), chunk("c2", "없는문서")], "문서에 없는 document_id"),
        ([chunk("c1")], "청크가 없는 문서 1개"),
        ([chunk("c1"), chunk("c2", "d2", tags=["a"])], "metadata 값은"),
        ([chunk("c1"), {**chunk("c2", "d2"), "metadata": {"post_id": "1"}}], "metadata.url 없음"),
        ([chunk("c1"), {**chunk("c2", "d2"), "chunk_text": ""}], "chunk_text 없음"),
        ([], "청킹 결과가 비었습니다"),
    ],
)
def test_validate_chunks_rejects_bad_output(tmp_path, records, message):
    _, documents = make_docs(tmp_path)
    chunks = tmp_path / "w" / "chunks.jsonl"
    write_jsonl(chunks, records)
    with pytest.raises(rp.PipelineError, match=message):
        rp.validate_chunks("notices", documents, chunks)


# ================================================================ 4단계: VectorDB 보존·복사·반영


def test_preservation_problems_cases():
    baseline = {
        "exists": True,
        "active": 100,
        "post_ids": ["a", "b"],
        "terms": {"2026/1학기": 60, "2026/2학기": 40},
    }
    same = {"active": 100, "post_ids": ["a", "b"], "terms": {"2026/1학기": 60, "2026/2학기": 40}}
    assert rp.preservation_problems(baseline, same) == []
    assert rp.preservation_problems({"exists": False}, {"active": 0}) == []

    lost = rp.preservation_problems(baseline, {"active": 69, "post_ids": ["a"], "terms": {}})
    assert len(lost) == 3
    assert "2026/1학기" in lost[0] and "출처 1개" in lost[1] and "30%" in lost[2]


def test_read_db_summary_reads_fake_db_and_rejects_bad_db(production, tmp_path):
    paths = rp.CORPUS_PATHS["syllabi"]
    before = snapshot(paths.db)
    summary = rp.read_db_summary(paths.db, paths.collection, include_ids=True)
    assert summary["exists"] and summary["metadata"]["index_state"] == "ready"
    assert summary["active"] == len(read_jsonl(paths.chunks)) == len(summary["ids"])
    assert summary["terms"] == {"2026/1학기": summary["active"]}
    assert snapshot(paths.db) == before  # 읽기 전용

    assert rp.read_db_summary(tmp_path / "none", paths.collection)["exists"] is False
    with pytest.raises(rp.PipelineError, match="컬렉션"):
        rp.read_db_summary(paths.db, "없는_컬렉션")
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "chroma.sqlite3").write_bytes(b"not a database" * 100)
    with pytest.raises(rp.PipelineError):
        rp.read_db_summary(broken, paths.collection)


def test_copy_db_consistently_copies_and_checks(production, tmp_path):
    source = rp.CORPUS_PATHS["notices"].db
    target = tmp_path / "copy"
    fingerprint = rp.copy_db_consistently(source, target)
    assert fingerprint == rp.db_fingerprint(source)
    assert snapshot(target).keys() == {target / p.relative_to(source) for p in snapshot(source)}


def test_copy_db_gives_up_when_source_keeps_changing(production, tmp_path, monkeypatch):
    source = rp.CORPUS_PATHS["notices"].db
    counter = iter(range(100))
    monkeypatch.setattr(rp, "db_fingerprint", lambda path: [["x", 0, next(counter)]])
    monkeypatch.setattr(rp.time, "sleep", lambda seconds: None)
    with pytest.raises(rp.PipelineError, match="계속 바뀝니다"):
        rp.copy_db_consistently(source, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_copy_db_consistently_rejects_corrupt_sqlite(tmp_path):
    source = tmp_path / "db"
    source.mkdir()
    (source / "chroma.sqlite3").write_bytes(b"\0" * 10 + b"garbage" * 500)
    with pytest.raises(rp.PipelineError, match="sqlite 검사 실패"):
        rp.copy_db_consistently(source, tmp_path / "copy")


def test_rewrite_attachment_paths_keeps_separator_style(tmp_path):
    work = rp.work_paths(rp.PROJECT_ROOT / "knowledge/pipeline_runs/R", "notices")
    target = rp.PROJECT_ROOT / "knowledge/raw/notices/attachments"
    outside = rp.work_paths(tmp_path / "runs/R", "notices")
    records = [
        {
            "attachments": [
                {"local_path": "knowledge\\pipeline_runs\\R\\notices\\raw\\attachments\\9\\a.pdf"},
                {"local_path": "knowledge/pipeline_runs/R/notices/raw/attachments/9/b.pdf"},
                {"local_path": "knowledge\\raw\\notices\\attachments\\1\\old.pdf"},
                {"local_path": ""},
            ]
        }
    ]
    assert rp._rewrite_attachment_paths(records, work, target) == 2
    paths = [a["local_path"] for a in records[0]["attachments"]]
    assert paths == [
        "knowledge\\raw\\notices\\attachments\\9\\a.pdf",
        "knowledge/raw/notices/attachments/9/b.pdf",
        "knowledge\\raw\\notices\\attachments\\1\\old.pdf",
        "",
    ]

    absolute = [{"attachments": [{"local_path": str(outside.attachments / "9" / "c.pdf")}]}]
    assert rp._rewrite_attachment_paths(absolute, outside, tmp_path / "prod") == 1
    assert Path(absolute[0]["attachments"][0]["local_path"]) == tmp_path / "prod" / "9" / "c.pdf"


def test_path_fingerprint_detects_directory_changes(tmp_path):
    folder = tmp_path / "d"
    folder.mkdir()
    (folder / "a").write_text("1", "utf-8")
    first = rp.path_fingerprint(folder)
    (folder / "a").write_text("22", "utf-8")
    assert rp.path_fingerprint(folder) != first
    assert rp.path_fingerprint(tmp_path / "missing") is None


def test_promotion_rollback_restores_files_and_dirs(tmp_path):
    target_file = tmp_path / "prod" / "raw.jsonl"
    target_file.parent.mkdir()
    target_file.write_text("old", "utf-8")
    new_file = tmp_path / "new.jsonl"
    new_file.write_text("new", "utf-8")
    created = tmp_path / "prod" / "created.txt"
    target_dir = tmp_path / "prod" / "db"
    target_dir.mkdir()
    (target_dir / "x").write_text("old-db", "utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "x").write_text("new-db", "utf-8")

    promotion = rp.Promotion(tmp_path / "backup")
    promotion.replace_dir(staging, target_dir, "DB")
    promotion.replace_file(new_file, target_file, "원본")
    promotion.replace_file(new_file, created, "새 파일")
    assert (target_dir / "x").read_text("utf-8") == "new-db"
    assert target_file.read_text("utf-8") == "new" and created.exists()

    assert promotion.rollback() == []
    assert (target_dir / "x").read_text("utf-8") == "old-db"
    assert (staging / "x").read_text("utf-8") == "new-db"
    assert target_file.read_text("utf-8") == "old" and not created.exists()


def test_detect_device_falls_back_to_cpu(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("python 없음")

    monkeypatch.setattr(rp.subprocess, "run", broken)
    assert rp.detect_device() == "cpu"
    monkeypatch.setattr(
        rp.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 3)
    )
    assert rp.detect_device() == "cpu"
    monkeypatch.setattr(
        rp.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0)
    )
    assert rp.detect_device() == "cuda"


def test_resolve_embed_device():
    assert rp.resolve_embed_device("cpu") == ("cpu", "8")
    assert rp.resolve_embed_device("cuda", "cpu") == ("cuda", "64")
    assert rp.resolve_embed_device("auto", "cuda") == ("cuda", "64")
    assert rp.resolve_embed_device(None) == (rp.AUTO, rp.AUTO)


# ================================================================ 5·6단계: 통합 실행


def test_real_execution_is_blocked_by_default(sandbox):
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        code = rp.main(["--corpus", "notices", "--skip-crawl"], runner=FakeTools())
    assert code == 2 and "[실행 차단]" in out.getvalue()
    assert not rp.RUNS_DIR.exists()


def test_full_run_then_promote_accumulates_semesters(production, monkeypatch):
    """첫 실행(크롤링~임베딩) → 운영 데이터 그대로 → --resume --promote로 백업 후 반영."""
    before = snapshot(production)
    tools = FakeTools(
        crawled={"notices": [notice_attachment("900003")], "syllabi": [course("B1", "2학기")]}
    )
    code, out = run_real(monkeypatch, "--year", "2026", "--semester", "2학기", tools=tools)
    assert code == 0, out + "\n".join(tools.logs)
    assert snapshot(production) == before, "promote 전에는 운영 데이터가 그대로여야 한다"
    run_id = only_run_id()
    state = state_of(run_id)
    assert state["status"] == "completed"
    assert all(step["status"] == "success" for step in state["steps"].values())
    assert all(step["inputs"] is not None and "seconds" in step for step in state["steps"].values())
    assert f"--resume {run_id} --promote" in out
    assert tools.ran("embed_notices.py", "index") and tools.ran("embed_notices.py", "verify")

    promote_tools = FakeTools()
    code, out = run_real(monkeypatch, "--resume", run_id, "--promote", tools=promote_tools)
    assert code == 0, out
    assert promote_tools.calls == []  # 이전 결과를 모두 재사용하고 반영만 한다
    assert state_of(run_id)["status"] == "promoted"

    notices = rp.CORPUS_PATHS["notices"]
    raw = read_jsonl(notices.raw)
    assert [r["post_id"] for r in raw] == ["900001", "900002", "900003"]
    local_path = Path(raw[2]["attachments"][0]["local_path"])
    assert local_path == notices.raw.parent / "attachments" / "900003" / "안내문.pdf"
    assert local_path.read_bytes() == b"%PDF fake"
    summary = rp.read_db_summary(notices.db, notices.collection)
    assert summary["metadata"]["index_state"] == "ready"
    assert "900003" in summary["post_ids"] and summary["active"] == len(read_jsonl(notices.chunks))

    syllabi = rp.CORPUS_PATHS["syllabi"]
    terms = rp.read_db_summary(syllabi.db, syllabi.collection)["terms"]
    assert set(terms) == {"2026/1학기", "2026/2학기"}  # 다른 학기 데이터 누적 보존
    assert {r["course_code"] for r in read_jsonl(syllabi.raw)} == {"A1", "A2", "B1"}

    backup = rp.BACKUPS_DIR / run_id
    assert json.loads((backup / "promote.json").read_text("utf-8"))["applied"]
    old_raw = next(p for p in (backup / "files").rglob("raw.jsonl") if "notices" in p.parts)
    assert old_raw.read_bytes() == before[production / "notices" / "raw.jsonl"]
    assert len(list((backup / "vectorstores").rglob("chroma.sqlite3"))) == 2

    code, out = run_real(monkeypatch, "--resume", run_id, "--promote")
    assert code == 1 and "이미 운영 반영까지 끝났습니다" in out


def test_unchanged_input_skips_reindex(production, monkeypatch):
    before = snapshot(production)
    tools = FakeTools()
    code, out = run_real(monkeypatch, "--corpus", "notices", "--skip-crawl", tools=tools)
    assert code == 0, out + "\n".join(tools.logs)
    assert not tools.ran("embed_notices.py", "index")
    assert "재색인하지 않습니다" in out and "건너뜀" in out
    assert not rp.STAGING_DB_DIR.exists() or not any(rp.STAGING_DB_DIR.iterdir())

    code, out = run_real(monkeypatch, "--resume", only_run_id(), "--promote")
    assert code == 0, out
    # 같은 내용이면 원본·문서·청크·DB 모두 그대로다(보고서의 경로 기록만 이번 실행 기준으로 바뀜).
    def data(snap):
        return {path: body for path, body in snap.items() if not path.name.endswith(".report.json")}

    assert data(snapshot(production)) == data(before)


def test_embed_failure_keeps_production_then_resume_reuses_done_steps(production, monkeypatch):
    before = snapshot(production)
    crawled = {"notices": [notice("900003")]}
    tools = FakeTools(crawled=crawled, embed_fail="encode")
    code, out = run_real(monkeypatch, "--corpus", "notices", tools=tools)
    run_id = only_run_id()
    assert code == 1, out
    assert f"--resume {run_id} --from-stage embed" in out
    assert snapshot(production) == before
    state = state_of(run_id)
    assert state["status"] == "failed" and state["failed_step"] == "notices/embed/색인"

    retry = FakeTools(crawled=crawled)
    code, out = run_real(monkeypatch, "--resume", run_id, tools=retry)
    assert code == 0, out + "\n".join(retry.logs)
    assert retry.calls == [("embed_notices.py", "index"), ("embed_notices.py", "verify")]
    # crawl 3 + preprocess 2 + chunk 2 + check 2 + 임시 DB 준비 1 (색인부터 다시 실행)
    assert out.count("이전 실행 결과 재사용") == 10
    assert snapshot(production) == before


def test_interrupt_then_resume(production, monkeypatch):
    # 운영 원본에 색인되지 않은 공지를 하나 더 두어 재색인이 필요하게 만든다.
    notices = rp.CORPUS_PATHS["notices"]
    write_jsonl(
        notices.raw, [notice("900001"), notice("900002", "수강신청 안내"), notice("900004")]
    )
    before = snapshot(production)
    tools = FakeTools(interrupt_on=("embed_notices.py", "index"))
    code, out = run_real(monkeypatch, "--corpus", "notices", "--skip-crawl", tools=tools)
    run_id = only_run_id()
    assert code == 130 and "[중단]" in out and f"--resume {run_id} --from-stage embed" in out
    assert state_of(run_id)["status"] == "interrupted"
    assert not (rp.RUNS_DIR / rp.LOCK_NAME).exists()  # 중단돼도 잠금은 풀린다
    assert snapshot(production) == before

    code, out = run_real(monkeypatch, "--resume", run_id, "--promote")
    assert code == 0, out
    assert "900004" in rp.read_db_summary(notices.db, notices.collection)["post_ids"]
    assert notices.raw.read_bytes() == before[notices.raw]  # 크롤링하지 않았으니 원본은 그대로


def test_resume_reruns_from_changed_file_and_from_stage(production, monkeypatch):
    code, out = run_real(monkeypatch, "--corpus", "notices", "--skip-crawl", "--check-only")
    assert code == 0, out
    run_id = only_run_id()
    work = rp.work_paths(rp.RUNS_DIR / run_id, "notices")

    tools = FakeTools()
    code, out = run_real(monkeypatch, "--resume", run_id, "--from-stage", "check", tools=tools)
    assert code == 0, out
    assert tools.calls == [("embed_notices.py", "check")]

    records = read_jsonl(work.documents)
    write_jsonl(work.documents, records[:-1])  # 작업 파일이 바뀌면 그 작업부터 다시 실행
    tools = FakeTools()
    code, out = run_real(monkeypatch, "--resume", run_id, tools=tools)
    assert code == 0, out
    assert tools.calls[0] == ("preprocess_notices.py", "")
    assert read_jsonl(work.documents) == records

    code, out = run_real(monkeypatch, "--resume", run_id, "--from-stage", "crawl")
    assert code == 1 and "preprocess부터 시작했습니다" in out
    code, out = run_real(monkeypatch, "--resume", "없는실행")
    assert code == 2
    code, out = run_real(monkeypatch, "--resume", "20990101-000000")
    assert code == 1 and "실행 기록이 없습니다" in out
    code, out = run_real(monkeypatch, "--resume", run_id, "--corpus", "notices")
    assert code == 2


def test_preservation_blocks_db_data_without_raw(production, monkeypatch):
    """운영 DB에만 있는 2026/1학기 강좌(원본 없음)는 2학기만 수집한 결과로 덮지 않는다."""
    syllabi = rp.CORPUS_PATHS["syllabi"]
    syllabi.raw.unlink()
    before = snapshot(production)
    tools = FakeTools(crawled={"syllabi": [course("B1", "2학기")]})
    code, out = run_real(monkeypatch, "--corpus", "syllabi", "--year", "2026", "--semester", "2학기",
                         tools=tools)
    assert code == 1, out
    assert "보존 검사 실패" in out and "2026/1학기" in out
    assert "원본 없이 색인된 데이터" in out
    assert not tools.ran("embed_notices.py", "index")
    assert snapshot(production) == before


def promoted_ready_run(monkeypatch) -> str:
    tools = FakeTools(crawled={"notices": [notice("900003")]})
    code, out = run_real(monkeypatch, "--corpus", "notices", tools=tools)
    assert code == 0, out + "\n".join(tools.logs)
    return only_run_id()


def test_promote_failure_rolls_back_everything(production, monkeypatch):
    run_id = promoted_ready_run(monkeypatch)
    before = snapshot(production)
    staging = rp.work_paths(rp.RUNS_DIR / run_id, "notices").staging_db
    staging_before = snapshot(staging)
    original = rp.Promotion.replace_file

    def failing(self, source, target, label):
        if label.endswith("chunk 결과"):  # DB·원본·문서 교체 뒤에 실패
            raise OSError("디스크 오류 흉내")
        return original(self, source, target, label)

    monkeypatch.setattr(rp.Promotion, "replace_file", failing)
    code, out = run_real(monkeypatch, "--resume", run_id, "--promote")
    assert code == 1 and "모두 롤백했습니다" in out, out
    assert snapshot(production) == before
    assert snapshot(staging) == staging_before  # 임시 DB도 제자리로
    assert state_of(run_id)["status"] == "failed"

    monkeypatch.setattr(rp.Promotion, "replace_file", original)
    code, out = run_real(monkeypatch, "--resume", run_id, "--promote")
    assert code == 0, out
    assert snapshot(production) != before


def test_promote_interrupted_rolls_back(production, monkeypatch):
    run_id = promoted_ready_run(monkeypatch)
    before = snapshot(production)
    original = rp.Promotion.replace_file

    def interrupted(self, source, target, label):
        if label.endswith("원본"):
            raise KeyboardInterrupt
        return original(self, source, target, label)

    monkeypatch.setattr(rp.Promotion, "replace_file", interrupted)
    code, out = run_real(monkeypatch, "--resume", run_id, "--promote")
    assert code == 130 and "모두 롤백했습니다" in out
    assert snapshot(production) == before


def test_promote_reports_locked_production_db(production, monkeypatch):
    run_id = promoted_ready_run(monkeypatch)
    before = snapshot(production)
    db = rp.CORPUS_PATHS["notices"].db
    real_replace = os.replace

    def locked(source, target):
        if Path(source) == db:
            raise PermissionError(32, "다른 프로세스가 파일을 사용 중")
        return real_replace(source, target)

    monkeypatch.setattr(rp.os, "replace", locked)
    code, out = run_real(monkeypatch, "--resume", run_id, "--promote")
    assert code == 1 and "AI 서버" in out
    assert snapshot(production) == before


def test_promote_refuses_when_production_changed(production, monkeypatch):
    run_id = promoted_ready_run(monkeypatch)
    sqlite_file = rp.CORPUS_PATHS["notices"].db / "chroma.sqlite3"
    stat = sqlite_file.stat()
    os.utime(sqlite_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    code, out = run_real(monkeypatch, "--resume", run_id, "--promote")
    assert code == 1 and "복사 이후 바뀌었습니다" in out

    run_id = promoted_ready_run_again(monkeypatch)
    raw = rp.CORPUS_PATHS["notices"].raw
    raw.write_text(raw.read_text("utf-8") + json.dumps(notice("900009")) + "\n", "utf-8")
    code, out = run_real(monkeypatch, "--resume", run_id, "--promote")
    assert code == 1 and "운영 원본이 실행 중에 바뀌었습니다" in out


def promoted_ready_run_again(monkeypatch) -> str:
    shutil.rmtree(rp.RUNS_DIR)
    shutil.rmtree(rp.STAGING_DB_DIR, ignore_errors=True)
    return promoted_ready_run(monkeypatch)


def test_lock_blocks_concurrent_run(production, monkeypatch):
    rp.RUNS_DIR.mkdir(parents=True)
    lock = rp.RUNS_DIR / rp.LOCK_NAME
    lock.write_text('{"run_id": "other"}', "utf-8")
    tools = FakeTools()
    code, out = run_real(monkeypatch, "--corpus", "notices", "--skip-crawl", tools=tools)
    assert code == 1 and "다른 파이프라인이 실행 중" in out and tools.calls == []
    assert lock.exists()  # 남의 잠금은 지우지 않는다


# ================================================================ --promote는 매번 직접 붙여야 한다


def test_resume_does_not_inherit_promote(sandbox):
    run_dir = rp.RUNS_DIR / "RUN"
    run_dir.mkdir(parents=True)
    options = rp.plan_options(rp.build_parser().parse_args(["--corpus", "notices", "--promote"]))
    (run_dir / "state.json").write_text(
        json.dumps({"run_id": "RUN", "status": "failed", "options": options, "steps": {}}), "utf-8"
    )
    parser = rp.build_parser()
    restored, _ = rp.resolve_resume(parser.parse_args(["--resume", "RUN"]))
    assert restored.promote is False
    assert rp.PROMOTE not in rp.selected_stages(restored)
    restored, _ = rp.resolve_resume(parser.parse_args(["--resume", "RUN", "--promote"]))
    assert restored.promote is True and rp.selected_stages(restored)[-1] == rp.PROMOTE


def test_rerun_hint_never_adds_promote():
    plan = rp.build_plan(rp.build_parser().parse_args(["--corpus", "notices", "--promote"]), "RUN")
    assert plan.stages[-1] == rp.PROMOTE
    for step in plan.steps:
        assert "--promote" not in rp.rerun_hint(plan, step)
    out = io.StringIO()
    with redirect_stdout(out):
        rp.print_rerun_hint(plan, plan.steps[-1])
    first, second = out.getvalue().splitlines()
    assert "운영 데이터 변경 없음" in first and "--promote" not in first
    assert "직접 붙이세요" in second and second.endswith("--resume RUN --promote")


def test_promote_run_resumed_without_promote_keeps_production(production, monkeypatch):
    """--promote로 시작한 실행이 실패해도, --resume만 하면 운영 데이터를 바꾸지 않는다."""
    before = snapshot(production)
    crawled = {"notices": [notice("900003")]}
    tools = FakeTools(crawled=crawled, embed_fail="encode")
    code, out = run_real(monkeypatch, "--corpus", "notices", "--promote", tools=tools)
    run_id = only_run_id()
    assert code == 1
    hint = next(line for line in out.splitlines() if "다시 실행(운영 데이터 변경 없음)" in line)
    assert hint.strip().endswith(f"--resume {run_id} --from-stage embed")
    assert f"--resume {run_id} --from-stage embed --promote" in out  # 별도 안내 줄에만 있다

    code, out = run_real(monkeypatch, "--resume", run_id, tools=FakeTools(crawled=crawled))
    assert code == 0, out
    assert "[안내] 이전 실행은 --promote였지만" in out
    assert "운영 반영(promote)" not in out
    assert snapshot(production) == before
    assert not rp.BACKUPS_DIR.exists()
    state = state_of(run_id)
    assert state["status"] == "completed" and state["options"]["promote"] is False
    assert f"운영 반영: python run_pipeline.py --resume {run_id} --promote" in out

    code, out = run_real(monkeypatch, "--resume", run_id, "--promote")
    assert code == 0, out
    assert snapshot(production) != before and state_of(run_id)["status"] == "promoted"
