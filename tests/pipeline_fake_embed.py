"""테스트 전용: 모델 없이 embed_notices.py를 실행한다.

BGE-M3 대신 텍스트 해시로 만든 1024차원 정규화 벡터를 쓰므로 모델 다운로드·로딩이 없다.
나머지(check·index·verify·비활성화·컬렉션 메타데이터)는 실제 embed_notices.py 코드 그대로다.
ChromaDB 파일 잠금이 테스트 프로세스에 남지 않도록 별도 프로세스로 실행한다.

    python tests/pipeline_fake_embed.py index --corpus notices --input ... --db ...
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "knowledge/embeddings/embed_notices.py"


def fake_vector(text: str, dimension: int = 1024) -> list[float]:
    seed = hashlib.sha256(text.encode("utf-8")).digest()
    values = [((seed[i % len(seed)] + i) % 251) - 125.0 for i in range(dimension)]
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def main() -> None:
    spec = importlib.util.spec_from_file_location("embed_notices_fake", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class FakeEmbedder:
        def __init__(self, device, cache_dir, revision=module.MODEL_REVISION, local_only=False):
            self.revision = revision or module.MODEL_REVISION

        def load(self):
            if os.environ.get("FAKE_EMBED_FAIL") == "load":
                raise ValueError("가짜 모델 로딩 실패")

        def encode(self, texts):
            if os.environ.get("FAKE_EMBED_FAIL") == "encode":
                raise ValueError("가짜 임베딩 실패")
            return [fake_vector(text) for text in texts]

    module.Embedder = FakeEmbedder
    sys.argv = [str(SOURCE), *sys.argv[1:]]
    module.main()


if __name__ == "__main__":
    main()
