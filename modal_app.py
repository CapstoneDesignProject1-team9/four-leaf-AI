"""Modal에서 vLLM으로 Llama 3.1 8B 기반 모델과 학생용 LoRA를 서빙한다.

API는 OpenAI 호환이다. 요청의 ``model``에 ``meta-llama/Llama-3.1-8B-Instruct``(앱의
``VLLM_BASE_MODEL``과 같다) 또는 ``student-lora``를 넣는다. 요청이 없으면 컨테이너가 0개로 줄고,
그 뒤 첫 요청은 콜드 스타트를 기다린다.

배포:
    modal deploy modal_app.py
"""

import os
import subprocess
import time

import modal

APP_NAME = "four-leaf-llama"
BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
BASE_MODEL_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
PORT = 8000
ADAPTERS_PATH = "/models/adapters"
HF_CACHE_PATH = "/root/.cache/huggingface"

app = modal.App(APP_NAME)

# Modal Volumes keep uploads and the gated base model cache out of image layers.
adapter_volume = modal.Volume.from_name("four-leaf-adapters", create_if_missing=True, version=2)
# Reuse the workspace's existing HF cache volume rather than duplicating it.
hf_cache_volume = modal.Volume.from_name("four-leaf-model-cache", create_if_missing=True)

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.0-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0")
    .env({"HF_HOME": HF_CACHE_PATH})
)


@app.server(
    image=vllm_image,
    # Prefer the lower-cost L4; fall back to A10 when L4 capacity is unavailable.
    gpu=["L4", "A10"],
    cpu=4,
    memory=24576,
    startup_timeout=1200,
    # 질문이 띄엄띄엄 와도 꺼지지 않게 마지막 요청 뒤 15분 동안 켜 둔다(그만큼 GPU 요금).
    scaledown_window=900,
    # 평소엔 0(쉬면 꺼짐, 다음 첫 요청은 콜드 스타트로 수 분 대기). 시연 때만
    # MODAL_MIN_CONTAINERS=1 modal deploy modal_app.py 로 켜 두고, 끝나면 0으로 다시 배포한다.
    # 1이면 GPU 한 대 요금이 쉬는 동안에도 계속 나간다.
    min_containers=int(os.environ.get("MODAL_MIN_CONTAINERS", "0")),
    max_containers=1,
    target_concurrency=1,
    port=PORT,
    volumes={
        ADAPTERS_PATH: adapter_volume,
        HF_CACHE_PATH: hf_cache_volume,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class LlamaServer:
    """인증이 걸린 OpenAI 호환 vLLM 서버. 쉬면 0개로 줄어든다."""

    @modal.enter()
    def start(self):
        """vLLM 서버를 띄우고 모델 로드가 끝날 때까지 기다린다.

        Modal은 포트가 열리면 준비됐다고 보므로, ``/health``가 응답할 때까지 직접 기다려
        모델 로드 실패가 분명히 드러나게 한다.

        Raises:
            RuntimeError: Hugging Face 토큰이 없거나 vLLM이 시작 중에 죽었을 때.
            TimeoutError: 제한 시간 안에 준비되지 않았을 때.
        """
        import os

        # Support either common Hugging Face token variable name in the existing
        # Modal secret without printing or exposing its value.
        if "HF_TOKEN" not in os.environ and os.environ.get("HUGGING_FACE_HUB_TOKEN"):
            os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"]
        if not os.environ.get("HF_TOKEN"):
            raise RuntimeError(
                "Modal secret 'huggingface-secret' must contain HF_TOKEN or HUGGING_FACE_HUB_TOKEN"
            )

        command = [
            "vllm",
            "serve",
            BASE_MODEL,
            "--revision",
            BASE_MODEL_REVISION,
            "--host",
            "0.0.0.0",
            "--port",
            str(PORT),
            # 앱의 VLLM_BASE_MODEL, 로컬 docker-compose vLLM과 같은 이름으로 서빙한다.
            "--served-model-name",
            BASE_MODEL,
            "--enable-lora",
            "--max-loras",
            "1",
            "--max-lora-rank",
            "16",
            "--lora-modules",
            f"student-lora={ADAPTERS_PATH}/adapter_student_llama",
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "8",
            "--gpu-memory-utilization",
            "0.90",
            "--dtype",
            "half",
        ]
        self.process = subprocess.Popen(command)

        # Modal considers the server ready when the port accepts connections.
        # Wait for vLLM's model initialization so failed loads exit clearly.
        import httpx

        deadline = time.monotonic() + 1100
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"vLLM exited during startup (code {self.process.returncode})")
            try:
                response = httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2)
                if response.is_success:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(2)
        raise TimeoutError("vLLM did not become healthy before the startup deadline")

    @modal.exit()
    def stop(self):
        """vLLM 프로세스를 끝내고 모델 캐시 볼륨을 저장한다."""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
        hf_cache_volume.commit()
