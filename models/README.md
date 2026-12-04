# LoRA 어댑터

GPU 머신에서 로컬 vLLM(`four-leaf-infra`의 `docker-compose.dev.yml --profile gpu`)을 띄울 때 마운트하는 어댑터 위치입니다. 운영 서비스는 Modal Volume `four-leaf-adapters`에 올린 어댑터를 쓰므로 이 폴더가 필요 없습니다.

```text
models/student-lora/adapter_student_llama/      # RAFT 학생용 LoRA (서비스에서 사용)
models/professor-lora/adapter_professor_llama/  # 초기 교수자 LoRA 실험 (현재 미사용)
```

각 폴더에는 PEFT 형식의 `adapter_config.json`과 `adapter_model.safetensors`가 있어야 합니다. base model은 `meta-llama/Llama-3.1-8B-Instruct`, rank는 16입니다. vLLM의 `--max-lora-rank`는 rank 이상이어야 합니다. 가중치는 용량이 커서 Git에 올리지 않습니다.
