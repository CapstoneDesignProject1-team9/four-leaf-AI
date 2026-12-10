"""배포 파이프라인과 로드밸런서가 쓰는 헬스체크."""

from fastapi import APIRouter

from app.models.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """서버가 요청을 받을 수 있는지 알려준다.

    Returns:
        서비스 이름과 버전이 담긴 ``status="ok"`` 응답.
    """
    return HealthResponse(status="ok", service="four-leaf-ai", version="1.0.0")
