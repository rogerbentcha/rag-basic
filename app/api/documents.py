from fastapi import APIRouter

router = APIRouter(
    prefix="/documents"
)

@router.get("")
async def read_document():
    return {"route": "/documents"}