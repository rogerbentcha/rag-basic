from fastapi import APIRouter

router = APIRouter(
    prefix="/ask"
)

@router.get("")
async def read_document():
    return {"route": "/ask"}