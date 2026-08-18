import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.deps import get_authed_user, get_db_session
from app.api.schemas import MemoryOut, MemoryUpdate
from app.db.models import User
from app.memory import service as memory_service

router = APIRouter()


@router.get("", response_model=list[MemoryOut])
async def list_memories(
    status_filter: str | None = Query(default=None, alias="status"),
    type_filter: str | None = Query(default=None, alias="type"),
    user: User = Depends(get_authed_user),
    session=Depends(get_db_session),
):
    memories = await memory_service.list_memories(session, user.id, status_filter, type_filter)
    return [MemoryOut.model_validate(memory) for memory in memories]


@router.patch("/{memory_id}", response_model=MemoryOut)
async def update_memory(
    memory_id: uuid.UUID,
    request: MemoryUpdate,
    user: User = Depends(get_authed_user),
    session=Depends(get_db_session),
):
    updates = request.model_dump(exclude_unset=True)
    memory = await memory_service.patch_memory(session, user.id, memory_id, updates)
    if memory is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found")
    await session.commit()
    return MemoryOut.model_validate(memory)


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory(
    memory_id: uuid.UUID, user: User = Depends(get_authed_user), session=Depends(get_db_session)
):
    deleted = await memory_service.delete_memory(session, user.id, memory_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found")
    await session.commit()