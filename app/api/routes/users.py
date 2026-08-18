from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_authed_user, get_db_session
from app.api.schemas import DeleteDataResponse, UserOut
from app.auth.dependencies import get_current_user
from app.auth.service import delete_user_data
from app.db.models import User

router = APIRouter()


@router.get("/me", response_model=UserOut)
async def get_me(user: User = Depends(get_current_user)) -> User:
    return user


@router.delete("/me/data", response_model=DeleteDataResponse)
async def delete_me_data(
    user: User = Depends(get_authed_user), session=Depends(get_db_session)
) -> DeleteDataResponse:
    await delete_user_data(session, user.id)
    return DeleteDataResponse(deleted=True, user_id=user.id)