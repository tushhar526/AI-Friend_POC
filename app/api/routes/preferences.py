from fastapi import APIRouter, Depends

from app.api.deps import get_authed_user, get_db_session
from app.api.schemas import PreferencesOut, PreferencesUpdate
from app.db.models import User
from app.users import service as users_service

router = APIRouter()


@router.get("", response_model=PreferencesOut)
async def get_preferences(user: User = Depends(get_authed_user), session=Depends(get_db_session)):
    return PreferencesOut(preferences=await users_service.get_preferences(session, user.id))


@router.patch("", response_model=PreferencesOut)
async def update_preferences(
    request: PreferencesUpdate, user: User = Depends(get_authed_user), session=Depends(get_db_session)
):
    updated = await users_service.update_preferences(session, user.id, request.preferences)
    return PreferencesOut(preferences=updated)