from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.deps import get_db_session
from app.api.schemas import LoginRequest, RegisterRequest, TokenResponse, UserOut
from app.auth.service import (
    EmailAlreadyRegistered,
    InvalidCredentials,
    authenticate,
    register_user,
)
from app.auth.dependencies import get_current_user
from app.core.rate_limit import get_limiter
from app.core.security import create_access_token
from app.db.models import User

router = APIRouter()


def _token_response(user: User) -> TokenResponse:
    return TokenResponse(access_token=create_access_token(user.id), user=UserOut.model_validate(user))


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(request: RegisterRequest, session=Depends(get_db_session)) -> TokenResponse:
    try:
        user = await register_user(session, request.email, request.password, request.display_name)
    except EmailAlreadyRegistered:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")
    return _token_response(user)


@router.post("/login", response_model=TokenResponse)
async def login(request: LoginRequest, http_request: Request, session=Depends(get_db_session)) -> TokenResponse:
    limiter = get_limiter()
    key = f"login:{http_request.client.host if http_request.client else 'unknown'}"
    if not await limiter.allow(key):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Too many attempts")
    try:
        user = await authenticate(session, request.email, request.password)
    except InvalidCredentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    return _token_response(user)


@router.get("/me", response_model=UserOut)
async def me(user: User = Depends(get_current_user)) -> User:
    return user