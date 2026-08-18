import uuid

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import hash_password, verify_password
from app.db import repositories as repo
from app.db.models import User


class EmailAlreadyRegistered(Exception):
    pass


class InvalidCredentials(Exception):
    pass


async def register_user(
    session: AsyncSession, email: str, password: str, display_name: str | None
) -> User:
    try:
        user = await repo.create_user(
            session,
            email=email.lower(),
            password_hash=hash_password(password),
            display_name=display_name,
        )
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise EmailAlreadyRegistered from None
    return user


async def authenticate(session: AsyncSession, email: str, password: str) -> User:
    user = await repo.get_user_by_email(session, email.lower())
    if user is None or not verify_password(password, user.password_hash):
        raise InvalidCredentials
    return user


async def delete_user_data(session: AsyncSession, user_id: uuid.UUID) -> None:
    await repo.delete_user(session, user_id)
    await session.commit()