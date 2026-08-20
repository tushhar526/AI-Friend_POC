from fastapi import APIRouter

from app.api.routes import (
    audio,
    auth,
    conversations,
    demo,
    health,
    memories,
    preferences,
    users,
)

api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(conversations.router, prefix="/conversations", tags=["conversations"])
api_router.include_router(memories.router, prefix="/memories", tags=["memories"])
api_router.include_router(preferences.router, prefix="/preferences", tags=["preferences"])
api_router.include_router(audio.router, prefix="/audio", tags=["audio"])
api_router.include_router(demo.router, prefix="/demo", tags=["demo"])