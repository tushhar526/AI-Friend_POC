# Module: `app/api`

The HTTP surface: routing, request/response schemas, and dependency plumbing.
Thin by design — all logic lives in the service modules; routes only wire
services to HTTP.

| File | Responsibility |
|---|---|
| `deps.py` | `get_db_session`, `get_authed_user` (re-exports auth dependency) |
| `schemas.py` | All Pydantic request/response models |
| `router.py` | Root `api_router`, mounts every route module under `/api/v1` |
| `routes/health.py` | `GET /health` liveness |
| `routes/auth.py` | register, login, `GET /users/me` token helpers |
| `routes/users.py` | profile + `DELETE /users/me/data` |
| `routes/conversations.py` | conversation CRUD + chat message endpoint |
| `routes/memories.py` | list / patch / delete memories |
| `routes/preferences.py` | get / update preferences |

---

## `schemas.py`

Pydantic v2 models with `from_attributes=True` for ORM serialization:

- **Auth**: `RegisterRequest` (EmailStr, password ≥ 8), `LoginRequest`,
  `TokenResponse` (JWT + user), `UserOut`.
- **Conversations**: `ConversationCreate`, `ConversationOut`,
  `ConversationDetail` (with turns), `TurnOut`, `MessageRequest`
  (1–8000 chars), `MessageResponse` (both turns + `used_memory_ids`).
- **Memories**: `MemoryOut` (full record), `MemoryUpdate` (partial patch with
  ranges on confidence).
- **Users**: `PreferencesOut` / `PreferencesUpdate` (JSONB-ish dicts),
  `DeleteDataResponse`.

## Dependencies (`deps.py`)

- `get_db_session` → yields an `AsyncSession` (from `app/db/session.py`).
- `get_authed_user` → requires `get_current_user` from `app/auth/dependencies.py`;
  returns the `User` ORM object.

Routes combine them, e.g.
`user: User = Depends(get_authed_user), session=Depends(get_db_session)`.
Transaction control stays in the services (most commit; read endpoints don't).

## `router.py`

Mounting table (all under `app = create_app()` prefix `/api/v1`):

| Prefix | Router |
|---|---|
| (none) | `routes/health` |
| `/auth` | `routes/auth` |
| `/users` | `routes/users` |
| `/conversations` | `routes/conversations` |
| `/memories` | `routes/memories` |
| `/preferences` | `routes/preferences` |

## Route conventions

- 404 when a resource exists but belongs to another user (no information
  leak about ID existence).
- 401 from the JWT dependency; 409 on duplicate email; 429 from rate limits.
- List endpoints support query params (`status`, `type` for memories).
- 204 on successful DELETE.
- `POST /conversations/{id}/messages` is rate limited per user and returns
  `used_memory_ids` so clients can observe memory influence.

Adding an endpoint: define schema → implement service function → thin route →
mount in `router.py`.