# Module: `app/auth`

Authentication and authorization: account creation, login, and the JWT
dependency used to protect every user-facing endpoint.

| File | Responsibility |
|---|---|
| `service.py` | `register_user`, `authenticate`, `delete_user_data` |
| `dependencies.py` | `get_current_user` FastAPI dependency (Bearer JWT) |

---

## `service.py`

- `register_user(session, email, password, display_name) -> User`
  - hashes the password (`app/core/security.hash_password`),
  - inserts the user, commits,
  - on `IntegrityError` (duplicate email) rolls back and raises
    `EmailAlreadyRegistered` → route maps to **409**.
- `authenticate(session, email, password) -> User`
  - looks up by email, verifies bcrypt; raises `InvalidCredentials` otherwise
    → route maps to **401**.
- `delete_user_data(session, user_id)`
  - deletes the user row; DB cascades delete conversations, turns, memories,
    embeddings, versions, and preferences.

Custom exceptions keep HTTP mapping in the routes instead of leaking ORM
errors.

## `dependencies.py`

`get_current_user` is the security gate for protected routes:

1. `HTTPBearer` extracts the `Authorization: Bearer <token>` header.
2. `decode_access_token` validates signature + expiry and returns the user UUID.
3. The user row is loaded; missing user (deleted account) → 401.

Any decode failure → **401 "Invalid or expired token"**. No password is ever
touched here.

## Token lifecycle

- Issued at register/login via `create_access_token` (`core/security`).
- `sub` = user UUID; default lifetime 7 days (`JWT_EXPIRE_MINUTES`).
- Stateless (no server-side session store) — revoking requires changing the
  secret or adding a denylist later.

## Flow

```
POST /api/v1/auth/register → register_user → 201 TokenResponse
POST /api/v1/auth/login    → authenticate   → 200 TokenResponse
GET /api/v1/users/me       → get_current_user → UserOut
DELETE /api/v1/users/me/data → delete_user_data → cascade wipe
```

Note: profile/preferences HTTP routes live in `app/api/routes/users.py` and
`app/api/routes/preferences.py`; the deletion logic lives here so the cascade
stays with auth.