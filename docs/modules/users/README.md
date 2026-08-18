# Module: `app/users`

User-facing personalization and account data. Small by design — most user
logic (registration, profile, deletion) lives in `app/auth`; this module owns
preferences.

File: `service.py`

---

## Responsibilities

- `get_preferences(session, user_id) -> dict` — reads `user_preferences`
  (JSONB), returns `{}` when the user never set any.
- `update_preferences(session, user_id, preferences) -> dict` — upserts the
  JSONB document (one row per user, unique `user_id`) and commits.

## HTTP surface (routes in `app/api/routes/`)

| Endpoint | Handler |
|---|---|
| `GET /users/me` | `routes/users.py` → `get_current_user` → `UserOut` |
| `DELETE /users/me/data` | `routes/users.py` → `app/auth.delete_user_data` (full cascade) |
| `GET /preferences` | `routes/preferences.py` → `get_preferences` |
| `PATCH /preferences` | `routes/preferences.py` → `update_preferences` |

## How preferences affect the AI

`app/context/service.build_system_message` serializes the preferences JSON
into the system prompt ("User preferences (respect these when relevant): …").
The model is instructed to treat them as guidance, not rules — e.g.
`{"formality": "casual"}` changes tone without overriding the personality.

## Notes

- Preferences are a **replace-all merge**: `PATCH` sends the full document.
  Deep-merge semantics can be added later if needed.
- `DELETE /users/me/data` removes the user row; `ON DELETE CASCADE` wipes
  conversations, turns, memories, embeddings, versions, and preferences in one
  statement — the "right to be forgotten" path of the POC.
