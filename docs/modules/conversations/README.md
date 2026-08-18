# Module: `app/conversations`

Conversation and turn management plus the synchronous chat loop that ties
context assembly, the LLM, persistence, and the async memory worker together.

File: `service.py`

---

## Responsibilities

- `create_conversation(session, user, title)` — insert + commit.
- `list_conversations(session, user)` — newest first.
- `get_conversation_detail(session, user, conversation_id)` — returns
  `(Conversation, [turns])` or `None` when missing / not owned (routes map to
  404 — no existence leak).
- `send_message(session, user, conversation_id, content)` — the chat loop
  (below).

---

## The chat loop (`send_message`)

```
1.  load conversation; reject if not owned or status != 'active'   → None (404)
2.  turn_index = next_turn_index + 1
3.  persist user turn
4.  auto-title: if conversation.title is empty → first 48 chars of message
5.  bundle = assemble_context(session, user, conv, content)   ← app/context
6.  reply = get_gateway().complete_chat(bundle.messages, LLM_MAX_TOKENS)
7.  persist ai turn (turn_index + 1)
8.  get_worker().enqueue({kind: memory_extraction, conversation_id, turn_ids})
9.  commit (one transaction: both turns + title)
10. return (user_turn, ai_turn, bundle.memory_ids)
```

Design decisions:

- **One transaction** for the whole exchange — no torn conversations if the
  LLM call or commit fails.
- **Async extraction**: the worker enqueue happens before commit, but the job
  runs out-of-band; chat latency is never blocked on memory processing
  (architecture §9).
- `used_memory_ids` comes from the context bundle, so the client can see which
  memories influenced the reply.
- `turn_index` is assigned sequentially (unique per conversation) — ordering
  is explicit, never `created_at`-dependent.
- Conversations are `status='active'` only; ending conversations is a future
  extension (schema already has `ended_at`).

---

## Dependencies

| Need | From |
|---|---|
| context assembly | `app/context/service.assemble_context` |
| LLM | `app/llm/gateway.get_gateway` |
| memory job | `app/workers/queue.get_worker` |
| persistence | `app/db/repositories` |

---

## Extension points

- End/archive conversations (set `status`, `ended_at`).
- Streaming replies (provider already isolates the call site in step 6).
- Conversation summaries when history grows past the context window — would
  hook in between steps 4 and 5.
