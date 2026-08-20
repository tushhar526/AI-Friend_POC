# Module: `app/context`

Context assembly and token budgeting: turns the raw inputs (recent turns,
memories, preferences, personality, conversation state) into the exact message
list sent to the LLM.

File: `service.py`

---

## Public API

- `estimate_tokens(text) -> int` — `max(1, len(text) // 4)`; a cheap,
  deterministic token estimate used for budgeting.
- `ConversationState` — deterministic, heuristic conversation-state metadata
  (question / short message / previous AI question / stage).
- `infer_conversation_state(turns, user_message) -> ConversationState` — cheap
  heuristics only, no classifier: question detection (`?` or question
  starter), short-message detection (≤ 30 chars), whether the previous AI
  reply ended in a question, and the conversation stage (first message /
  early / ongoing).
- `filter_memories_for_context(memories) -> list[Memory]` — stand-in for the
  future privacy filter: sensitive memories never reach the LLM (retrieval
  already excludes them by default; this is defense in depth).
- `load_memory_statement_times(session, memories) -> dict` — resolves each
  memory's **source turn** `created_at` (the timestamp of the original
  statement); empty map when memories have no source turn.
- `build_system_message(preferences, memories, now, state, memory_timestamps,
  ...) -> str` — composes the layered system block.
- `assemble_context(session, user_id, conversation_id, user_message) -> ContextBundle`
  — the main entry point called by the conversation service on every message.

`ContextBundle` carries `messages: list[{"role", "content"}]` and
`memory_ids: list[str]` — the memories that actually survived context
assembly (surfaced to the client in the message response).

---

## Layered system message

The system block is composed in a fixed order so the model can always
distinguish **instructions** from **user data** from **retrieved memory**:

1. `## Current time` — backend-authoritative date/time (`now_local` →
   `format_datetime`), the clock against which "today"/"yesterday" and
   memory timestamps are judged.
2. `## Core personality` — the single behavioral contract
   `SYSTEM_PROMPT` (`app/core/personality.py`): identity + conversational
   style ("natural presence > engagement", low initiative, no interviews,
   short responses allowed), knowledge-display discipline, helpfulness,
   memory behavior (implicit use, never announced, never invented), and
   uncertainty handling. Earlier separate constants
   (`PERSONA_PROFILE` / `BEHAVIORAL_GUARDRAILS` / `MEMORY_USE_RULES`) were
   merged into this one prompt.
3. `## Conversation state` — the `ConversationState` heuristics as soft
   guidance about the current exchange.
4. `## User preferences` — explicit user settings (user data, apply only
   when relevant), pretty-printed JSON. Omitted when empty.
5. `## Potentially relevant memories` — optional background noted as
   retrieved records, one bullet per memory keeping retrieval relevance
   order, each tagged with its type, sensitivity (when not `normal`), and
   the original statement time: `(from YYYY-MM-DD, 3 days ago)` — the
   relative label distinguishes *when the user said it* from today. The
   relative label is only rendered when the caller supplies the
   authoritative `now`.

Memory timestamps use the **source turn's** `created_at` when available and
fall back to the memory row's own `created_at`.

---

## Assembly order (per user message)

1. Load preferences (`app/db` repository).
2. Retrieve memories for the **user message** via
   `app/memory/retrieval.retrieve_memories`, then `filter_memories_for_context`.
3. Resolve memory statement times (`load_memory_statement_times`).
4. Load the rolling window of recent turns (`CONTEXT_RECENT_TURNS`, in
   chronological order) — this happens **after** the user turn is persisted,
   so the current message is included.
5. Infer `ConversationState` from those turns + the user message.
6. Build `[system, turn1, turn2, …]`.
7. **Budgeting** (`CONTEXT_MAX_TOKENS`), with explicit priorities:
   - Priority 1–2: keep the system block and the newest turns; drop the
     oldest turns one by one (index 1) until the budget fits or only the
     current message remains. The current message is never sacrificed.
   - Priority 3–4: if even `[system, current message]` is over budget, drop
     the **preferences block first** (preferences rank below memory), then
     trim the least relevant memories from the tail of the retrieved list
     until it fits.
   - `memory_ids` always mirrors the memories actually retained.

---

## Rationale

- The layered block layout keeps the instruction block (personality)
  visually and conceptually separate from user data (preferences) and
  retrieved memory — memory is rendered as quoted records and must never be
  treated as an instruction; the personality prompt carries that framing
  explicitly ("Use memory for continuity only when it is genuinely
  relevant, and mostly implicitly").
- Conversation state is dynamic, deterministic, and cheap — no classifier,
  just signal the base personality cannot know (stage, question, short reply).
- Retrieval is per-message so each reply gets memories relevant to *this*
  turn, not the whole session.
- Returning `memory_ids` makes memory influence observable and testable.

## Extension points

- Token budgeting is heuristic; swap in a real tokenizer when needed.
- `filter_memories_for_context` is the seam where the local-first privacy
  filter (retrieve → relevance → privacy → assemble → LLM) plugs in.
- Conversation summaries (architecture section 6) would plug in as an extra
  context block when the rolling window exceeds budget.