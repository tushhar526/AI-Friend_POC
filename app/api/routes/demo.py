from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse

from app.api.deps import get_db_session
from app.api.schemas import DemoStartResponse, UserOut
from app.core.config import get_settings
from app.core.rate_limit import get_limiter
from app.core.security import create_access_token, hash_password
from app.db import repositories as repo

router = APIRouter()
ui_router = APIRouter()


@router.post("/start", response_model=DemoStartResponse)
async def start_demo_session(request: Request, session=Depends(get_db_session)) -> DemoStartResponse:
    limiter = get_limiter()
    key = f"demo:{request.client.host if request.client else 'unknown'}"
    if not await limiter.allow(key):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Too many attempts")

    # Fixed demo identity: every demo session maps to the same user and
    # conversation, so stored context (memories, chat history) persists across
    # re-logins and is observable for testing.
    email = get_settings().demo_user_email
    user = await repo.get_user_by_email(session, email)
    if user is None:
        user = await repo.create_user(
            session,
            email=email,
            password_hash=hash_password("demo"),
            display_name="Demo User",
        )
    conversations = await repo.list_conversations(session, user.id)
    conversation = conversations[0] if conversations else await repo.create_conversation(
        session, user.id, "Demo conversation"
    )
    await session.commit()
    return DemoStartResponse(
        access_token=create_access_token(user.id),
        user=UserOut.model_validate(user),
        conversation_id=conversation.id,
    )


@ui_router.get("/demo", response_class=HTMLResponse, include_in_schema=False)
async def demo_ui() -> str:
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Friend - demo chat</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 720px; margin: 40px auto; padding: 0 16px; color: #222; }
  h1 { font-size: 1.4rem; }
  #status { font-size: 0.85rem; color: #667; margin: 8px 0; }
  #chat { border: 1px solid #ddd; border-radius: 8px; padding: 12px; height: 420px; overflow-y: auto; background: #fafafa; }
  .turn { margin: 8px 0; padding: 8px 12px; border-radius: 8px; white-space: pre-wrap; }
  .turn.user { background: #dbeafe; margin-left: 40px; }
  .turn.ai { background: #eef2f7; margin-right: 40px; }
  .turn.ai .mem { display: block; font-size: 0.75rem; color: #667; margin-top: 4px; }
  .row { display: flex; gap: 8px; margin-top: 10px; }
  input { flex: 1; padding: 10px; border: 1px solid #ccc; border-radius: 8px; }
  button { padding: 10px 18px; border: none; border-radius: 8px; background: #2563eb; color: #fff; cursor: pointer; }
  button:disabled { background: #9ca3af; cursor: not-allowed; }
</style>
</head>
<body>
<h1>AI Friend - demo chat</h1>
<p id="status">Not started. No account needed.</p>
<button id="start">Start demo session</button>
<div id="chat" hidden></div>
<div class="row" id="compose" hidden>
  <input id="input" placeholder="Type a message... (try: remember that my favorite color is blue)">
  <button id="send">Send</button>
</div>

<script>
const chat = document.getElementById("chat");
const statusEl = document.getElementById("status");
const startBtn = document.getElementById("start");
const compose = document.getElementById("compose");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send");

let token = null;
let convId = null;

function esc(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function appendTurn(speaker, content, memoryIds) {
  const div = document.createElement("div");
  div.className = "turn " + speaker;
  div.innerHTML = esc(content);
  if (speaker === "ai" && memoryIds && memoryIds.length) {
    const mem = document.createElement("span");
    mem.className = "mem";
    mem.textContent = "memories used: " + memoryIds.join(", ");
    div.appendChild(mem);
  }
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

async function api(path, options) {
  const headers = { "Content-Type": "application/json" };
  if (token) headers["Authorization"] = "Bearer " + token;
  const res = await fetch(path, { ...options, headers });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || res.status + " " + res.statusText);
  }
  return res.json();
}

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  try {
    const data = await api("/api/v1/demo/start", { method: "POST", body: "{}" });
    token = data.access_token;
    convId = data.conversation_id;
    statusEl.textContent = "Demo session ready (user: " + data.user.email + "). Same demo identity is reused every time; chat history and memories persist.";
    chat.hidden = false;
    compose.hidden = false;
    chat.innerHTML = "";
    const detail = await api("/api/v1/conversations/" + convId);
    detail.turns.forEach((t) => appendTurn(t.speaker, t.content));
    input.focus();
  } catch (err) {
    statusEl.textContent = "Failed to start demo: " + err.message;
    startBtn.disabled = false;
  }
});

async function send() {
  const content = input.value.trim();
  if (!content) return;
  input.value = "";
  appendTurn("user", content);
  sendBtn.disabled = true;
  try {
    const data = await api("/api/v1/conversations/" + convId + "/messages", {
      method: "POST",
      body: JSON.stringify({ content }),
    });
    appendTurn("ai", data.ai_turn.content, data.used_memory_ids);
  } catch (err) {
    appendTurn("ai", "Error: " + err.message);
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

sendBtn.addEventListener("click", send);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter") send();
});
</script>
</body>
</html>"""