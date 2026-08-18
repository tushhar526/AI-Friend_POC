import argparse
import sys
import time

import httpx

BASE_URL = "http://127.0.0.1:8010"
MAX_ATTEMPTS = 3
BASE_DELAY = 0.5
MAX_DELAY = 4.0


def _call(client: httpx.Client, method: str, path: str, **kwargs) -> httpx.Response:
    """Request with retry on transient failures (network errors, 408/429/5xx)."""
    delay = BASE_DELAY
    last_error = "unknown error"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            last_error = str(exc)
        else:
            if response.status_code in (408, 429) or response.status_code >= 500:
                last_error = f"HTTP {response.status_code}"
            else:
                return response
        if attempt == MAX_ATTEMPTS:
            break
        print(f"... transient issue ({last_error}); retrying in {delay:.1f}s")
        time.sleep(delay)
        delay = min(MAX_DELAY, delay * 2)
    raise RuntimeError(f"request failed after {MAX_ATTEMPTS} attempts: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Friend text-only chat client")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument(
        "--login",
        help="email to log in with (defaults to a fresh no-account demo session)",
    )
    parser.add_argument("--password")
    args = parser.parse_args()

    with httpx.Client(base_url=args.base_url, timeout=60) as client:
        try:
            if args.login:
                if not args.password:
                    print("--password is required with --login")
                    sys.exit(1)
                res = _call(client, "POST", "/api/v1/auth/login", json={"email": args.login, "password": args.password})
                res.raise_for_status()
                conversation_id = input("conversation id (empty = new): ").strip()
                if not conversation_id:
                    created = _call(
                        client,
                        "POST",
                        "/api/v1/conversations",
                        json={"title": "CLI chat"},
                        headers=_auth(res.json()["access_token"]),
                    )
                    created.raise_for_status()
                    conversation_id = created.json()["id"]
                token = res.json()["access_token"]
                print(f"Logged in. conversation={conversation_id}")
            else:
                res = _call(client, "POST", "/api/v1/demo/start", json={})
                res.raise_for_status()
                data = res.json()
                token = data["access_token"]
                conversation_id = data["conversation_id"]
                print(f"Demo session started. user={data['user']['email']}")
        except Exception as exc:
            print(f"could not start session: {exc}")
            sys.exit(1)

        headers = _auth(token)
        print("Type commands: /memories, /history, /quit")

        while True:
            try:
                content = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not content:
                continue
            if content == "/quit":
                break
            if content.startswith("/"):
                _handle_command(client, headers, conversation_id, content)
                continue
            while True:
                try:
                    res = _call(
                        client,
                        "POST",
                        f"/api/v1/conversations/{conversation_id}/messages",
                        json={"content": content},
                        headers=headers,
                    )
                    res.raise_for_status()
                    data = res.json()
                    memory_ids = data.get("used_memory_ids", [])
                    suffix = f"  [memories: {', '.join(memory_ids)}]" if memory_ids else ""
                    print(f"ai> {data['ai_turn']['content']}{suffix}")
                    break
                except Exception as exc:
                    print(f"error: {exc}  (the session is still open - try again)")
                    choice = input("retry this same message? (y/N): ").strip().lower()
                    if choice not in ("y", "yes"):
                        break


def _handle_command(client: httpx.Client, headers: dict, conversation_id: str, command: str) -> None:
    try:
        if command == "/memories":
            res = _call(client, "GET", "/api/v1/memories", headers=headers)
            res.raise_for_status()
            memories = res.json()
            if not memories:
                print("no memories yet")
            for memory in memories:
                print(f"  [{memory['status']}] {memory['content']}")
        elif command == "/history":
            res = _call(client, "GET", f"/api/v1/conversations/{conversation_id}", headers=headers)
            res.raise_for_status()
            for turn in res.json().get("turns", []):
                print(f"  {turn['speaker']}: {turn['content']}")
        else:
            print(f"unknown command: {command}")
    except Exception as exc:
        print(f"error: {exc}")


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


if __name__ == "__main__":
    main()