import argparse
import ctypes
import io
import os
import queue
import sys
import tempfile
import time
import wave

import httpx

BASE_URL = "http://127.0.0.1:8010"
MAX_ATTEMPTS = 3
BASE_DELAY = 0.5
MAX_DELAY = 4.0

VOICE_SAMPLE_RATE = 16000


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


# --- voice I/O ---------------------------------------------------------------


def _record_until_enter() -> bytes:
    """Record microphone until Enter, return a WAV byte stream (16 kHz mono)."""
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "voice mode needs sounddevice:  pip install \".[voice]\"  (or 'sounddevice')"
        ) from exc

    if not sd.query_devices(kind="input"):
        raise RuntimeError("no microphone found")

    chunks: queue.Queue = queue.Queue()

    def callback(indata, frames, time_info, status):
        chunks.put(indata.copy())

    stream = sd.InputStream(
        samplerate=VOICE_SAMPLE_RATE,
        channels=1,
        dtype="int16",
        callback=callback,
    )
    stream.start()
    try:
        input("  (recording... press Enter to stop) ")
    finally:
        stream.stop()
        stream.close()

    frames = []
    while True:
        try:
            frames.append(chunks.get_nowait())
        except queue.Empty:
            break
    if not frames:
        return b""

    pcm = np.concatenate(frames)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(VOICE_SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


def _play_audio(audio_bytes: bytes, suffix: str) -> None:
    """Play audio on Windows via MCI (works for WAV and MP3, no extra deps)."""
    if os.name != "nt":
        print("  (audio playback is only supported on Windows)")
        return
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(audio_bytes)
    try:
        mci = ctypes.windll.winmm.mciSendStringW
        alias = "aifriend_clip"
        media_type = "waveaudio" if suffix == ".wav" else "mpegvideo"
        result = mci(f'open "{path}" type {media_type} alias {alias}', None, 0, None)
        if result:
            raise RuntimeError(f"could not open audio for playback (MCI error {result})")
        mci(f"play {alias} wait", None, 0, None)
        mci(f"close {alias}", None, 0, None)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _voice_capture(client: httpx.Client, headers: dict, language: str | None) -> str | None:
    """One voice turn: record -> transcribe -> return the transcript (or None)."""
    print("speak now")
    try:
        wav_bytes = _record_until_enter()
    except (EOFError, KeyboardInterrupt):
        print("\n(recording cancelled)")
        return None
    if not wav_bytes:
        print("(no audio captured - try again)")
        return None
    try:
        res = _call(
            client,
            "POST",
            "/api/v1/audio/transcribe",
            files={"audio": ("mic.wav", wav_bytes, "audio/wav")},
            data={"language": language} if language else None,
            headers=headers,
        )
        res.raise_for_status()
    except Exception as exc:
        print(f"could not transcribe: {exc}")
        return None
    return res.json()["transcript"]


def _speak(client: httpx.Client, headers: dict, text: str, language: str | None) -> None:
    try:
        res = _call(
            client,
            "POST",
            "/api/v1/audio/synthesize",
            json={"text": text, "language": language},
            headers=headers,
        )
        res.raise_for_status()
    except Exception as exc:
        print(f"(could not synthesize speech: {exc})")
        return
    print("  (playing reply)")
    _play_audio(res.content, ".mp3")


# --- session -----------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Friend chat client (text or voice)")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument(
        "--login",
        help="email to log in with (defaults to a fresh no-account demo session)",
    )
    parser.add_argument("--password")
    parser.add_argument(
        "--voice",
        action="store_true",
        help="start in voice mode (speak instead of typing; /text switches back)",
    )
    parser.add_argument(
        "--speech-language",
        default=None,
        help="BCP-47/ISO 639-1 language for STT and TTS (default: server default)",
    )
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
        voice_mode = args.voice
        last_reply = None
        print(
            "commands: /memories, /history, /quit; modes: /voice, /text, "
            "(/speak replays the last reply)"
        )
        print(f"mode: {'voice' if voice_mode else 'text'}")

        while True:
            try:
                if voice_mode:
                    content = _voice_capture(client, headers, args.speech_language)
                    if content:
                        print(f"you> {content}")
                else:
                    content = input("you> ").strip()
            except RuntimeError as exc:
                print(exc)
                print("falling back to text mode - fix the issue, then type /voice")
                voice_mode = False
                continue
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not content:
                continue
            if content == "/quit":
                break
            if content == "/voice":
                voice_mode = True
                print("voice mode on - speak your messages")
                continue
            if content == "/text":
                voice_mode = False
                print("text mode on - type your messages")
                continue
            if content == "/speak":
                if last_reply:
                    _speak(client, headers, last_reply, args.speech_language)
                else:
                    print("no reply to replay yet")
                continue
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
                    last_reply = data["ai_turn"]["content"]
                    memory_ids = data.get("used_memory_ids", [])
                    suffix = f"  [memories: {', '.join(memory_ids)}]" if memory_ids else ""
                    print(f"ai> {last_reply}{suffix}")
                    if voice_mode and last_reply:
                        _speak(client, headers, last_reply, args.speech_language)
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
