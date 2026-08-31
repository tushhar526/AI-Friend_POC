# AI Friend Backend — Audio Subsystem

**Voice as a modality around the existing conversation pipeline.**  
STT produces text → flows through normal pipeline (context, memory, LLM) → TTS converts reply back to audio. No separate "voice brain".

```
Voice Input → STT → Text → Conversation → Context → Memory → LLM → Text → TTS → Voice Output
```

---

## Architecture Overview

```
app/audio/
├── base.py              # Abstract interfaces (STTProvider, TTSProvider) + result types
├── stt.py               # STT provider registry + get_stt_provider()
├── tts.py               # TTS provider registry + get_tts_provider()
├── service.py           # App-level seam: validation + provider call + error translation
├── validation.py        # Upload validation (size, format sniffing)
├── exceptions.py        # AudioError hierarchy (400/413/415/502)
├── __init__.py          # Package docstring
└── providers/
    ├── __init__.py      # Provider implementations live here
    ├── mock_stt.py      # Deterministic offline STT stub
    ├── mock_tts.py      # Deterministic offline TTS stub
    ├── openai_stt.py    # OpenAI-compatible STT (Whisper, Groq, etc.)
    ├── google_stt.py    # Gemini :generateContent with inline audio
    └── coqui_tts.py     # Local Coqui neural TTS (default)
```

**Key principle**: The conversation layer, API routes, and business logic **only depend on the abstract interfaces** in `base.py`. Concrete providers are selected via configuration at startup.

---

## Provider Abstractions

### STTProvider (`base.py`)

```python
class STTProvider(ABC):
    name: str
    @abstractmethod
    async def transcribe(
        self,
        audio: bytes,
        *,
        content_type: str,
        language: str | None = None,
    ) -> STTResult:
        """Turn raw audio bytes into text."""
```

**STTResult** (dataclass, frozen):
- `transcript: str`
- `language: str | None`
- `duration: float | None`
- `confidence: float | None`

### TTSProvider (`base.py`)

```python
class TTSProvider(ABC):
    name: str
    @abstractmethod
    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
    ) -> TTSResult:
        """Turn text into audio bytes."""
```

**TTSResult** (dataclass, frozen):
- `audio: bytes`
- `content_type: str` (e.g. `audio/wav`, `audio/mpeg`)
- `format: str | None` (e.g. `wav`, `mp3`)
- `duration: float | None`

---

## Provider Registries

### STT Registry (`stt.py`)

```python
_STT_PROVIDERS: dict[str, type[STTProvider]] = {
    "mock": MockSTTProvider,
    "openai": OpenAISTTProvider,
    "google": GoogleSTTProvider,
}

def init_stt_provider(provider: str | None = None, settings: Settings | None = None) -> STTProvider
def get_stt_provider() -> STTProvider  # cached singleton
```

### TTS Registry (`tts.py`)

```python
_TTS_PROVIDERS: dict[str, type[TTSProvider]] = {
    "mock": MockTTSProvider,
    "coqui": CoquiTTSProvider,
}

def init_tts_provider(provider: str | None = None, settings: Settings | None = None) -> TTSProvider
def get_tts_provider() -> TTSProvider  # cached singleton
```

**Adding a new provider**: Implement the interface in `app/audio/providers/`, register it in the dict, set the `*_PROVIDER` env var. Zero changes to conversation/API code.

---

## Configuration (`.env`)

```bash
# STT
STT_PROVIDER=mock|openai|google        # default: mock
STT_MODEL=whisper-1|gemini-3.1-flash-lite  # model name (provider-specific)
STT_BASE_URL=https://api.openai.com/v1   # for openai provider
STT_API_KEY=...                          # for openai provider
GOOGLE_API_KEY=...                       # for google provider (shared)

# TTS
TTS_PROVIDER=mock|coqui                  # default: coqui
TTS_MODEL=tts_models/en/ljspeech/vits    # Coqui model-zoo name
TTS_LANGUAGE=en                          # default synthesis language (BCP-47)
TTS_DEVICE=cpu|cuda|auto                 # default: cpu
TTS_OUTPUT_FORMAT=wav                    # validated (only wav supported)
TTS_SPEAKER=                             # optional, for multi-speaker models

# Shared
AUDIO_MAX_UPLOAD_BYTES=10485760          # 10 MB STT upload limit
```

**Defaults are sensible for local dev**: `mock` for STT (no API key), `coqui` for TTS (fully local, no internet at runtime).

---

## HTTP Endpoints (`app/api/routes/audio.py`)

| Method | Path | Request | Response |
|--------|------|---------|----------|
| POST | `/api/v1/audio/transcribe` | multipart `audio` file + optional `language` form field | JSON `TranscribeResponse` |
| POST | `/api/v1/audio/synthesize` | JSON `{"text": "...", "language": "..."}` | Audio bytes with correct `Content-Type` |

- Both require auth (Bearer token)
- Rate-limited per user
- STT upload validated: empty (400), size > limit (413), unknown format (415)
- Format sniffed via magic bytes (RIFF/WAVE, OggS, ID3, EBML, ftyp)

---

## Provider Details

### Mock Providers (always available, zero deps)

| Provider | Behavior |
|----------|----------|
| `MockSTTProvider` | Returns fixed transcript `"mock transcript"` |
| `MockTTSProvider` | Returns deterministic fake bytes: `b"\xff\xfbmock-tts-" + text.encode()` |

Used for: tests, CI, offline development.

### OpenAI STT (`openai_stt.py`)

- POST `{STT_BASE_URL}/audio/transcriptions` (multipart)
- Retries transient failures via `with_retry`
- 401 → `ProviderAuthenticationError`
- Model from `STT_MODEL` (e.g. `whisper-1`)

### Google STT (`google_stt.py`)

- Gemini `:generateContent` with inline audio
- Model from `STT_MODEL` (must be audio-capable Gemini, e.g. `gemini-3.1-flash-lite`)
- Key from `GOOGLE_API_KEY` (shared with LLM/embeddings)
- 401/403 → `ProviderAuthenticationError`

### Coqui TTS (`coqui_tts.py`)

- **Only module importing Coqui** (`from TTS.api import TTS`)
- **Lazy model load**: first `synthesize()` call downloads (if needed) + loads model; cached forever
- **Thread offload**: `asyncio.to_thread` for load + inference → never blocks event loop
- **Concurrency guard**: `asyncio.Lock` serializes synthesis so local model isn't thrashed
- **Device resolution**: `cpu` | `cuda` | `auto` (CUDA if `torch.cuda.is_available()`)
- **Language/speaker**: only passed when model supports them (`is_multi_lingual`, `is_multi_speaker`)
- **Output**: 16-bit mono PCM WAV encoded in-memory (`wave` module) — no disk I/O
- **Dependencies**: `coqui-tts>=0.24`, `torch>=2.5`, `torchaudio>=2.5`, `torchcodec>=0.1`, `transformers>=4.48,<4.49`
- **System dependency**: `espeak-ng` (installed via Dockerfile)

---

## Error Handling (`exceptions.py`)

```
AudioError (400)
├── EmptyAudioError (400)
├── AudioTooLargeError (413)
├── UnsupportedAudioFormatError (415)
├── UnsupportedLanguageError (400)
├── SpeechToTextError (502)
├── TextToSpeechError (502)
└── ProviderAuthenticationError (502)
```

- API layer maps these to `HTTPException`
- Raw provider stack traces/credentials never reach clients
- Provider failures caught in `service.py` → translated to `AudioError` subclasses

---

## Testing

```bash
# Fast unit tests (no external services, no model downloads)
pytest tests/test_audio_providers.py tests/test_audio_api.py -v

# Audio flow integration (mock STT → conversation → mock TTS)
pytest tests/test_audio_flow.py -v

# Real Coqui integration (needs pip install ".[coqui]", downloads model)
pytest -m integration -k coqui_real_model
```

**Test strategy**:
- Unit tests inject fake modules via `sys.modules` — no Coqui install needed
- OpenAI/Google STT tested against `httpx.MockTransport`
- API tests run against offline `mock` providers
- `test_audio_flow.py` proves end-to-end: fake audio → STT → conversation → TTS → audio

---

## Running Locally

### With Docker (recommended — includes `espeak-ng`, torch, Coqui)

```bash
docker compose up --build
# API at http://localhost:8010
```

### Without Docker (host Python)

```bash
# Install Coqui extra (heavy: ~2 GB with torch)
pip install ".[coqui]"

# Or use mock TTS (no extra needed)
export TTS_PROVIDER=mock
export STT_PROVIDER=mock

uvicorn app.main:app --reload
```

### Environment

```bash
cp .env.example .env
# Edit as needed
```

---

## Extending with a New Provider

1. Create `app/audio/providers/my_tts.py`:
```python
from app.audio.base import TTSProvider, TTSResult
from app.core.config import Settings

class MyTTSProvider(TTSProvider):
    name = "mytts"
    def __init__(self, settings: Settings): ...
    async def synthesize(self, text: str, *, language: str | None = None) -> TTSResult: ...
```

2. Register in `app/audio/tts.py`:
```python
from app.audio.providers.my_tts import MyTTSProvider
_TTS_PROVIDERS = {"mock": ..., "coqui": ..., "mytts": MyTTSProvider}
```

3. Set `TTS_PROVIDER=mytts` in `.env` — done.

---

## Docker Considerations

- **Base image**: `python:3.12-slim`
- **System deps**: `espeak-ng` (for Coqui phonemizer)
- **Python deps**: Core + Coqui extra (torch, torchaudio, torchcodec, transformers<4.49)
- **Build**: `pip install .` reads `pyproject.toml`
- **GPU**: Use CUDA-enabled base image + `TTS_DEVICE=cuda` if needed (CPU works by default)
- **Model cache**: Coqui downloads model on first synthesis (~146 MB), cached in container filesystem

---

## File Structure Summary

```
app/
├── audio/
│   ├── base.py              # Interfaces + result types
│   ├── stt.py               # STT registry
│   ├── tts.py               # TTS registry
│   ├── service.py           # Validation + provider call + errors
│   ├── validation.py        # Upload validation + format sniffing
│   ├── exceptions.py        # AudioError hierarchy
│   ├── __init__.py
│   └── providers/
│       ├── __init__.py
│       ├── mock_stt.py
│       ├── mock_tts.py
│       ├── openai_stt.py
│       ├── google_stt.py
│       └── coqui_tts.py
├── api/
│   └── routes/
│       └── audio.py         # /transcribe, /synthesize endpoints
├── core/
│   ├── config.py            # Settings (incl. TTS_*, STT_*)
│   └── errors.py            # ProviderError base
└── ...

tests/
├── test_audio_providers.py  # Registry, mock, openai, google, coqui (stubbed)
├── test_audio_api.py        # Auth, validation, error mapping
├── test_audio_flow.py       # End-to-end with mocks
└── conftest.py              # TTS_PROVIDER=mock, STT_PROVIDER=mock

docker/
├── Dockerfile               # Installs espeak-ng, runs pip install .
└── entrypoint.sh
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Provider abstraction in `base.py` | Decouples conversation/API from concrete implementations |
| Registry pattern (`_STT_PROVIDERS`, `_TTS_PROVIDERS`) | Single factory point, easy to add/remove providers |
| Lazy model load in Coqui | App starts fast; model downloads only when needed |
| `asyncio.to_thread` for Coqui | Keeps event loop free during CPU/GPU-bound inference |
| `asyncio.Lock` in Coqui | Prevents local model thrashing under concurrent requests |
| WAV-only output | Simple, no extra encoder deps; validated at provider init |
| Mock providers in core deps | Tests/CI work without heavy installs |
| Format sniffing via magic bytes | Client MIME type never trusted blindly |

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| TTS 502 "not installed" | `pip install ".[coqui]"` (or use `TTS_PROVIDER=mock`) |
| TTS 502 "model could not be loaded" | Bad `TTS_MODEL` name or failed download — check internet on first run |
| TTS 502 "espeak-ng not found" | Dockerfile installs it; on host: `apt-get install espeak-ng` / `brew install espeak-ng` |
| MCI error 277 on Windows playback | Fixed in `chat_cli.py` with retry/backoff |
| STT 401 | Set `STT_API_KEY` (openai) or `GOOGLE_API_KEY` (google) |
| STT 404 (Google) | `STT_MODEL` not audio-capable — use `gemini-3.1-flash-lite` |
| Audio upload 415 | Unsupported format — ensure WAV/OGG/MP3/WebM/MP4 |

---

## Knowledge Transfer Checklist for Another AI

- [ ] Understand `STTProvider` / `TTSProvider` interfaces in `base.py`
- [ ] Know how registries work (`stt.py`, `tts.py`)
- [ ] Know where provider implementations live (`providers/`)
- [ ] Understand configuration via `Settings` + `.env`
- [ ] Know the two HTTP endpoints and their validation
- [ ] Understand error hierarchy in `exceptions.py`
- [ ] Know how to add a new provider (3 steps)
- [ ] Know test strategy: mocks + `httpx.MockTransport` + `sys.modules` injection
- [ ] Know Docker includes `espeak-ng` and Coqui deps
- [ ] Know Coqui lifecycle: lazy load → cache forever → lock-serialized inference
- [ ] Know default providers: STT=mock, TTS=coqui