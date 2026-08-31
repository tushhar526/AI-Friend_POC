# Module: `app/audio`

Speech modalities as replaceable providers. Voice is an **input/output
layer** around the existing conversation system — STT produces text that
flows through the normal pipeline (context, memory, personality, LLM), and
TTS converts the pipeline's reply back into audio. There is no separate
"voice brain".

```
Voice Input -> STT -> Text -> Conversation -> Context -> Memory -> LLM -> Text -> TTS -> Voice Output
```

## Public API

- `STTProvider.transcribe(audio: bytes, *, content_type, language) -> STTResult`
  — audio to text. `STTResult` carries `transcript`, optional `language`,
  `duration`, `confidence`.
- `TTSProvider.synthesize(text: str, *, language) -> TTSResult`
  — text to audio. `TTSResult` carries `audio` bytes, `content_type`,
  optional `format`, `duration`.
- `get_stt_provider()` / `get_tts_provider()` — cached singletons (same
  pattern as `get_gateway` / `get_embedder`); unknown providers raise
  `ValueError`.
- `service.transcribe_audio(audio, *, content_type, language)` /
  `service.synthesize_speech(text, *, language)` — the app-level seam:
  validation + provider call + error translation. Provider exceptions never
  escape; callers see `AudioError` subclasses only.
- `validation.validate_audio_upload(data, *, content_type, max_bytes)` —
  empty/size/format checks with magic-byte sniffing (the client MIME type is
  never trusted blindly).

## Providers

| Modality | Provider   | Notes                                                        |
| -------- | ---------- | ------------------------------------------------------------ |
| STT      | `mock`     | Deterministic offline stub (default, `STT_PROVIDER=mock`)     |
| STT      | `openai`   | OpenAI-compatible `POST {STT_BASE_URL}/audio/transcriptions`, multipart, `with_retry`; 401 → `ProviderAuthenticationError` |
| STT      | `google`   | Gemini `:generateContent` with inline audio (uses `STT_MODEL` + `GOOGLE_API_KEY`); 401/403 → `ProviderAuthenticationError` |
| TTS      | `mock`     | Deterministic offline stub                                    |
| TTS      | `coqui`    | Local Coqui neural TTS (`TTS_MODEL`, `TTS_DEVICE`, `TTS_LANGUAGE`, `TTS_SPEAKER`); needs the optional `coqui` extra |
| TTS      | `11labs`   | ElevenLabs cloud TTS (`ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`, `ELEVENLABS_MODEL_ID`); MP3 output; 401 → `ProviderAuthenticationError` |
| TTS      | `kyutai`   | Local Pocket TTS neural TTS (`KYUTAI_MODEL`, `KYUTAI_VOICE`, `KYUTAI_DEVICE`); downloads weights once; WAV 24 kHz output; no API key |

- `CoquiTTSProvider` is the **only** module that imports Coqui (`from TTS.api import
  TTS`). The model is loaded **lazily** on first synthesis (never at app startup, never
  per request) and cached on the provider instance. Load + inference run via
  `asyncio.to_thread` so the event loop is never blocked; an `asyncio.Lock` serializes
  concurrent synthesis so a local CPU/GPU-bound model is not thrashed. The waveform is
  encoded in-memory as 16-bit mono PCM WAV (stdlib `wave`) — no disk I/O, no temp files.
  Device selection (`cpu` / `cuda` / `auto`) never assumes CUDA exists. Language and
  speaker kwargs are passed only when the loaded model actually supports them.
- `GoogleSTTProvider` calls the Gemini REST API via httpx (same conventions
  as `GoogleEmbedder`: `GOOGLE_BASE_URL`, `GOOGLE_API_KEY` as a query key).
  The model is never hardcoded — it comes from `STT_MODEL` (must be a
  Gemini model with audio input support, e.g. `gemini-3.1-flash-lite`), the
  key from `GOOGLE_API_KEY` (shared with the Gemini LLM/embeddings), and
  `STT_MODEL` can be changed at any time without code changes.
- `ElevenLabsTTSProvider` is the **only** module that imports the ElevenLabs
  SDK (`from elevenlabs import ElevenLabs`). It is a cloud provider: audio is
  sent to ElevenLabs and returned as MP3. A missing/invalid `ELEVENLABS_API_KEY`
  maps to `ProviderAuthenticationError` (502). The voice/model come from
  `ELEVENLABS_VOICE_ID` / `ELEVENLABS_MODEL_ID` and can be switched without code
  changes. Output is MP3, so the `TTSResult` carries `content_type="audio/mpeg"`.
- `KyutaiTTSProvider` is the **only** module that imports Pocket TTS
  (`from pocket_tts import TTSModel`). It is fully local (no API key). The model
  is built via `TTSModel.load_model(language=... | config=...)` — `KYUTAI_MODEL`
  is a Pocket TTS **language** name (`english`, `english_2026-04`, `french_24l`,
  `german`, `spanish_24l`, `portuguese`, `italian`) or a path/URL to a YAML
  config, **not** a HuggingFace repo id. Voice is selected with `KYUTAI_VOICE`:
  a predefined voice name (`alba`, `cosette`, `marius`, `anna`, …) or an audio
  file path/URL/WAV bytes for voice cloning. Model load + inference run via
  `asyncio.to_thread` behind an `asyncio.Lock`; the waveform is encoded in-memory
  as 16-bit mono PCM WAV at the model's native 24 kHz. Like Coqui, it loads
  lazily on first synthesis and is cached on the instance.
- Replacement path: implement the interface in `app/audio/providers/`,
  register it in `_STT_PROVIDERS` / `_TTS_PROVIDERS`, flip the `*_PROVIDER`
  setting. The conversation layer only ever calls `transcribe()` /
  `synthesize()`.

## HTTP surface (routes in `app/api/routes/audio.py`)

| Method | Path                        | Request                    | Response                        |
| ------ | --------------------------- | -------------------------- | ------------------------------- |
| POST   | `/api/v1/audio/transcribe`  | multipart `audio` file (+ optional `language`) | JSON transcript |
| POST   | `/api/v1/audio/synthesize`  | JSON `{"text", "language"}` | audio bytes, correct `Content-Type` |

Both endpoints require auth and are rate-limited per user. Uploads are
bounded by `AUDIO_MAX_UPLOAD_BYTES` while reading.

## Exceptions (`exceptions.py`)

`AudioError` (base, HTTP 400) → `EmptyAudioError` (400), `AudioTooLargeError`
(413), `UnsupportedAudioFormatError` (415), `UnsupportedLanguageError` (400),
`SpeechToTextError` (502), `TextToSpeechError` (502),
`ProviderAuthenticationError` (502). The API layer maps these to
`HTTPException`; raw provider stack traces and credentials never reach
clients.

## Configuration

`STT_PROVIDER`, `STT_MODEL`, `STT_BASE_URL`, `STT_API_KEY`, `GOOGLE_API_KEY`
(only for `STT_PROVIDER=google`), `TTS_PROVIDER`, `TTS_MODEL`, `TTS_LANGUAGE`,
`TTS_DEVICE`, `TTS_OUTPUT_FORMAT`, `TTS_SPEAKER`, `AUDIO_MAX_UPLOAD_BYTES`,
`ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`, `ELEVENLABS_MODEL_ID`,
`ELEVENLABS_OUTPUT_FORMAT`, `KYUTAI_MODEL`, `KYUTAI_VOICE`, `KYUTAI_DEVICE`
— see `.env.example`.

Language is an audio-domain concept (`TTS_LANGUAGE`), deliberately
independent from `APP_TIMEZONE`.

## Coqui TTS lifecycle & operations

- Dependency: optional extra `pip install ".[coqui]"` (the maintained
  `coqui-tts` fork; import name stays `TTS`). Heavy — includes torch (~2 GB
  with CPU wheels). The app installs and runs fine without it when
  `TTS_PROVIDER=mock`.
- Model: any model-zoo name via `TTS_MODEL`; downloaded once on first use and
  cached by Coqui, so later runs are offline. Switching models never touches
  code.
- Device: `cpu` (default) | `cuda` | `auto`. GPU is never a requirement;
  CPU-only machines are first-class.
- Latency: the first request pays model load (+ download if not cached);
  afterwards each request is inference-only. CPU VITS inference takes on the
  order of seconds per sentence; concurrent requests queue behind the
  provider's lock rather than degrading the model.

## ElevenLabs TTS lifecycle & operations

- Dependency: `pip install ".[elevenlabs]"` (the `elevenlabs` SDK). Light —
  no torch. The app installs and runs fine without it when `TTS_PROVIDER=mock`.
- Auth: `ELEVENLABS_API_KEY` is required and checked at first synthesis; a
  missing/invalid key surfaces as `ProviderAuthenticationError` (502). Voice
  and model are selected via `ELEVENLABS_VOICE_ID` / `ELEVENLABS_MODEL_ID`.
- Output: MP3 (`audio/mpeg`); the `Content-Type` the endpoint returns changes
  accordingly vs. the WAV providers.
- Latency: network-bound; no local model load. Cloud means audio text leaves
  the infrastructure.

## Kyutai (Pocket TTS) lifecycle & operations

- Dependency: `pocket-tts` (Pocket TTS v3) is a **core** dependency, so
  `pip install .` already installs it (it is also exposed as the optional
  `kyutai` extra). Heavy — includes torch. The app installs and runs fine
  without it when `TTS_PROVIDER=mock`.
- Model: selected with `KYUTAI_MODEL` — a Pocket TTS **language** name
  (`english`, `english_2026-04`, `french_24l`, `german`, `spanish_24l`,
  `portuguese`, `italian`) or a path/URL to a YAML config. There is no
  `from_pretrained` and no HuggingFace *repo* id; weights are downloaded once
  on first use from HuggingFace and cached, so later runs are offline.
  Switching language/model never touches code.
- Voice: `KYUTAI_VOICE` is a predefined voice name (`alba`, `cosette`,
  `marius`, `anna`, `vera`, `jean`, … — see the package's predefined-voice
  list), the stem of a reusable voice file in `KYUTAI_VOICE_REF_DIR`
  (default `data/voice_references/`), or an audio file path/URL/WAV bytes for
  voice cloning (the `voice_reference` parameter). A bad voice name surfaces
  as `TextToSpeechError` (502); a name that matches neither a predefined voice
  nor a stored reference file surfaces as `UnsupportedVoiceError` (400).
  **Reusable cloned voices**: drop audio files into `KYUTAI_VOICE_REF_DIR`
  (one file per voice; the file stem, e.g. `amy.wav` → `amy`, is the voice
  name), or upload one via `POST /api/v1/audio/voices` (multipart `name` +
  `audio`) / the CLI's `/uploadvoice` command. These voice states are cached
  per voice on first use, so repeated use is inference-only.
- **Voice cloning requires gated weights + auth.** Pocket TTS's cloning
  encoder weights live behind a gated HuggingFace repo
  (https://huggingface.co/kyutai/pocket-tts). Predefined voices need no auth,
  but cloning fails with
  "We could not download the weights for the model with voice cloning… unless
  you (1) accept the repo terms and (2) authenticate". To enable cloning, set
  `HF_TOKEN` in `.env` (a read token from
  https://huggingface.co/settings/tokens after accepting the terms), then
  recreate the API container. In Docker the HF cache and `KYUTAI_VOICE_REF_DIR`
  are not persisted by default, so mount volumes for them if you want uploads
  and downloaded weights to survive container restarts.
- Device: `cpu` (default) | `cuda` | `auto`. GPU is never a requirement;
  CPU-only machines are first-class.
- Output: 16-bit mono PCM WAV at the model's native 24 kHz.
- Latency: the first request pays model load (+ download if not cached);
  afterwards each request is inference-only. Concurrent requests queue behind
  the provider's lock rather than degrading the model. To pre-download weights
  without serving a request, run inside the container:
  `python -c "from pocket_tts import TTSModel; TTSModel.load_model(language='english')"`.
  Persist the HuggingFace cache across container recreations by mounting a
  volume for `HF_HOME` (e.g. `hf_cache:/root/.cache/huggingface`).

## Privacy

Audio is user data. Uploads are validated and forwarded only to the
configured provider; nothing is persisted, audio contents and transcripts
are not logged, and generated speech is returned in memory. Cloud providers
mean data may leave the application's infrastructure — `STT_PROVIDER=openai`/
`google` and `TTS_PROVIDER=11labs` are remote, while `mock`, `coqui`, and
`kyutai` run fully locally (Kyutai downloads its weights from HuggingFace
once, then stays offline).

## Testing

Never contacts real speech APIs:

- `tests/test_audio_providers.py` — factory selection, unknown providers,
  missing API key, Coqui with a fake `TTS.api` module injected into
  `sys.modules` (WAV output, lazy single model load, concurrency sharing,
  language/speaker kwargs per model capability, device resolution incl.
  `auto`, dependency/model-load/synthesis failure mapping; a real-model
  integration test lives under the `integration` marker and is excluded from
  the default suite), ElevenLabs against `httpx.MockTransport` (auth, payload
  shape, MP3 output, error mapping), Kyutai with a fake `pocket_tts` module
  injected into `sys.modules` (WAV output, `load_model`/`get_state_for_audio_prompt`/
  `generate_audio` call shapes, lazy single model load, device resolution incl.
  `auto`, voice selection, dependency/model-load/synthesis failure mapping; a
  real-model integration test lives under the `integration` marker), OpenAI STT
  and Google STT against `httpx.MockTransport` (endpoint, auth, payload shape,
  error mapping).
- `tests/test_audio_api.py` — auth, upload validation (empty/size/format),
  MIME sniffing, response `Content-Type`, error translation to 502/413/415.
- `tests/test_audio_flow.py` — integration: fake audio → mocked STT →
  existing `/messages` pipeline (echo LLM) → mocked TTS → audio bytes.

## Extension points

- New STT/TTS providers via the registries (`_STT_PROVIDERS`,
  `_TTS_PROVIDERS`).
- A future voice orchestration endpoint composes
  `transcribe → conversation → synthesize` into one call.
- Streaming audio (chunked TTS) and upload streaming are future work; the
  provider interface already returns bytes, so the boundary is stable.
