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
| TTS      | `gtts`     | gTTS (Google Translate TTS, no key, needs internet)           |

- `GTTSProvider` is the **only** module that imports gTTS. Its synchronous
  call runs via `asyncio.to_thread` (event loop never blocked) and writes
  into an in-memory `BytesIO` — no disk I/O, no temp files.
- `GoogleSTTProvider` calls the Gemini REST API via httpx (same conventions
  as `GoogleEmbedder`: `GOOGLE_BASE_URL`, `GOOGLE_API_KEY` as a query key).
  The model is never hardcoded — it comes from `STT_MODEL` (must be a
  Gemini model with audio input support, e.g. `gemini-3.1-flash-lite`), the
  key from `GOOGLE_API_KEY` (shared with the Gemini LLM/embeddings), and
  `STT_MODEL` can be changed at any time without code changes.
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
(only for `STT_PROVIDER=google`), `TTS_PROVIDER`, `TTS_LANGUAGE`,
`AUDIO_MAX_UPLOAD_BYTES` — see `.env.example`.

Language is an audio-domain concept (`TTS_LANGUAGE`), deliberately
independent from `APP_TIMEZONE`.

## Privacy

Audio is user data. Uploads are validated and forwarded only to the
configured provider; nothing is persisted, audio contents and transcripts
are not logged, and generated speech is returned in memory. Cloud providers
(gTTS/STT) mean data may leave the application's infrastructure — the mock
providers keep everything local.

## Testing

Never contacts real speech APIs:

- `tests/test_audio_providers.py` — factory selection, unknown providers,
  missing API key, gTTS with the gTTS call monkeypatched (including
  language/failure mapping), OpenAI STT and Google STT against
  `httpx.MockTransport` (endpoint, auth, payload shape, error mapping).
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
