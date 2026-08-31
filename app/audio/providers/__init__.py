"""Concrete speech provider implementations.

Importing any module here pulls in that specific provider's dependency (e.g.
the heavy Coqui TTS stack). The rest of the application must only use the
registries in `app.audio.stt` / `app.audio.tts`.
"""