"""Concrete speech provider implementations.

Importing any module here pulls in that specific provider's dependency (e.g.
gTTS). The rest of the application must only use the registries in
`app.audio.stt` / `app.audio.tts`.
"""