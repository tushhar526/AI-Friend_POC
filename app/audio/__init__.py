"""Audio domain: speech-to-text and text-to-speech modalities.

Voice is an input/output layer around the existing conversation system:
STT produces text that flows through the normal pipeline, and TTS converts
the pipeline's text reply back into audio. Neither the conversation layer
nor the API layer know anything about concrete providers (Coqui, ...).
"""