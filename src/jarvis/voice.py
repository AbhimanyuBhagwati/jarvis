"""Push-to-talk voice: mic → Whisper (MLX) → agent → Kokoro TTS.

Everything runs on-device: mlx-whisper uses the GPU via MLX, Kokoro is a
small ONNX model. Models load lazily on first use — `jarvis` stays fast to
start when you only want text. Wake-word activation can layer on later;
push-to-talk keeps v1 dependable.
"""

from __future__ import annotations

from pathlib import Path

from .config import Config

KOKORO_FILES = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}
SAMPLE_RATE = 16000


class VoiceIO:
    def __init__(self, config: Config):
        self.config = config
        self.models_dir = Path(config.data_dir).expanduser() / "models"
        self._tts = None

    def _ensure_kokoro(self):
        if self._tts is not None:
            return self._tts
        self.models_dir.mkdir(parents=True, exist_ok=True)
        for name, url in KOKORO_FILES.items():
            if not (self.models_dir / name).exists():
                import urllib.request

                print(f"downloading {name}…", flush=True)
                urllib.request.urlretrieve(url, self.models_dir / name)
        from kokoro_onnx import Kokoro

        self._tts = Kokoro(
            str(self.models_dir / "kokoro-v1.0.onnx"),
            str(self.models_dir / "voices-v1.0.bin"),
        )
        return self._tts

    def listen(self) -> str:
        """Record from the mic until Enter is pressed, then transcribe."""
        import numpy as np
        import sounddevice as sd

        frames: list = []
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=lambda indata, *_: frames.append(indata.copy()),
        )
        with stream:
            input()  # recording until Enter
        if not frames:
            return ""
        audio = np.concatenate(frames)[:, 0]
        return self.transcribe(audio)

    def transcribe(self, audio) -> str:
        import mlx_whisper

        result = mlx_whisper.transcribe(
            audio, path_or_hf_repo=self.config.stt_model, language="en"
        )
        return result["text"].strip()

    def synthesize(self, text: str):
        """Text → (samples, sample_rate). Split out from speak() so tests can
        run the pipeline without an audio device."""
        tts = self._ensure_kokoro()
        return tts.create(text, voice=self.config.tts_voice, speed=1.1, lang="en-us")

    def speak(self, text: str) -> None:
        if not text.strip():
            return
        import sounddevice as sd

        samples, rate = self.synthesize(text)
        sd.play(samples, rate)
        sd.wait()
