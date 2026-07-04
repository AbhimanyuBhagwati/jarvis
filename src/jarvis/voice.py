"""Push-to-talk voice: mic → Whisper (MLX) → agent → Kokoro TTS.

Everything runs on-device: mlx-whisper uses the GPU via MLX, Kokoro is a
small ONNX model. Models load lazily on first use — `jarvis` stays fast to
start when you only want text. Wake-word activation can layer on later;
push-to-talk keeps v1 dependable.
"""

from __future__ import annotations

import queue
import re
import threading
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
        self._wake = None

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

    def _ensure_wake(self):
        if self._wake is not None:
            return self._wake
        import warnings

        warnings.filterwarnings("ignore", message=".*CUDAExecutionProvider.*")
        import openwakeword
        from openwakeword.model import Model

        bundled = (
            Path(openwakeword.__file__).parent
            / "resources/models/hey_jarvis_v0.1.onnx"
        )
        self._wake = Model(wakeword_model_paths=[str(bundled)])
        return self._wake

    def wake_score(self, frame) -> float:
        """Feed one 1280-sample int16 frame; returns the detection score."""
        scores = self._ensure_wake().predict(frame)
        return max(scores.values())

    def wait_for_wake(self, threshold: float = 0.5) -> None:
        """Block until the wake phrase ('hey jarvis') is heard."""
        import sounddevice as sd

        self._ensure_wake().reset()
        with sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=1280
        ) as stream:
            while True:
                data, _ = stream.read(1280)
                if self.wake_score(data[:, 0]) > threshold:
                    return

    def listen_until_silence(self, max_seconds: int = 30) -> str:
        """Record until ~1.2s of silence after speech started, then transcribe."""
        import numpy as np
        import sounddevice as sd

        frames = []
        silence_frames_needed = int(1.2 * SAMPLE_RATE / 1280)
        quiet = 0
        started = False
        with sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=1280
        ) as stream:
            for _ in range(int(max_seconds * SAMPLE_RATE / 1280)):
                data, _ = stream.read(1280)
                frames.append(data.copy())
                rms = float(np.sqrt((data**2).mean()))
                if rms > 0.02:
                    started = True
                    quiet = 0
                elif started:
                    quiet += 1
                    if quiet >= silence_frames_needed:
                        break
        if not started:
            return ""
        return self.transcribe(np.concatenate(frames)[:, 0])


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def speakable(text: str) -> str:
    """Strip markdown down to something worth hearing aloud."""
    text = re.sub(r"```.*?```", " code block omitted. ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "a link", text)
    return re.sub(r"[*_#`>|]", "", text)


class SpeechStreamer:
    """Speaks sentences as they stream in, so audio starts before the model
    finishes generating. feed() text chunks, then finish() (or cancel())."""

    def __init__(self, vio: VoiceIO, player=None):
        self.vio = vio
        self.player = player or self._play
        self.buf = ""
        self.q: queue.Queue[str | None] = queue.Queue()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _play(self, sentence: str) -> None:
        import sounddevice as sd

        samples, rate = self.vio.synthesize(sentence)
        sd.play(samples, rate)
        sd.wait()

    def _worker(self) -> None:
        while True:
            sentence = self.q.get()
            if sentence is None:
                return
            try:
                self.player(sentence)
            except Exception:
                pass  # a bad sentence shouldn't kill the rest of the reply

    def feed(self, chunk: str) -> None:
        self.buf += chunk
        parts = _SENTENCE_RE.split(self.buf)
        for complete in parts[:-1]:
            sentence = speakable(complete).strip()
            if sentence:
                self.q.put(sentence)
        self.buf = parts[-1]

    def finish(self) -> None:
        tail = speakable(self.buf).strip()
        if tail:
            self.q.put(tail)
        self.buf = ""
        self.q.put(None)
        self.thread.join()

    def cancel(self) -> None:
        with self.q.mutex:
            self.q.queue.clear()
        self.buf = ""
        self.q.put(None)
        self.thread.join()
