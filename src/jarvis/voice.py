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

    def warmup(self) -> None:
        """Load STT and TTS weights up front — the Whisper load alone is
        ~15s, and it must not land on the user's first utterance."""
        import numpy as np

        self.transcribe(np.zeros(3200, dtype=np.float32))
        self._ensure_kokoro()

    def listen(
        self,
        stop: str = "enter",
        on_partial=None,
        start_timeout: float | None = None,
        on_speech_start=None,
    ) -> str:
        """Record and transcribe. stop='enter' records until Enter is
        pressed; stop='silence' stops ~0.9s after speech ends, using
        thresholds calibrated to the live ambient noise floor (fixed
        thresholds either never trigger in noisy rooms or never start with
        quiet mics). on_partial receives rolling transcriptions; on
        speech_start fires once when voice is first detected so the UI can
        show it. start_timeout gives up (returns "") if speech hasn't begun
        within that many seconds. Utterances cap at 25s and transcribe
        whatever was captured rather than discarding it."""
        import numpy as np
        import sounddevice as sd

        frames: list = []
        done = threading.Event()
        if stop == "enter":
            threading.Thread(target=lambda: (input(), done.set()), daemon=True).start()

        transcriber = threading.Lock()

        def run_partial(snapshot) -> None:
            if not transcriber.acquire(blocking=False):
                return  # previous partial still running; skip this tick
            try:
                text = self.transcribe(snapshot)
                if text and not done.is_set() and on_partial:
                    on_partial(text)
            finally:
                transcriber.release()

        partial_every = int(1.5 * SAMPLE_RATE / 1280)
        silence_needed = int(0.9 * SAMPLE_RATE / 1280)
        start_limit = int(start_timeout * SAMPLE_RATE / 1280) if start_timeout else None
        max_utterance = int(25 * SAMPLE_RATE / 1280)
        quiet = 0
        started = False
        started_at = 0
        floor: float | None = None
        last_partial = 0
        with sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=1280
        ) as stream:
            for i in range(int(60 * SAMPLE_RATE / 1280)):
                data, _ = stream.read(1280)
                frames.append(data.copy())
                if stop == "enter" and done.is_set():
                    break
                if stop == "silence":
                    rms = float(np.sqrt((data**2).mean()))
                    # decaying-min noise floor: adapts up slowly, down instantly
                    floor = rms if floor is None else min(floor * 1.005, max(rms, 1e-4))
                    speech_thr = max(4.0 * floor, 0.012)
                    quiet_thr = max(2.5 * floor, 0.008)
                    if rms > speech_thr:
                        if not started:
                            started_at = i
                            if on_speech_start:
                                on_speech_start()
                        started = True
                        quiet = 0
                    elif started:
                        if rms < quiet_thr:
                            quiet += 1
                            if quiet >= silence_needed:
                                break
                        else:
                            quiet = 0
                    elif start_limit and i >= start_limit:
                        break  # window expired with no speech
                    if started and i - started_at >= max_utterance:
                        break  # cap: transcribe what we have
                if (
                    on_partial
                    and (started or stop == "enter")
                    and i - last_partial >= partial_every
                ):
                    last_partial = i
                    snapshot = np.concatenate(frames)[:, 0]
                    threading.Thread(
                        target=run_partial, args=(snapshot,), daemon=True
                    ).start()
        done.set()
        if not frames or (stop == "silence" and not started):
            return ""
        with transcriber:  # never run final + partial inference concurrently
            text = self.transcribe(np.concatenate(frames)[:, 0])
        return text if _plausible_speech(text) else ""

    def transcribe(self, audio) -> str:
        import os

        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        import mlx_whisper

        result = mlx_whisper.transcribe(
            audio, path_or_hf_repo=self.config.stt_model, language="en"
        )
        return result["text"].strip()

    def synthesize(self, text: str):
        """Text → (samples, sample_rate). Split out from speak() so tests can
        run the pipeline without an audio device."""
        tts = self._ensure_kokoro()
        return tts.create(
            text, voice=self.config.tts_voice, speed=self.config.tts_speed, lang="en-us"
        )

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

def _plausible_speech(text: str) -> bool:
    """Reject Whisper hallucinations from music/noise: long runs of repeated
    tokens ('G G G G…') or near-zero vocabulary variety."""
    words = text.split()
    if not words:
        return False
    if len(words) > 6:
        if len(set(words)) / len(words) < 0.3:
            return False
        if sum(1 for w in words if len(w) <= 2) / len(words) > 0.8:
            return False
    return True


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def speakable(text: str) -> str:
    """Strip markdown down to something worth hearing aloud."""
    text = re.sub(r"```.*?```", " code block omitted. ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "a link", text)
    return re.sub(r"[*_#`>|]", "", text)


class SpeechStreamer:
    """Speaks sentences as they stream in, so audio starts before the model
    finishes generating. feed() text chunks, then finish() (or cancel()).

    Barge-in: with monitor_mic=True the mic stays open for the streamer's
    lifetime; sustained voice energy (well above ambient) stops playback,
    drains the queue, sets .interrupted, and fires cancel_event so the LLM
    turn aborts too. AirPods isolate best; on open speakers the threshold
    is deliberately high to avoid triggering on Jarvis's own voice."""

    def __init__(self, vio: VoiceIO, player=None, monitor_mic=False, cancel_event=None):
        self.vio = vio
        self.player = player or self._play
        self.buf = ""
        self.q: queue.Queue[str | None] = queue.Queue()
        self.interrupted = threading.Event()
        self.cancel_event = cancel_event
        self._closing = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        self._monitor = None
        if monitor_mic:
            self._monitor = threading.Thread(target=self._watch_mic, daemon=True)
            self._monitor.start()

    def _watch_mic(self) -> None:
        import numpy as np
        import sounddevice as sd

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=1280
            ) as stream:
                ambient: list[float] = []
                loud_streak = 0
                while not self._closing.is_set():
                    data, _ = stream.read(1280)
                    rms = float(np.sqrt((data**2).mean()))
                    if len(ambient) < 10:
                        ambient.append(rms)
                        continue
                    threshold = max(4 * (sum(ambient) / len(ambient)), 0.035)
                    loud_streak = loud_streak + 1 if rms > threshold else 0
                    if loud_streak >= 4:  # ~0.3s of sustained voice
                        self.interrupted.set()
                        if self.cancel_event is not None:
                            self.cancel_event.set()
                        with self.q.mutex:
                            self.q.queue.clear()
                        sd.stop()
                        return
        except Exception:
            pass  # no mic available — barge-in simply inactive

    def _stop_monitor(self) -> None:
        self._closing.set()
        if self._monitor is not None:
            self._monitor.join(timeout=2)
            self._monitor = None

    def _play(self, sentence: str) -> None:
        import sounddevice as sd

        samples, rate = self.vio.synthesize(sentence)
        sd.play(samples, rate)
        sd.wait()

    def _worker(self) -> None:
        import sys

        while True:
            sentence = self.q.get()
            if sentence is None:
                return
            if self.interrupted.is_set():
                continue  # drain silently after a barge-in
            try:
                self.player(sentence)
            except Exception as e:
                # keep speaking the rest, but never fail silently
                print(f"\n(tts error: {e})", file=sys.stderr, flush=True)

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
        if tail and not self.interrupted.is_set():
            self.q.put(tail)
        self.buf = ""
        self.q.put(None)
        self.thread.join()
        self._stop_monitor()

    def cancel(self) -> None:
        with self.q.mutex:
            self.q.queue.clear()
        self.buf = ""
        self.q.put(None)
        self.thread.join()
        self._stop_monitor()
