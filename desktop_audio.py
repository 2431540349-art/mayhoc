"""Bounded microphone capture and non-blocking playback; no Tk calls here."""
import threading
import time
import tempfile
from pathlib import Path
import numpy as np


class AudioController:
    def __init__(self, backend=None, max_seconds=120, native_player=None):
        self.backend_error = ""
        if backend is None:
            try:
                import sounddevice as backend
            except (ImportError, OSError) as error:
                self.backend_error = str(error)
        if native_player is None:
            try:
                import winsound as native_player
            except ImportError:
                pass
        self.backend = backend
        self.native_player = native_player
        if backend is None and native_player is None:
            raise RuntimeError("Cài sounddevice: python -m pip install sounddevice")
        self.output_device = "windows" if native_player else None
        self._native_until = 0.0
        self._native_file = None
        self.last_playback_seconds = 0.0
        self.max_seconds = max_seconds
        self.stream = None
        self.chunks = []
        self.frames = 0
        self.sample_rate = 16000
        self.finished = threading.Event()
        self.lock = threading.Lock()
        self.warning = ""

    def start_recording(self):
        self.stop_playback()
        if self.stream is not None:
            raise RuntimeError("Microphone đang thu.")
        if self.backend is None:
            raise RuntimeError("Thu âm cần sounddevice. Chạy: python -m pip install sounddevice, rồi mở lại app.")
        info = self.backend.query_devices(kind="input")
        self.sample_rate = int(info["default_samplerate"])
        self.chunks = []
        self.frames = 0
        self.warning = ""
        self.finished.clear()
        limit = int(self.max_seconds * self.sample_rate)

        def callback(indata, frames, time_info, status):
            if status:
                self.warning = str(status)
            with self.lock:
                count = min(frames, limit - self.frames)
                if count > 0:
                    self.chunks.append(indata[:count, 0].copy())
                    self.frames += count
                reached_limit = self.frames >= limit
            if reached_limit:
                self.finished.set()
                raise self.backend.CallbackStop()

        try:
            self.stream = self.backend.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32", callback=callback,
                finished_callback=self.finished.set)
            self.stream.start()
        except Exception:
            if self.stream is not None:
                self.stream.close()
            self.stream = None
            raise

    def stop_recording(self):
        stream, self.stream = self.stream, None
        try:
            if stream is not None:
                stream.stop()
        finally:
            if stream is not None:
                stream.close()
        with self.lock:
            audio = np.concatenate(self.chunks) if self.chunks else np.empty(0, dtype=np.float32)
            self.chunks = []
        self.finished.set()
        return audio, self.sample_rate

    @property
    def recorded_seconds(self):
        return self.frames / self.sample_rate

    @property
    def can_record(self):
        return self.backend is not None

    def output_choices(self):
        choices = {}
        if self.native_player:
            choices["Windows · loa/tai nghe mặc định"] = "windows"
        if self.backend:
            choices["Sounddevice · đầu ra mặc định"] = None
            try:
                hosts = self.backend.query_hostapis()
                for index, info in enumerate(self.backend.query_devices()):
                    if info["max_output_channels"] > 0:
                        host = hosts[info['hostapi']]['name']
                        choices[f"{index} · {info['name']} ({host})"] = index
            except Exception:
                pass
        return choices

    def play(self, audio, sample_rate):
        if self.stream is not None:
            raise RuntimeError("Dừng thu âm trước khi phát lại.")
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError("Không có âm thanh hợp lệ để phát.")
        self.stop_playback()
        self.last_playback_seconds = len(audio) / sample_rate
        if self.output_device == "windows" and self.native_player:
            # PlaySound cannot play in-memory WAV asynchronously. Keep a closed
            # PCM16 WAV file alive until playback stops (also avoids Windows locks).
            import soundfile as sf
            with tempfile.NamedTemporaryFile(suffix=".wav", prefix="aasist_", delete=False) as handle:
                self._native_file = Path(handle.name)
            try:
                sf.write(str(self._native_file), audio, sample_rate, subtype="PCM_16")
                flags = self.native_player.SND_FILENAME | self.native_player.SND_ASYNC | self.native_player.SND_NODEFAULT
                self.native_player.PlaySound(str(self._native_file), flags)
                self._native_until = time.monotonic() + self.last_playback_seconds
                return
            except Exception:
                self.stop_playback()
                raise
        if self.backend is None:
            raise RuntimeError("Không có bộ phát âm thanh. Hãy cài sounddevice hoặc chọn Windows.")
        import librosa
        info = (self.backend.query_devices(kind="output") if self.output_device is None
                else self.backend.query_devices(self.output_device, "output"))
        output_rate = int(info["default_samplerate"])
        if sample_rate != output_rate:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=output_rate)
        kwargs = {"samplerate": output_rate, "blocking": False}
        if self.output_device is not None:
            kwargs["device"] = self.output_device
        self.backend.play(audio, **kwargs)

    def stop_playback(self):
        if self._native_file is not None:
            self.native_player.PlaySound(None, 0)
            try:
                self._native_file.unlink(missing_ok=True)
            except OSError:
                pass
            self._native_file = None
        self._native_until = 0.0
        if self.backend:
            self.backend.stop()

    def playback_active(self):
        if self._native_file is not None:
            return time.monotonic() < self._native_until
        if not self.backend:
            return False
        try:
            return bool(self.backend.get_stream().active)
        except RuntimeError:
            return False

    def close(self):
        self.stop_playback()
        if self.stream is not None:
            self.stop_recording()
