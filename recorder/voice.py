"""Foreground-gated microphone. Timing is relative to the game's observation clock."""
from collections import deque
import time
import wave


def list_mics():
    import sounddevice as sd
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"]:
            print(i, d["name"], sd.query_hostapis(d["hostapi"])["name"])


class Microphone:
    def __init__(self, path, in_focus, device=None):
        self.path, self.in_focus, self.device = path, in_focus, device
        self.blocks = deque()
        self.epoch = None
        self.lost_focus = False
        self.overflows = 0
        self.samples = 0

    def __enter__(self):
        import sounddevice as sd
        info = sd.query_devices(self.device, "input")
        self.rate = int(info["default_samplerate"])
        print("麦克风", info["name"], self.rate, "Hz", flush=True)
        self.wav = wave.open(str(self.path), "wb")
        self.wav.setparams((1, 2, self.rate, 0, "NONE", "not compressed"))
        try:
            self.stream = sd.RawInputStream(device=self.device, samplerate=self.rate, channels=1,
                                            dtype="int16", callback=self.receive)
            try:
                self.stream.start()
            except BaseException:
                self.stream.close()
                raise
        except BaseException:
            self.wav.close()
            raise
        return self

    def receive(self, data, frames, timing, status):
        now = time.perf_counter_ns()
        epoch = self.epoch
        if epoch is None or self.lost_focus:
            return
        if not self.in_focus():
            self.lost_focus = True
            return
        delay = timing.currentTime - timing.inputBufferAdcTime
        if not 0 < delay < 2:
            delay = frames / self.rate
        offset = round(((now - epoch) / 1e9 - delay) * self.rate)
        if status.input_overflow:
            self.overflows += 1
        self.blocks.append((offset, bytes(data)))

    def flush(self):
        while self.blocks:
            offset, block = self.blocks.popleft()
            gap = offset - self.wav.tell()
            # Absorb small callback timing fluctuations. Keep the timeline through gaps.
            if self.wav.tell() == 0 or abs(gap) > self.rate // 20:
                if gap > 0:
                    self.wav.writeframesraw(b"\0\0" * gap)
                elif gap < 0:
                    block = block[-2 * gap:]
            if block:
                self.wav.writeframesraw(block)
                self.samples += len(block) // 2

    def __exit__(self, exc_type, *_):
        self.epoch = None
        try:
            self.stream.close()
            self.flush()
        finally:
            self.wav.close()
        if self.overflows:
            print(f"麦克风发生 {self.overflows} 次缓冲区溢出，请检查语音对齐。")
        if not self.samples and exc_type is None:
            raise RuntimeError("未收到麦克风数据。请用 --list-mics 检查设备，已有键鼠记录已保留。")
