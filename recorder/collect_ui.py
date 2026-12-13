"""Record foreground Delta Force navigation and inventory demonstrations."""
import argparse
import base64
import ctypes as c
from ctypes import wintypes as w
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import win32api
import win32con
import win32gui
from windows_capture import WindowsCapture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "client"))
from lumine2_client.model.action_protocol import OBS_FPS, NUM_CHUNK, parse_output
from lumine2_client.model.inference import process_frame, set_target_frame_size
from voice import Microphone, list_mics

STEP = 1_000_000_000 // OBS_FPS
NS_MS = 1_000_000
BUTTONS = ((1, "LB"), (4, "RB"), (16, "MB"))
WM_INPUT = 0x00FF
# Fixed gameplay controls only. Never record text or a keyboard event stream.
CONTROLS = {
    **{key: ord(key) for key in "WASDFEMCZ"},
    "Shift": win32con.VK_LSHIFT, "Ctrl": win32con.VK_LCONTROL, "Alt": win32con.VK_LMENU,
    "RShift": win32con.VK_RSHIFT, "RCtrl": win32con.VK_RCONTROL, "RAlt": win32con.VK_RMENU,
    "Space": win32con.VK_SPACE, "Tab": win32con.VK_TAB, "Esc": win32con.VK_ESCAPE,
}


def held(vk):
    return bool(win32api.GetAsyncKeyState(vk) & 0x8000)


class GameControls:
    """Reduce foreground control states directly into six action slots per step."""
    def __init__(self, target):
        self.target = target
        self.previous = frozenset()

    def sample(self, slots, offset):
        if win32gui.GetForegroundWindow() != self.target:
            return "游戏失去焦点，停止采集"
        if held(win32con.VK_F10) or held(win32con.VK_RETURN):
            return "按下 F10 或 Enter，停止采集"
        active = frozenset(name for name, vk in CONTROLS.items() if held(vk))
        if win32gui.GetForegroundWindow() != self.target or (
                "Tab" in active and active.intersection(("Alt", "RAlt"))):
            return "游戏切换窗口，停止采集"
        i = offset * NUM_CHUNK // STEP
        # Match mouse semantics: final state plus taps that began inside this slot.
        if slots[i] is None:
            slots[i] = set()
            if i and slots[i - 1] is not None:
                slots[i - 1].update(self.previous)
        slots[i].update(active - self.previous)
        self.previous = active

    def finish(self, slots):
        if any(slot is None for slot in slots):
            return None
        slots[-1].update(self.previous)
        return [[key for key in CONTROLS if key in slot] for slot in slots]


class Device(c.Structure):
    _fields_ = [("page", w.USHORT), ("usage", w.USHORT), ("flags", w.DWORD), ("window", w.HWND)]


class Header(c.Structure):
    _fields_ = [("kind", w.DWORD), ("size", w.DWORD), ("device", w.HANDLE), ("param", w.WPARAM)]


class Mouse(c.Structure):
    _fields_ = [("flags", w.USHORT), ("padding", w.USHORT), ("buttons", w.USHORT),
                ("wheel", c.c_short), ("raw", w.ULONG), ("dx", w.LONG), ("dy", w.LONG),
                ("extra", w.ULONG)]


class Packet(c.Structure):
    _fields_ = [("header", Header), ("mouse", Mouse)]


class MouseReader:
    """Receive only raw mouse events. Never request a keyboard device."""
    def __init__(self, target):
        self.target = target
        self.events = deque()
        self.error = None
        self.api = c.WinDLL("user32", use_last_error=True)
        self.api.GetRawInputData.argtypes = [w.HANDLE, w.UINT, c.c_void_p, c.POINTER(w.UINT), w.UINT]
        self.api.GetRawInputData.restype = w.UINT
        self.api.RegisterRawInputDevices.argtypes = [c.POINTER(Device), w.UINT, w.UINT]
        self.api.RegisterRawInputDevices.restype = w.BOOL
        wc = win32gui.WNDCLASS()
        wc.hInstance = win32api.GetModuleHandle(None)
        wc.lpszClassName = "LumineInventoryDemo"
        wc.lpfnWndProc = {WM_INPUT: self.on_mouse}
        self.wc = wc
        atom = win32gui.RegisterClass(wc)
        self.hwnd = win32gui.CreateWindow(atom, "", 0, 0, 0, 0, 0, -3, 0, wc.hInstance, None)
        try:
            self.register(0x100, self.hwnd)  # RIDEV_INPUTSINK, game owns focus
        except Exception:
            win32gui.DestroyWindow(self.hwnd)
            win32gui.UnregisterClass(wc.lpszClassName, wc.hInstance)
            raise

    def register(self, flags, hwnd):
        device = Device(1, 2, flags, hwnd)
        if not self.api.RegisterRawInputDevices(c.byref(device), 1, c.sizeof(device)):
            raise c.WinError(c.get_last_error())

    def close(self):
        try:
            self.register(1, None)  # RIDEV_REMOVE
        finally:
            win32gui.DestroyWindow(self.hwnd)
            win32gui.UnregisterClass(self.wc.lpszClassName, self.wc.hInstance)

    def on_mouse(self, hwnd, message, wp, lp):
        if win32gui.GetForegroundWindow() != self.target:
            self.error = "游戏失去焦点，停止采集"
            return 0
        stamp = time.perf_counter_ns()
        packet = Packet()
        size = w.UINT(c.sizeof(packet))
        n = self.api.GetRawInputData(lp, 0x10000003, c.byref(packet), c.byref(size), c.sizeof(Header))
        if n != c.sizeof(packet) or packet.header.kind != 0:
            self.error = "鼠标事件读取失败"
            return 0
        m = packet.mouse
        if m.flags & 1:
            self.error = "设备发送绝对坐标，请换用普通相对移动鼠标"
            return 0
        self.events.append((stamp, m.dx, m.dy, m.buttons, m.wheel if m.buttons & 0x400 else 0))
        return 0


class Actions:
    def __init__(self):
        self.down = set()
        self.remainder = 0

    def consume(self, events, start, key_slots=None):
        dx = dy = 0
        chunks, timeline = [], []
        for i in range(NUM_CHUNK):
            pressed = set()
            while events and (events[0][0] - start) * NUM_CHUNK < STEP * (i + 1):
                stamp, x, y, flags, wheel = events.popleft()
                if stamp < start:
                    raise ValueError("鼠标事件时间错序")
                dx += x
                dy += y
                self.remainder += wheel
                for bit, name in BUTTONS:
                    if flags & bit:
                        self.down.add(name)
                        pressed.add(name)
                    if flags & (bit << 1):
                        self.down.discard(name)
                timeline.append([(stamp - start) // 1000, x, y, flags, wheel])
            # Keep even a short click that starts and ends inside one slice.
            names = [name for _, name in BUTTONS if name in self.down | pressed]
            if key_slots is not None:
                names.extend(key_slots[i])
            chunks.append("".join(" " + name for name in names))
        ticks = int(self.remainder / 120)
        self.remainder -= ticks * 120
        label = f"<|action_start|>{dx} {dy} {ticks}"
        label += "".join("<|action_sep|>" + keys for keys in chunks) + "<|action_end|>"
        parse_output(label)
        return label, timeline


def save(directory, log, row, image):
    jpeg = base64.b64decode(process_frame(image))
    (directory / row["image"]).write_bytes(jpeg)
    log.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.flush()


def collect(target, seconds, task, directory, *, keyboard=True, voice=False, mic=None):
    frames = deque(maxlen=2)
    def frame_before(boundary):
        return next((f for f in reversed(tuple(frames)) if f[0] <= boundary), None)

    cap = WindowsCapture(cursor_capture=True, window_hwnd=target)
    @cap.event
    def on_frame_arrived(frame, capture_control):
        stamp = time.perf_counter_ns()
        if win32gui.GetForegroundWindow() == target and (not frames or stamp - frames[-1][0] >= 16 * NS_MS):
            frames.append((stamp, frame.frame_buffer.copy()))

    @cap.event
    def on_closed():
        pass

    state = Actions()
    controls = GameControls(target) if keyboard else None
    control = cap.start_free_threaded()
    reader = None
    try:
        deadline = time.perf_counter() + 6
        while not frames:
            if time.perf_counter() > deadline or win32gui.GetForegroundWindow() != target:
                raise RuntimeError("未收到游戏窗口画面或焦点已切换，请检查窗口是否允许录制")
            time.sleep(.01)
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "frames").mkdir()
        futures = deque()
        audio = Microphone(directory / "voice.wav", lambda: win32gui.GetForegroundWindow() == target,
                           mic) if voice else nullcontext()
        if win32gui.GetForegroundWindow() != target:
            raise RuntimeError("游戏失去焦点，未开始采集")
        with (directory / "samples.jsonl").open("x", encoding="utf-8") as log, ThreadPoolExecutor(1) as writer, audio as recording:
            if win32gui.GetForegroundWindow() != target:
                raise RuntimeError("游戏失去焦点，未开始采集")
            if any(held(vk) for vk in (1, 2, 4)):
                raise RuntimeError("开始时请松开鼠标按键")
            reader = MouseReader(target)
            print("键鼠录制中，F10、Enter 或切换窗口即停。" if controls else "鼠标录制中，切换窗口即停。",
                  directory, flush=True)
            epoch = time.perf_counter_ns()
            if recording:
                recording.epoch = epoch
            frame = frame_before(epoch)
            saved = 0
            for index in range(seconds * OBS_FPS):
                start = epoch + index * STEP
                end = start + STEP
                slots = [None] * NUM_CHUNK
                while True:
                    win32gui.PumpWaitingMessages()
                    now = time.perf_counter_ns()
                    reason = reader.error
                    if win32gui.GetForegroundWindow() != target or control.is_finished():
                        reason = "游戏已关闭或失去焦点，停止采集"
                    if recording and recording.lost_focus:
                        reason = "麦克风检测到游戏失去焦点，停止采集"
                    if not reason and controls and now < end:
                        reason = controls.sample(slots, now - start)
                    if reason:
                        if recording:
                            recording.epoch = None
                        print(reason)
                        for future in futures:
                            future.result()
                        return saved
                    if now >= end:
                        break
                    time.sleep(.001)
                next_frame = frame_before(end)
                if recording:
                    if not recording.stream.active:
                        raise RuntimeError("麦克风录制中断，请检查输入设备。")
                    recording.flush()
                key_slots = controls.finish(slots) if controls else None
                label, timeline = state.consume(reader.events, start, key_slots)
                age = (start - frame[0]) / NS_MS if frame else float("inf")
                if 0 <= age <= 65 and now - end < 15 * NS_MS and (not controls or key_slots is not None):
                    row = dict(episode=directory.name, step=index, t_ms=index * STEP // NS_MS,
                               image=f"frames/{index:06d}.jpg", instruction=task,
                               frame_age_ms=round(age, 2), source_hw=list(frame[1].shape[:2]),
                               raw_output=label, mouse_events=timeline, keyboard_slices=key_slots)
                    futures.append(writer.submit(save, directory, log, row, frame[1]))
                    saved += 1
                frame = next_frame
                while futures and futures[0].done():
                    futures.popleft().result()
                if len(futures) > 10:
                    raise RuntimeError("磁盘写入过慢，请使用本地 SSD")
                if index % 25 == 24:
                    print(f"已采集 {saved}/{index + 1} 条", flush=True)
            if recording:
                recording.epoch = None
            for future in futures:
                future.result()
            return saved
    finally:
        try:
            if reader is not None:
                reader.close()
        finally:
            control.stop()


def main():
    parser = argparse.ArgumentParser(description="烽火地带跑图、搜集物资、整理背包键鼠示范采集")
    parser.add_argument("--seconds", type=int, default=30, choices=range(1, 7201), metavar="1..7200")
    parser.add_argument("--mouse-only", action="store_true", help="仅录制鼠标，不采样键盘")
    parser.add_argument("--voice", action="store_true", help="录制麦克风，结束后本地转写并生成视觉候选标注")
    parser.add_argument("--mic", type=int, help="指定麦克风编号，默认使用系统输入设备")
    parser.add_argument("--list-mics", action="store_true", help="只列出输入设备")
    parser.add_argument("--record-only", action="store_true", help="本次仅保存数据，稍后手动标注")
    parser.add_argument("--review", action="store_true", help="自动标注后打开审核窗口")
    parser.add_argument("--task", default="在地图中移动，搜集普通物资并整理背包")
    args = parser.parse_args()
    if args.list_mics:
        list_mics()
        return
    if args.mic is not None and not args.voice:
        parser.error("--mic 需与 --voice 同时使用")
    if args.review and (not args.voice or args.record_only):
        parser.error("--review 需要 --voice 且不能与 --record-only 同时使用")
    if args.voice:
        print("本次会录制麦克风并保存 voice.wav，请避免录入他人语音或私人信息。")
    set_target_frame_size("1280x720")
    if not args.mouse_only:
        print("采样游戏键", " ".join(CONTROLS), "。F10 或 Enter 停止，请勿在采集期间输入文字。")
    print("请在 8 秒内切换到《三角洲行动》游戏窗口，松开鼠标按键。", flush=True)
    time.sleep(8)
    target = win32gui.GetForegroundWindow()
    title = win32gui.GetWindowText(target).lower() if target else ""
    if not any(token in title for token in ("三角洲", "delta force", "deltaforce")):
        raise SystemExit("当前窗口标题不匹配《三角洲行动》，未开始采集。")
    if win32gui.GetClassName(target).startswith(("Chrome_", "Mozilla", "Console", "CASCADIA")):
        raise SystemExit("不采集浏览器或终端，请切换至游戏窗口。")
    directory = ROOT / "datasets" / "delta_ui" / datetime.now().strftime("%Y%m%d_%H%M%S")
    count = collect(target, args.seconds, args.task, directory, keyboard=not args.mouse_only,
                    voice=args.voice, mic=args.mic)
    print(f"完成，{count} 条。请先检查截图和动作，再选择是否上传。")
    if args.voice and count and not args.record_only:
        from annotate import annotate
        candidates = annotate(directory)
        if args.review and candidates:
            from review_decisions import review
            review(directory)


if __name__ == "__main__":
    main()
