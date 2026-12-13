"""Synthetic tests only. No desktop capture, actual input, or network access."""
import json
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
from collections import deque
from pathlib import Path
import cv2
import numpy as np
import collect_ui as ui
from review_ui import review

sys.path.insert(0, str(ui.ROOT / "server"))
from sash.protocol.action_validation import parse_output as server_parse


class DemonstrationTests(unittest.TestCase):
    def test_running_then_interaction_and_inventory(self):
        controls = ui.GameControls(99)
        active = set()
        def sample(slots, ms, *keys):
            active.clear()
            active.update(ui.CONTROLS[key] for key in keys)
            self.assertIsNone(controls.sample(slots, ms * ui.NS_MS))
        with patch.object(ui.win32gui, "GetForegroundWindow", return_value=99), \
                patch.object(ui, "held", side_effect=lambda vk: vk in active):
            slots = [None] * 6
            for ms in (0, 34, 67, 100, 134, 167):
                sample(slots, ms, "W", "Shift")
            run = controls.finish(slots)
            self.assertEqual(run, [["W", "Shift"]] * 6)
            slots = [None] * 6
            sample(slots, 0, "W", "Shift")
            sample(slots, 34, "W")
            sample(slots, 67)
            sample(slots, 80, "F")
            sample(slots, 84)
            sample(slots, 100)
            sample(slots, 134, "Tab")
            sample(slots, 140, "Tab")
            sample(slots, 167, "Ctrl")
            result = controls.finish(slots)
            self.assertEqual(result, [["W", "Shift"], ["W"], ["F"], [], ["Tab"], ["Ctrl"]])
        events = deque([(167 * ui.NS_MS, 8, 9, 1, 0)])
        output, _ = ui.Actions().consume(events, 0, result)
        self.assertIn("<|action_sep|> LB Ctrl<|action_end|>", output)
        for parse in (ui.parse_output, server_parse):
            parsed = parse(output)[1]
            self.assertEqual([keys for _, keys in parsed],
                             [["w", "shift"], ["w"], ["f"], [], ["tab"], ["LMB", "ctrl"]])

    def test_guard_and_incomplete_steps(self):
        controls = ui.GameControls(99)
        slots = [None] * 6
        with patch.object(ui.win32gui, "GetForegroundWindow", return_value=100), patch.object(ui, "held") as held:
            self.assertIsNotNone(controls.sample(slots, 0))
            held.assert_not_called()
        with patch.object(ui.win32gui, "GetForegroundWindow", return_value=99):
            for key in (ui.win32con.VK_F10, ui.win32con.VK_RETURN):
                with patch.object(ui, "held", side_effect=lambda vk: vk == key):
                    self.assertIsNotNone(controls.sample(slots, 0))
            with patch.object(ui, "held", side_effect=lambda vk: vk == ord("P")) as held:
                self.assertIsNone(controls.sample(slots, 0))
                self.assertNotIn(ord("P"), [call.args[0] for call in held.call_args_list])
        self.assertEqual(slots[0], set())
        self.assertIsNone(controls.finish(slots))

    def test_mouse_packet_and_focus_loss(self):
        reader = ui.MouseReader.__new__(ui.MouseReader)
        reader.target, reader.api, reader.events = 99, Mock(), deque()
        def fake_read(handle, command, ptr, size, header_size):
            mouse = ptr._obj.mouse
            mouse.dx, mouse.dy = -12, 9
            mouse.buttons, mouse.wheel = 0x400, -120
            return ui.c.sizeof(ui.Packet)
        reader.api.GetRawInputData.side_effect = fake_read
        with patch.object(ui.win32gui, "GetForegroundWindow", side_effect=[99, 10]):
            reader.on_mouse(None, ui.WM_INPUT, 0, 0)
            reader.on_mouse(None, ui.WM_INPUT, 0, 0)
        self.assertEqual(len(reader.events), 1)
        self.assertEqual(reader.events[0][1:], (-12, 9, 0x400, -120))
        self.assertIn("失去焦点", reader.error)

    def test_drag_and_short_click(self):
        state = ui.Actions()
        events = deque([(0, 3, -6, 1, 0), (ui.STEP - 1, 7, 0, 0, 0),
                        (ui.STEP, -4, 5, 0x400, -120),
                        (ui.STEP + 40_000_000, 0, 0, 2, 0),
                        (ui.STEP + 100_000_000, 0, 0, 4, 0),
                        (ui.STEP + 101_000_000, 0, 0, 8, 0)])
        a, t = state.consume(events, 0)
        self.assertEqual(len(t), 2)
        self.assertEqual(a, "<|action_start|>10 -6 0" + "<|action_sep|> LB" * 6 + "<|action_end|>")
        b, t = state.consume(events, ui.STEP)
        self.assertEqual(t[0][0], 0)
        self.assertEqual(b, "<|action_start|>-4 5 -1<|action_sep|> LB<|action_sep|><|action_sep|>"
                            "<|action_sep|> RB<|action_sep|><|action_sep|><|action_end|>")
        for output in (a, b):
            for parse in (ui.parse_output, server_parse):
                self.assertEqual(len(parse(output)[1]), 6)

    def test_collect_synthetic(self):
        tick = [1_000_000_000]
        handlers = {}
        mock_capture = Mock()
        mock_capture.event.side_effect = lambda func: handlers.update({func.__name__: func})
        control = Mock()
        control.is_finished.return_value = False
        image = np.full((900, 1600, 4), 170, dtype=np.uint8)
        def update(*args):
            tick[0] += 10_000_000
            handlers["on_frame_arrived"](Mock(frame_buffer=image), control)
            return control
        mock_capture.start_free_threaded.side_effect = update
        mock_reader = Mock(events=deque(), error=None)
        with tempfile.TemporaryDirectory() as root, patch.object(ui, "WindowsCapture", return_value=mock_capture), \
                patch.object(ui, "MouseReader", return_value=mock_reader), \
                patch.object(ui.win32api, "GetAsyncKeyState", side_effect=lambda vk: 0x8000 if vk == ord("W") else 0), \
                patch.object(ui.win32gui, "GetForegroundWindow", return_value=99), patch.object(ui.win32gui, "PumpWaitingMessages"), \
                patch.object(ui.time, "perf_counter_ns", side_effect=lambda: tick[0]), patch.object(ui.time, "sleep", side_effect=update):
            dest = Path(root) / "demo"
            self.assertEqual(ui.collect(99, 1, "整理", dest), 5)
            rows = [json.loads(s) for s in (dest / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["t_ms"] for r in rows], [0, 200, 400, 600, 800])
            for r in rows:
                self.assertGreaterEqual(r["frame_age_ms"], 0)
                self.assertEqual(r["keyboard_slices"], [["W"]] * 6)
                jpg = np.frombuffer((dest / r["image"]).read_bytes(), dtype=np.uint8)
                self.assertEqual(cv2.imdecode(jpg, cv2.IMREAD_COLOR).shape, (720, 1280, 3))
                self.assertEqual(len(server_parse(r["raw_output"])[1]), 6)
            mock_reader.close.assert_called_once()
            control.stop.assert_called_once()
            doc = review(dest).read_text(encoding="utf-8")
            self.assertIn("含键盘操作 5", doc)
            self.assertIn("W × 5", doc)
            self.assertIn("空动作 0", doc)
            self.assertIn("frames/000001.jpg", doc)
            self.assertIn("&lt;|action_start|&gt;", doc)
            legacy = Path(root) / "legacy"
            with patch.object(ui, "GameControls") as controls:
                self.assertEqual(ui.collect(99, 1, "整理", legacy, keyboard=False), 5)
                controls.assert_not_called()
            doc = review(legacy).read_text(encoding="utf-8")
            self.assertIn("未启用键盘采集", doc)
            self.assertIn("空动作 5", doc)
            voice_dir = Path(root) / "with_voice"
            with patch.object(ui, "Microphone") as mic:
                device = mic.return_value.__enter__.return_value
                device.lost_focus = False
                device.stream.active = True
                self.assertEqual(ui.collect(99, 1, "语音示范", voice_dir, voice=True, mic=9), 5)
                self.assertEqual(mic.call_args.args[0], voice_dir / "voice.wav")
                self.assertEqual(mic.call_args.args[2], 9)
                self.assertEqual(device.flush.call_count, 5)
                self.assertIsNone(device.epoch)
                mic.return_value.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
