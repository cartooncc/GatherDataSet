"""Synthetic, offline tests. No live microphone, display, or model service required."""
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import cv2
import numpy as np

import annotate as ann
import review_decisions as review
from voice import Microphone

sys.path.insert(0, str(ann.ROOT / "server"))
from sash.protocol.action_validation import parse_output as server_parse


def demo(folder, length=25):
    (folder / "frames").mkdir()
    jpg = cv2.imencode(".jpg", np.full((90, 160, 3), 180, np.uint8))[1].tobytes()
    rows = []
    for i in range(length):
        image = f"frames/{i:06d}.jpg"
        (folder / image).write_bytes(jpg)
        key = {0: " W", 1: " F", 3: " Tab", 16: " M", 17: " M"}.get(i, "")
        label = "<|action_start|>0 0 0" + ("<|action_sep|>" + key) * 6 + "<|action_end|>"
        rows.append(dict(step=i, t_ms=i * 200, instruction="查看背包", raw_output=label,
                         image=image, mouse_events=[]))
    ann.write_rows(folder / "samples.jsonl", rows)


class TestDecisions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        demo(self.folder)

    def test_priority_and_export(self):
        before = (self.folder / "samples.jsonl").read_bytes()
        ann.write_rows(self.folder / "transcript.jsonl", [dict(start_ms=305, end_ms=1750, text="先看一下。")])
        net = Mock()
        net.suggest.return_value = dict(thought="打开地图。", source="ai_clip")
        labels = ann.annotate(self.folder, vision_factory=lambda: net)
        self.assertEqual(net.suggest.call_count, 1)
        self.assertEqual(net.suggest.call_args.args[0].name, "000016.jpg")
        self.assertEqual([x["source"] for x in labels], ["human_voice", "ai_clip"])
        self.assertEqual([x["step"] for x in labels], [1, 16])
        self.assertEqual(review.export(self.folder), 0)
        ann.write_rows(self.folder / "decisions.jsonl", [
            dict(id=labels[0]["id"], approved=True, thought="先看看容器。", step=2),
            dict(id=labels[1]["id"], approved=False, thought=labels[1]["thought"], step=16)])
        self.assertEqual(review.export(self.folder), 1)
        training = list(ann.records(self.folder / "training.jsonl"))
        self.assertEqual(len(training), 25)
        self.assertEqual(training[2]["thought_source"], "human_voice")
        self.assertEqual(server_parse(training[2]["raw_output"])[0], "先看看容器。")
        self.assertFalse(any(row["thought"] for row in training if row["step"] != 2))
        self.assertEqual(before, (self.folder / "samples.jsonl").read_bytes())

    def test_missing_and_shift(self):
        voice = [dict(start_ms=460, end_ms=900, text="背包")]
        labels, _ = ann.voice_labels([0, 200, 600], voice, 0)
        self.assertFalse(labels)
        labels, _ = ann.voice_labels([0, 200, 600], voice, -200)
        self.assertIn(1, labels)

    def test_reject_unsafe_labels_and_collisions(self):
        candidates = [dict(id=str(n), source="human_voice") for n in range(2)]
        decisions = {str(n): dict(step=1, approved=True, thought="查看") for n in range(2)}
        with self.assertRaises(ValueError):
            review.accepted(candidates, decisions)
        decisions["0"]["thought"] = "<|action_start|>"
        with self.assertRaises(ValueError):
            review.accepted(candidates[:1], decisions)

    def test_audio_timing_stop_and_playback(self):
        focused = Mock(return_value=True)
        timing = Mock(currentTime=5.1, inputBufferAdcTime=5.)
        status = Mock(input_overflow=False)
        with patch("sounddevice.query_devices", return_value={"default_samplerate": 16000, "name": "模拟输入"}), \
                patch("sounddevice.RawInputStream") as stream, \
                patch("voice.time.perf_counter_ns", return_value=1_200_000_000):
            with Microphone(self.folder / "voice.wav", focused) as mic:
                mic.receive(b"\x02\x00" * 1600, 1600, timing, status)
                self.assertFalse(mic.blocks)
                mic.epoch = 1_000_000_000
                mic.receive(b"\x01\x00" * 1600, 1600, timing, status)
                focused.return_value = False
                mic.receive(b"\x02\x00" * 1600, 1600, timing, status)
                self.assertTrue(mic.lost_focus)
            stream.return_value.close.assert_called_once()
        audio = review.voice_clip(self.folder, dict(start_ms=100, end_ms=180))
        samples = ann.audio_samples(self.folder / "voice.wav")
        self.assertEqual(samples.dtype, np.float32)
        self.assertEqual(len(samples), 3200)
        with wave.open(io.BytesIO(audio), "rb") as wav:
            self.assertEqual(wav.getnframes(), 3200)
            self.assertEqual(wav.readframes(1600), bytes(3200))
            self.assertEqual(wav.readframes(1600), b"\x01\x00" * 1600)

    def test_loopback_annotation(self):
        net = ann.LocalVLM("test")
        net.api.post = Mock()
        response = net.api.post.return_value
        response.json.return_value = {"choices": [{"message": {"content": '{"caption":"查看背包。"}'}}]}
        row = next(ann.samples(self.folder))
        label = net.suggest(self.folder / row["image"], "inventory", "背包", row["raw_output"])
        self.assertEqual(label["source"], "ai_vlm")
        self.assertFalse(net.api.post.call_args.kwargs["allow_redirects"])
        self.assertFalse(net.api.trust_env)
        self.assertTrue(net.url.startswith("http://127.0.0.1:"))

    def test_review_window(self):
        import tkinter as tk
        from tkinter import ttk
        ann.write_rows(self.folder / "candidates.jsonl", [
            dict(id="1", step=1, source="ai_clip", thought="查看背包。")])
        root = tk.Tk()
        root.withdraw()
        def exercise():
            buttons = {b["text"]: b for box in root.winfo_children()
                       for b in box.winfo_children() if isinstance(b, ttk.Button)}
            buttons["往后一帧"].invoke()
            buttons["通过并保存"].invoke()
            buttons["导出训练数据"].invoke()
        try:
            with patch("tkinter.Tk", return_value=root), patch.object(root, "mainloop", side_effect=exercise), \
                    patch("tkinter.messagebox.showinfo"), patch("tkinter.messagebox.showerror") as error:
                review.review(self.folder)
                error.assert_not_called()
        finally:
            root.destroy()
        rows = list(ann.records(self.folder / "training.jsonl"))
        self.assertEqual(rows[2]["thought"], "查看背包。")


if __name__ == "__main__":
    unittest.main()
