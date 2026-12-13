"""Review voice and vision candidates locally. Only approved captions are exported."""
import argparse
import bisect
import io
import threading
import wave

import cv2
import numpy as np

from annotate import episode, records, samples, write_rows, parse_output


def load(folder):
    source = folder / "candidates.jsonl"
    if not source.exists():
        raise SystemExit("请先运行 recorder/annotate.py")
    candidates = list(records(source))
    path = folder / "decisions.jsonl"
    decisions = {r["id"]: r for r in records(path)} if path.exists() else {}
    return candidates, decisions


def accepted(candidates, decisions):
    labels = {}
    for candidate in candidates:
        entry = decisions.get(candidate["id"])
        if not entry or not entry["approved"]:
            continue
        step = entry["step"]
        text = " ".join(entry["thought"].split())
        if not text or len(text) > 500 or any(x in text for x in ("<|", "|>", "<think>", "</think>")):
            raise ValueError(f"第 {step} 步请填写 1 至 500 字的纯文本，不含协议标记")
        if step in labels:
            raise ValueError(f"第 {step} 步已有通过的标注，请合并或调整帧号")
        labels[step] = (text, candidate["source"])
    return labels


def export(folder):
    candidates, decisions = load(folder)
    labels = accepted(candidates, decisions)
    count = len(labels)

    def output():
        for row in samples(folder):
            step = row["step"]
            original = row["raw_output"]
            if not original.startswith("<|action_start|>") or not original.endswith("<|action_end|>"):
                raise ValueError(f"第 {step} 步原始动作格式异常")
            text, source = labels.pop(step, ("", None))
            prefix = f"<|thought_start|>{text}<|thought_end|>" if text else ""
            row["raw_output"] = prefix + original
            row["thought"] = text
            row["thought_source"] = source
            row.pop("mouse_events", None)
            parse_output(row["raw_output"])
            yield row
        if labels:
            raise ValueError(f"找不到审核后的帧号 {list(labels)}")

    write_rows(folder / "training.jsonl", output())
    return count


def voice_clip(folder, candidate):
    with wave.open(str(folder / "voice.wav"), "rb") as source:
        rate = source.getframerate()
        start = max(0, candidate["start_ms"] - 200)
        end = candidate["end_ms"] + 300
        source.setpos(min(source.getnframes(), start * rate // 1000))
        data = source.readframes((end - start) * rate // 1000)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as target:
            target.setparams(source.getparams())
            target.writeframes(data)
        return buffer.getvalue()


def review(folder):
    import tkinter as tk
    from tkinter import messagebox, ttk
    import winsound
    candidates, decisions = load(folder)
    if not candidates:
        raise SystemExit("本次没有匹配到语音或可信的视觉候选，请检查音频和操作记录。")
    steps = [r["step"] for r in samples(folder)]
    index = next((i for i, c in enumerate(candidates) if c["id"] not in decisions), 0)
    frame = 0
    root = tk.Tk()
    root.title("Lumine  ·  录制标注审核  /  " + folder.name)
    root.configure(bg="#101d2b")
    width = min(960, int(root.winfo_screenwidth() * .81))
    height = min(540, max(180, root.winfo_screenheight() - 365))
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TButton", font=("Microsoft YaHei UI", 10), padding=(10, 6), borderwidth=0)
    style.configure("Ok.TButton", background="#50d5b0", foreground="#0e2931")
    style.map("Ok.TButton", background=[("active", "#91e8cd")])
    def label(parent, size=10, color="#e0eaf3"):
        widget = tk.Label(parent, fg=color, bg="#101d2b", font=("Microsoft YaHei UI", size), anchor="w")
        widget.pack(fill="x", padx=16, pady=5)
        return widget
    title = label(root, 12, "#81edd0")
    image = tk.Label(root, bg="#09141e")
    image.pack(fill="x", padx=16)
    nav = tk.Frame(root, bg="#101d2b")
    nav.pack(fill="x", padx=16, pady=6)
    detail = label(root)
    editor = tk.Text(root, height=3, width=max(56, width // 10), font=("Microsoft YaHei UI", 11),
                     wrap="word", padx=10, pady=5, relief="flat", undo=True)
    editor.pack(fill="x", padx=16)
    footer = tk.Frame(root, bg="#101d2b")
    footer.pack(fill="x", padx=16, pady=12)
    status = label(root, 9, "#a9c2d5")

    def button(parent, text, callback, ok=False):
        btn = ttk.Button(parent, text=text, command=callback, style="Ok.TButton" if ok else "TButton")
        btn.pack(side="left", padx=(0, 5))
        return btn

    def show_frame(delta):
        nonlocal frame
        frame = max(0, min(len(steps) - 1, frame + delta))
        step = steps[frame]
        path = folder / f"frames/{step:06d}.jpg"
        bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"截图损坏 {path}")
        h, w = bgr.shape[:2]
        scale = min(width / w, height / h)
        resized = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        image.photo = tk.PhotoImage(data=cv2.imencode(".png", resized)[1].tobytes())
        image.configure(image=image.photo)
        current = candidates[index]
        diff = (step - current["step"]) * 200
        detail.configure(text=f"第 {step} 步    ·    {step / 5:.1f} 秒    ·    相对建议帧 {diff:+d} ms    ·    可编辑下方说明")

    def show(delta):
        nonlocal index, frame
        index = max(0, min(len(candidates) - 1, index + delta))
        c = candidates[index]
        entry = decisions.get(c["id"])
        state = "待审核" if not entry else ("已通过" if entry["approved"] else "已跳过")
        source = {"human_voice": "人工口述", "ai_clip": "AI 场景候选", "ai_vlm": "AI 视觉候选"}[c["source"]]
        title.configure(text=f"{index + 1} / {len(candidates)}      {source}    ·    {state}")
        play_btn.configure(state="normal" if "start_ms" in c and (folder / "voice.wav").exists() else "disabled")
        frame = bisect.bisect_left(steps, (entry or c)["step"])
        editor.delete("1.0", "end")
        editor.insert("1.0", (entry or c)["thought"])
        editor.edit_reset()
        show_frame(0)
        remaining = sum(x["id"] not in decisions for x in candidates)
        status.configure(text=f"剩余 {remaining} 条。通过或跳过后自动保存。导出仅包含已通过的说明，其余帧保留操作。")

    def decide(ok):
        entry = dict(id=candidates[index]["id"], approved=ok, step=steps[frame],
                     thought=editor.get("1.0", "end").strip())
        updated = {**decisions, entry["id"]: entry}
        try:
            accepted(candidates, updated)
            write_rows(folder / "decisions.jsonl", updated.values())
        except (ValueError, OSError) as exc:
            messagebox.showerror("无法保存", str(exc))
            return
        decisions.update(updated)
        show(1)

    def play():
        clip = voice_clip(folder, candidates[index])
        threading.Thread(target=winsound.PlaySound, args=(clip, winsound.SND_MEMORY), daemon=True).start()

    def finish():
        try:
            count = export(folder)
            messagebox.showinfo("导出成功", f"已加入 {count} 条决策说明。\n{folder / 'training.jsonl'}")
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法导出", str(exc))

    button(nav, "往前一帧", lambda: show_frame(-1))
    button(nav, "往后一帧", lambda: show_frame(1))
    play_btn = button(nav, "试听原声", play)
    button(footer, "上一条", lambda: show(-1))
    button(footer, "下一条", lambda: show(1))
    button(footer, "跳过", lambda: decide(False))
    button(footer, "通过并保存", lambda: decide(True), True)
    button(footer, "导出训练数据", finish)
    show(0)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="试听、校正时间、审核候选并导出训练数据")
    parser.add_argument("folder", nargs="?")
    parser.add_argument("--export", action="store_true", help="直接导出已经通过的标注")
    args = parser.parse_args()
    folder = episode(args.folder)
    if args.export:
        print(f"导出 {export(folder)} 条已审核决策，文件位于", folder / "training.jsonl")
    else:
        review(folder)
