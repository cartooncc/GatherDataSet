"""Build a local before/after contact sheet for one recorded session."""
from html import escape
from collections import Counter
import json
from pathlib import Path
import sys

from collect_ui import ROOT, CONTROLS, NUM_CHUNK, parse_output


def review(directory):
    rows = {}
    clicks, moving, keyboard, transitions = [], [], [], []
    counts = Counter()
    previous = set()
    sampled = 0
    with (directory / "samples.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            i = row["step"]
            if i in rows or row["image"] != f"frames/{i:06d}.jpg" or not (directory / row["image"]).is_file():
                raise ValueError(f"重复步骤或截图丢失，step={i}")
            _, slices = parse_output(row["raw_output"])
            rows[i] = row
            slots = row.get("keyboard_slices")
            if slots is not None:
                sampled += 1
                if len(slots) != NUM_CHUNK:
                    raise ValueError(f"键盘时间片数量异常，step={i}")
                names = {name for slot in slots for name in slot}
                if not names.issubset(CONTROLS):
                    raise ValueError(f"出现未知游戏键，step={i}")
                if names:
                    keyboard.append(i)
                    counts.update(names)
                if names != previous:
                    transitions.append(i)
                previous = names
            # Raw mouse samples can occupy gigabytes on a long session.
            if any(flags & 21 for _, _, _, flags, _ in row.pop("mouse_events")):
                clicks.append(i)
            elif any(any(movement) or keys for movement, keys in slices):
                moving.append(i)
    if not rows:
        raise ValueError("没有有效帧，请检查游戏窗口是否允许录制")
    total = max(rows) + 1
    stats = (f"有效样本 {len(rows)}　序列内缺帧 {total - len(rows)}　"
             f"含键盘操作 {len(keyboard)}　含鼠标按下 {len(clicks)}　空动作 {len(rows) - len(moving) - len(clicks)}")
    key_summary = "未启用键盘采集" if not sampled else (
        "各键出现帧数　" + "　".join(f"{key} × {counts[key]}" for key in CONTROLS if counts[key])
        if counts else "未检测到游戏键，请检查改键设置和窗口焦点")
    print(stats, key_summary, sep="\n")
    def spread(items, count):
        if len(items) <= count:
            return items
        return [items[j * (len(items) - 1) // (count - 1)] for j in range(count)]
    selected = sorted(set(spread(clicks, 10) + spread(transitions, 10) +
                          spread(keyboard, 4) + spread(moving, 5) + spread(list(rows), 3)))
    output = directory / "review.html"
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>采集检查</title>',
             '<style>body{background:#121826;color:#ecf0f9;font:16px system-ui;margin:3%}img{width:49%;margin-right:1%}code{overflow-wrap:anywhere;color:#89edcc}section{border-top:1px solid #576276;padding:1em 0}</style>',
             f'<h1>{escape(rows[min(rows)]["instruction"])}</h1><p>{stats}</p>',
             f'<p>{key_summary}</p>',
             '<p>左图是动作开始前的画面，右图是 200 毫秒后的下一帧。点击图片查看原图。下方按时间展示抽样结果，每步有六个键盘时间片。</p>']
    for i in selected:
        row = rows[i]
        parts.append(f'<section>第 {i} 步 · {row["t_ms"]} ms · 截图提前 {row["frame_age_ms"]} ms<p>')
        for j in (i, i + 1):
            if j in rows:
                src = rows[j]["image"]
                parts.append(f'<a href="{src}"><img loading="lazy" src="{src}" alt="第 {j} 步"></a>')
            else:
                parts.append('下一帧缺失或录制结束')
        parts.append('</p>')
        if row.get("keyboard_slices") is not None:
            legend = "　│　".join("+".join(slot) or "—" for slot in row["keyboard_slices"])
            parts.append(f'<p>键盘　{escape(legend)}</p>')
        parts.append(f'<code>{escape(row["raw_output"])}</code></section>')
    output.write_text("".join(parts) + "</html>", encoding="utf-8")
    print(output)
    return output


if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        entries = sorted((ROOT / "datasets" / "delta_ui").glob("*/samples.jsonl"))
        if not entries:
            raise SystemExit("没有找到试录数据")
        path = entries[-1].parent
    review(path)
