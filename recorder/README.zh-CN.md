# 烽火地带示范采集与决策标注

在项目根目录打开 PowerShell。先试录一分钟，检查麦克风和按键，再录完整流程。

```powershell
cd C:\Users\zhang\Desktop\lumine
.\client\.venv\Scripts\python.exe .\recorder\collect_ui.py --voice --review --seconds 60
```

倒计时 8 秒内切回游戏，松开鼠标按键。开始后正常跑图、搜集普通物资、整理背包。每次改变计划时，用一句话说清看到什么、打算做什么，例如「背包只剩一格，先整理物品」。在动作前或动作开始时说即可。不需要持续解说。建议戴耳机，避免游戏声音被识别成口述。

按 **F10**、Enter 或切换窗口结束。不要在录制时输入私人信息。默认键位包括 WASD、F、E、M、C、Z、左右 Shift / Ctrl / Alt、空格、Tab、Esc。录制最长 7200 秒。只有显式使用 `--voice` 才会启动麦克风。

## 录制后审核

Whisper 在本机转写中文。语音起点对齐同一 200 毫秒区间的截图，缺帧时保留转写稿并跳过该标注。语音附近不补 AI 说明。默认使用 CLIP 区分地图、物品栏、容器和室内外画面，根据分类与本次操作选择预写的中文说明。只在部分操作变化点生成候选。画面不明确时可能不产生候选。

审核窗口支持试听原声、前后移动一帧、修改文字、通过和跳过。通过或跳过会保存当前选择。核对截图在当时能否支持这句话，删去背景对话、识别错误和提前透露后续结果的表述。点击「导出训练数据」写出 `training.jsonl`。通过的说明以 Lumine 的 thought 标记放在原始动作之前。未审核或跳过的帧保留原动作。修改后需要再次导出。

## 常用命令

```powershell
# 查看可用麦克风，选用指定编号录制 30 分钟。设备编号随电脑和插拔而变。
.\client\.venv\Scripts\python.exe .\recorder\collect_ui.py --list-mics
.\client\.venv\Scripts\python.exe .\recorder\collect_ui.py --voice --mic 9 --seconds 1800 --review

# 先录制，稍后处理。后三条命令默认选择最近一次非空录制，也可在脚本名后指定录制目录。
.\client\.venv\Scripts\python.exe .\recorder\collect_ui.py --voice --record-only --seconds 1800
.\client\.venv\Scripts\python.exe .\recorder\annotate.py
.\client\.venv\Scripts\python.exe .\recorder\review_decisions.py
.\client\.venv\Scripts\python.exe .\recorder\review_decisions.py --export
```

如果说话普遍比操作晚 400 毫秒，可在第一次审核前运行 `annotate.py --speech-shift-ms -400`。默认复用转写稿。使用 `--retranscribe` 会覆盖转写稿。重新标注后，仅内容、来源和时间点仍匹配的审核记录会继续生效。没有录音的旧数据也可以运行视觉补标。

如本机已启动支持图文输入和 OpenAI 兼容接口的生成式视觉模型，可选以下命令替代 CLIP。把模型名和端口换成本地服务的实际值。该模式会将选中的截图、任务和本次动作发给指定的本机服务，请确认该服务的数据处理方式。默认流程无需此服务。

```powershell
.\client\.venv\Scripts\python.exe .\recorder\annotate.py --vlm-model "本地模型名" --vlm-port 11434
```

## 文件与隐私

每段录制保存在 `datasets/delta_ui/日期_时间/`。原始记录为 `frames/`、`samples.jsonl` 和可选的 `voice.wav`。转写稿为 `transcript.jsonl`，候选为 `candidates.jsonl`，审核记录为 `decisions.jsonl`。原始样本不会被标注步骤覆盖。

上传到云端训练前，检查截图和文字有无隐私信息。仅需保留每段的 `frames/` 和 `training.jsonl`，维持相对路径。训练时遇到 step 不连续或更换录制片段应重置历史。该文件仍需由训练脚本结合 Lumine 模板读取。

## 重新安装

在已有客户端环境执行下列命令。两个本地模型约 300 MB，保存在 `%LOCALAPPDATA%\LumineRecorder`。首次下载后默认流程可离线使用。

```powershell
.\client\.venv\Scripts\python.exe -m pip install -r .\recorder\requirements-voice.txt
.\client\.venv\Scripts\python.exe .\recorder\demo_models.py
.\client\.venv\Scripts\python.exe -m unittest discover -s recorder -v
```
