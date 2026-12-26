---
name: frame-replay
description: Re-stage an authorized reference clip from independently drawn pose keys, track an ornament, or audit body motion, face drift, occlusion and foot contact with frame-matched crops. 用于逐帧重演、关键画分配、动作复查和局部返修。For an original shot with no motion reference, choose a different workflow.
---

# Frame Replay · 逐帧重演

把动作、画稿和成片分开核对。原片负责计时与运动，画稿负责可见纹理。复杂角色通常需要分层、补画和专门的约束。脚本是可以运行的起点。

## 从当前需求进入

- **只有参考片**。先做时间轴和最难一秒的选图建议。拿到独立画稿后才渲染。先看 [如何挑画和分层](references/direction.md)。
- **已有姿态画**。核对同帧、尺寸、可见部位和朝向，检查位移最远的位置，再看 [数据格式和命令](references/commands.md)。
- **已有片子**。先跑 `review`，按时间和部位指出哪一帧开始出问题。只修用户授权的范围。验收用 [复核清单](references/review.md)。

## 实际执行

定位本目录下的 `scripts/replay.py`。命令里的 `REPLAY` 代表该文件的绝对路径。找可用的 Python 3.10+、NumPy、OpenCV、ffprobe 和带 libx264 的 FFmpeg。依赖见 `scripts/requirements.txt`。用新的输出目录，保留原始文件和已认可版本。

1. `python "$REPLAY" inspect input.mp4 --out analysis`。读 `plan.json`、`frames.csv` 和缩略图。确认时间轴，逐个看切点、停顿候选和转向。不同清晰度的源片可能有时间偏移。
2. 画出最难处的状态表。记录能看到什么、被什么挡住、哪一只脚承重、哪件东西必须和谁一起动。看不见就标未知。明确哪些动作跟原片，哪些外观由用户替换。
3. 优先用已有且获准使用的资产。需要新图时将构图、同角度角色、材质分别说明。用户允许的生图渠道才可使用。原片帧、私人素材、提示词未经授权不外发。检查画稿再把编号写进计划。
4. `python "$REPLAY" render input.mp4 --plan analysis/plan.json --drawings art --out pass-01`。用 `usage.csv` 核对每帧取图和可疑区域，换姿态、改控制或补画。脸和手指不可通过两份画稿半透明叠加来掩盖换图。
5. `python "$REPLAY" review input.mp4 pass-01/replay.mp4 --out review-01`。先看原速，再用 `--roi` 和 `--slow 4` 看局部。复查修改范围内的邻件和范围外的旧版。没有实际播放就说只看过哪些帧。

给用户可打开的成片或诊断、可复现的操作和真实剩余问题。区分实测、目测和推断。不要把轮廓重合、身份分数、光流残差或骨长检查换算成整片相似度。
