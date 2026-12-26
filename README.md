# Frame Replay · 逐帧重演

把参考视频的动作，交给自己的画来演。

一套给 **Claude Code、Codex** 和普通 Python 用户的工作方法与本地工具。先挑最容易穿帮的一秒，画几个关键姿态，按原片的运动逐帧渲染。手包可以变形，别让包上的花也跟着拉长。

[English](README.en.md) · [Skill](skills/frame-replay/SKILL.md) · [画稿与分层](skills/frame-replay/references/direction.md) · [完整命令](skills/frame-replay/references/commands.md) · [复核清单](skills/frame-replay/references/review.md)

![左边是程序画的动作参照，右边是独立重绘的手包和单独绑定的白花](examples/preview.gif)

**上图怎么来的**　左右两套美术都由 [示例程序](examples/make_demo.py) 绘制。左侧提供运动，右侧有 13 张独立底图和 1 张花饰。代码生成 73 帧。示例另测了包扣跟踪，花饰最终使用程序已知的包扣坐标，方便检验。仓库不包含第三方影片、私人角色图或模型权重。

## 先让它跑一次

本地准备 Python 3.10+ 和可在终端使用的 FFmpeg 6+、ffprobe。FFmpeg 需包含 libx264。下面以 macOS 和 Linux 为例。运行时不用 API 密钥、视频生成服务或独立显卡。

```sh
git clone https://github.com/zhangyongjiewzj-bit/frame-replay-skill.git
cd frame-replay-skill
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r skills/frame-replay/scripts/requirements.txt
python examples/make_demo.py demo-run
```

打开 `demo-run/review/sync.mp4`。左边看动作参考，右边看重演。再看 `demo-run/film/usage.csv`，可以查到每帧用了哪张画。重复运行请换一个新目录。Windows 可用 `py -3 -m venv .venv` 和 `.venv\Scripts\Activate.ps1` 创建并激活环境。

## 放进自己的项目

复制整个 `skills/frame-replay` 目录到目标项目，保留脚本、说明和相对路径。安装前检查内容，已有同名目录时先比对。

| 用什么 | 放到项目中的位置 | 调用示例 |
|---|---|---|
| [Codex](https://developers.openai.com/codex/skills/) | `.agents/skills/frame-replay/` | `$frame-replay 先分析 input.mp4，找出转身最难的一秒。` |
| [Claude Code](https://code.claude.com/docs/en/skills) | `.claude/skills/frame-replay/` | `/frame-replay 把 input.mp4 和 pass.mp4 的手部放大对照。` |
| Python | 保留克隆下来的目录 | `python skills/frame-replay/scripts/replay.py --help` |

在工具中选用已经装好依赖的 Python 环境。可以让它先读 `SKILL.md`，再从下面这句话开始。

> 我有一条可以使用的参考片。请先看人物转头时，耳朵、下巴和衣领怎样互相遮挡。把要画的姿势列出来，标清楚哪些地方看不见。手上的花另跟一条轨迹。先做这一个动作，给我原速和四倍慢放的对照。

## 用自己的画

```sh
REPLAY=skills/frame-replay/scripts/replay.py
python "$REPLAY" inspect input.mp4 --gap 8 --out analysis
```

看 `analysis/reference_only` 的选帧拼图，修正 `analysis/plan.json` 里的镜头起点和需要的画。将独立画稿存成同尺寸、同构图的 8 位 RGB PNG，例如第 0、8 帧对应 `art/000000.png`、`art/000008.png`。可以自己画，也可以使用有权使用的图像工具。用 ChatGPT 生图时，第一张参考管构图和动作，另一张管同角度的人物长相。先对齐、审脸和手，再渲染。仓库不会代你上传图片。

```sh
python "$REPLAY" render input.mp4 --plan analysis/plan.json --drawings art --out pass-01
python "$REPLAY" review input.mp4 pass-01/replay.mp4 --out compare
```

| 命令 | 输出与用途 |
|---|---|
| `inspect` | 实际帧时间、切点、可能停顿、建议画稿及拼图 |
| `track` | 从清晰帧向两侧追一个特征点，跟丢就断开 |
| `render` | 每帧选一张底图，复合运动后只取样一次。支持有固定点和遮挡蒙版的 RGBA 贴件 |
| `review` | 同步原速、指定局部慢放、连续逐帧条与变化记录 |
| `freeze` | 核对修补区之外的改动，默认零容差，发现超限返回 1 |

**能力边界**　内置渲染器用于短镜头验证。它不会识别脚是否真的承重，不会推断被挡住的另一面，也不会为你生成缺失的动作。大角度回头、手指交错、薄纱翻面常需要补画、分区、深度排序和专门的约束。风险指标帮助你找帧，不代表动作质量评分。输出为无声 SDR。只处理有权使用的素材，参考拼图含源画面，请留意授权与隐私。

## 验证和许可

```sh
python -m unittest discover -s tests -v
```

运行时依赖 [NumPy](https://github.com/numpy/numpy)、[OpenCV](https://github.com/opencv/opencv) 和 [FFmpeg](https://github.com/FFmpeg/FFmpeg)。项目代码与自制示例按 [MIT](LICENSE) 提供。依赖和用户自己的素材各自遵循原许可。
