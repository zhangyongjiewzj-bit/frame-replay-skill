# Frame Replay

A portable [skill](skills/frame-replay/SKILL.md) for Codex and Claude Code, plus a local Python CLI. Measure motion in a reference clip you can use, then render that motion with your own aligned drawings. [中文说明](README.md)

![Procedural motion reference on the left, separate drawings and a tracked flower on the right](examples/preview.gif)

## Try it

With Python 3.10+, FFmpeg 6+ (libx264) and ffprobe on PATH, run from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r skills/frame-replay/scripts/requirements.txt
python examples/make_demo.py demo-run
python -m unittest discover -s tests -v
```

Open `demo-run/review/sync.mp4`. The demo draws its own reference, 13 independent keys and a flower sprite. It estimates the clasp track for comparison and uses known coordinates to place the flower. No external footage, credentials, cloud inference, or pretrained weights.

For [Codex](https://developers.openai.com/codex/skills/), copy `skills/frame-replay` into your project's `.agents/skills/`. For [Claude Code](https://code.claude.com/docs/en/skills), copy it into `.claude/skills/`. Use `$frame-replay` or `/frame-replay` respectively. Select a Python environment with the dependencies installed. The included instructions are in Chinese. You can ask the assistant to reply in your language.

## Your own drawings

```sh
R=skills/frame-replay/scripts/replay.py
python "$R" inspect input.mp4 --out analysis
# Check shot boundaries and key indices in analysis/plan.json.
# Supply one aligned 8-bit RGB PNG per selected key in art/, e.g. 000000.png.
python "$R" render input.mp4 --plan analysis/plan.json --drawings art --out first
python "$R" review input.mp4 first/replay.mp4 --slow 4 --out comparison
```

The renderer uses bidirectional DIS optical flow on a grayscale motion grid. It composes target-to-key maps within a shot, samples a single painting for each output frame and optionally attaches RGBA layers with explicit occlusion. `track` follows a point forward and backward from an anchor. `freeze` checks for changes outside declared edit windows. See `--help` for each command and the [format reference](skills/frame-replay/references/commands.md).

Use a new output directory per run. The renderer accepts constant-rate, square-pixel, progressive SDR clips with even dimensions. It produces silent H.264. It cannot invent hidden surfaces or guarantee physical contact. Add keys at turns and changes of occlusion. Check at full speed before trusting any metric.

[MIT](LICENSE) covers this repository's code and procedural sample. Input media and dependencies have separate terms.
