"""A procedurally drawn bag and a single rigid flower. No external artwork or model."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/frame-replay/scripts"
sys.path.insert(0, str(SCRIPTS))
from media import dump, new_folder, read, save, table, video

W, H, N, FPS = 640, 432, 73, 24
KEYS = list(range(0, N, 6))


def point(t):
    a = math.tau * t / (N - 1)
    return (
        round(320 + 72 * math.sin(a)),
        round(267 - 15 * math.cos(a * 2)),
        7 * math.sin(a),
    )


def color(s):
    return tuple(bytes.fromhex(s)[::-1])


def flower():
    b = np.zeros((180, 180, 4), "uint8")
    for i in range(9):
        a = i * 40
        x = round(90 + 39 * math.cos(math.radians(a)))
        y = round(90 + 39 * math.sin(math.radians(a)))
        cv.ellipse(b, (x, y), (42, 20), a, 0, 360, (216, 236, 246, 255), -1)
        cv.ellipse(b, (x, y), (35, 11), a, 0, 360, (234, 248, 253, 255), -1)
    cv.circle(b, (90, 90), 22, (49, 140, 183, 255), -1)
    cv.circle(b, (90, 90), 13, (107, 188, 226, 255), -1)
    cv.circle(b, (85, 85), 6, (192, 232, 246, 255), -1)
    return b


def scene(t, art):
    S = 2
    x, y, ang = point(t)
    yy, xx = np.indices((H * S, W * S), dtype="f")
    wall = np.float32(color("b9c6ac" if art else "c3c1ba"))
    field = (
        wall
        + ((yy / H) * -17 + 20 * np.cos((xx + yy) * 0.0026) + 5 * np.cos(xx * 0.03))[
            :, :, None
        ]
    )
    shadow = np.exp(-(((xx / S - x) / 155.0) ** 2 + ((yy / S - 379) / 14.0) ** 2))
    field -= shadow[:, :, None] * 65
    canvas = np.clip(field, 0, 255).astype("uint8")
    rng = np.random.default_rng(23)
    for i in range(23):
        s = 1 if i % 2 else -1
        b = 0 if s == 1 else W
        q = (round(68 + 115 * rng.random()), round(12 + 24 * rng.random()))
        px = int(b + s * rng.uniform(0, 68))
        py = int(rng.uniform(45, 416))
        col = color(["839873", "7a916e", "607e60"][i % 3] if art else "a09d95")
        cv.ellipse(
            canvas, (px * S, py * S), q, -35 * s + 10 * i, 0, 360, col, -1, cv.LINE_AA
        )
    corners = np.uint8(np.clip(cv.GaussianBlur(canvas, (0, 0), 2.3), 0, 255))
    # Draw at double resolution in local coordinates, then place as one object.
    b = np.zeros_like(canvas)

    def p(a, c):
        return int((W // 2 + a) * S), int((244 + c) * S)

    def ellipse(cx, cy, rw, rh, c, n=-1, start=0, end=360):
        cv.ellipse(
            b,
            p(cx, cy),
            (int(rw * S), int(rh * S)),
            0,
            start,
            end,
            color(c),
            n * S if n > 0 else -1,
            cv.LINE_AA,
        )

    edge = "233f34" if art else "422f26"
    shell = "416653" if art else "92664a"
    seam = "c3ae6f" if art else "dbbd99"
    ellipse(0, -62, 88, 117, edge, 10, 180, 360)
    ellipse(0, -62, 88, 117, seam, 2, 180, 360)
    for i in (-1, 1):
        ellipse(87 * i, -69, 10, 14, seam, 4)
    ellipse(0, 10, 151, 90, edge)
    cv.rectangle(b, p(-143, -64), p(143, 32), color(edge), -1)
    ellipse(0, 7, 147, 87, shell)
    cv.rectangle(b, p(-140, -61), p(140, 29), color(shell), -1)
    for rib in range(-120, 121, 20):
        c = "577760" if art else "a27958"
        cv.line(
            b,
            p(rib, -54),
            p(int(rib * 0.79), round(83 - 0.0021 * rib * rib)),
            color(c),
            3,
            cv.LINE_AA,
        )
    ellipse(0, -45, 139, 64, edge)
    ellipse(0, -48, 136, 62, "4d7159" if art else "a67552")
    ellipse(0, -48, 130, 56, seam, 1, 198, 342)
    # Side rivets and a seam follow the contour of the flap.
    for side in (-1, 1):
        ellipse(side * 88, -83, 7, 7, edge)
        ellipse(side * 88, -83, 4.5, 4.5, seam)
        ellipse(side * 88 - 1, -84, 1.7, 1.7, "fff0c0")
    ellipse(0, -45, 131, 55, seam, 1, 14, 166)
    for i in range(25):
        u = math.radians(8 + i * 6.85)
        ellipse(130 * math.cos(u), -45 + 51 * math.sin(u), 1, 1, seam)
    ellipse(0, 0, 19, 19, edge)
    ellipse(0, 0, 14, 14, seam)
    ellipse(0, 0, 8, 8, edge)
    if not art:
        cv.line(b, p(-9, 0), p(9, 0), color("f1dbc5"), 4)
        cv.line(b, p(0, -9), p(0, 9), color("f1dbc5"), 4)
    matrix = cv.getRotationMatrix2D(p(0, 0), ang, 1.0)
    matrix[:, 2] += np.array([x - W // 2, y - 244]) * S
    b = cv.warpAffine(b, matrix, (W * S, H * S))
    mask = np.max(b, axis=2) > 0
    canvas = np.where(mask[:, :, None] > 0, b, corners)
    return cv.resize(canvas, (W, H), interpolation=cv.INTER_AREA)


def run(*args):
    subprocess.run(
        [sys.executable, str(SCRIPTS / "replay.py"), *map(str, args)], check=True
    )


def main(out):
    with new_folder(out) as root:
        plates = root / "drawings"
        plates.mkdir()
        src = root / "reference.mp4"
        with video(src, (W, H), FPS) as push:
            for t in range(N):
                push(scene(t, False))
                if t in KEYS:
                    save(plates / f"{t:06d}.png", scene(t, True))
        run(
            "inspect",
            src,
            "--cuts",
            0,
            "--gap",
            6,
            "--keys",
            ",".join(map(str, KEYS)),
            "--out",
            root / "analysis",
        )
        run(
            "track",
            src,
            "--anchor",
            "36,320,252",
            "--start",
            0,
            "--end",
            72,
            "--out",
            root / "tracked",
        )
        # The reference is synthetic: its known positions are a ground-truth control.
        # Compare them to tracked/track.csv. The final example uses the exact controls.
        save(root / "flower.png", flower())
        rows = []
        for t in range(N):
            x, y, angle = point(t)
            rows.append([t, x, y, 1, angle, 0.414])
        table(root / "pins.csv", "frame x y visible degrees scale", rows)
        dump(
            root / "layers.json",
            [{"sprite": "flower.png", "track": "pins.csv", "pivot": [90, 90]}],
        )
        plan = root / "analysis/plan.json"
        assert read(plan)["keys"] == KEYS
        run(
            "render",
            src,
            "--plan",
            plan,
            "--drawings",
            plates,
            "--layers",
            root / "layers.json",
            "--motion-size",
            480,
            "--out",
            root / "film",
        )
        film = root / "film/replay.mp4"
        run("review", src, film, "--out", root / "review")
        run("freeze", film, film, "--out", root / "control")
        print("Open", root / "review/sync.mp4")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="new working directory")
    main(p.parse_args().out)
