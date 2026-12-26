"""Track one visible point both ways within a user-declared shot."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from media import decoded, ffprobe, new_folder, numbers, small_size, table


def track(args):
    m, _ = ffprobe(args.video)
    root, x, y = numbers(args.anchor)
    if not 0 <= args.start <= root <= args.end < m["frames"]:
        raise ValueError("use an inclusive shot range containing the anchor")
    if not (0 <= x < m["width"] and 0 <= y < m["height"]):
        raise ValueError("anchor is outside the image")
    if args.end - args.start >= 300 or not 0.01 <= args.fb <= 20:
        raise ValueError("track fewer than 301 frames with a positive tolerance <=20px")
    w, h = small_size(m, 960)
    scale = np.float32([w / m["width"], h / m["height"]])
    frames = {
        t: cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        for t, img in enumerate(decoded(args.video, m, (w, h)))
        if args.start <= t <= args.end
    }
    rows = [[t, "", "", 0, "", "", "", "unmeasured"] for t in range(m["frames"])]
    rows[root] = [root, x, y, 1, 0, 1, 0, "anchor"]
    for sign, stop in [(1, args.end + 1), (-1, args.start - 1)]:
        p = (np.float32([[x, y]]) + 0.5) * scale - 0.5
        for t in range(root + sign, stop, sign):
            src, dst = frames[t - sign], frames[t]
            opts = dict(winSize=(19, 19), maxLevel=3, minEigThreshold=1.0e-4)
            q, ok, err = cv.calcOpticalFlowPyrLK(src, dst, p, None, **opts)
            if q is None or not ok.item():
                rows[t][-1] = "lost"
                break
            back, good, _ = cv.calcOpticalFlowPyrLK(dst, src, q, None, **opts)
            a, b = (q[0] + 0.5) / scale - 0.5
            fb = (
                float(np.linalg.norm((p - back) / scale))
                if back is not None
                else float("inf")
            )
            if (
                back is None
                or not good.item()
                or not 0 <= a < m["width"]
                or not 0 <= b < m["height"]
                or not np.isfinite(fb)
                or fb > args.fb
                or err.item() > 22
            ):
                rows[t][-1] = "unreliable"
                break
            rows[t] = [
                t,
                round(float(a), 3),
                round(float(b), 3),
                1,
                0,
                1,
                round(fb, 4),
                "tracked",
            ]
            p = q
    with new_folder(args.out) as out:
        table(out / "track.csv", "frame x y visible degrees scale fb_px status", rows)
    print(
        f"{sum(r[3] for r in rows)} visible estimates. Check identity and set hidden rows to visible=0."
    )
