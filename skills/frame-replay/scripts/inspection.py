"""Find candidate pose events and make matched, silent review strips."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from media import (
    decoded,
    dump,
    ffprobe,
    match,
    new_folder,
    numbers,
    read,
    region,
    save,
    sha,
    small_size,
    table,
    video,
)


def pair(a, b):
    return float(cv.absdiff(a, b).mean())


def labeled(tile, text):
    tile = np.ascontiguousarray(tile.copy())
    cv.rectangle(
        tile, (0, 0), (min(tile.shape[1] - 1, 13 + len(text) * 9), 22), (20, 34, 27), -1
    )
    cv.putText(
        tile,
        text,
        (6, 16),
        cv.FONT_HERSHEY_SIMPLEX,
        0.46,
        (224, 246, 235),
        1,
        cv.LINE_AA,
    )
    return tile


def sheets(path, images, cols, rows):
    batch = []
    page = 0
    for tile in images:
        batch.append(tile)
        if len(batch) == cols * rows:
            page += 1
            save(
                path / f"sheet_{page:03}.jpg",
                np.vstack(
                    [np.hstack(batch[i : i + cols]) for i in range(0, len(batch), cols)]
                ),
            )
            batch.clear()
    if batch:
        while len(batch) % cols:
            batch.append(np.zeros_like(batch[0]))
        save(
            path / f"sheet_{page + 1:03}.jpg",
            np.vstack(
                [np.hstack(batch[i : i + cols]) for i in range(0, len(batch), cols)]
            ),
        )


def find_keys(differences, starts, gap, requested):
    # Bound every interval. Insert the strongest local motion near a gap edge,
    # never key solely on a single noisy value halfway across a shot.
    n = len(differences)
    keys = set(requested)
    for lo, stop in zip(starts, starts[1:] + [n]):
        keys.update([lo, stop - 1])
        marks = sorted(t for t in keys if lo <= t < stop)
        for left, right in zip(marks, marks[1:]):
            while right - left > gap:
                a = left + max(1, int(gap * 0.65))
                left = max(range(a, left + gap + 1), key=lambda i: (differences[i], i))
                keys.add(left)
    return sorted(keys)


def inspect(args):
    m, pts = ffprobe(args.video)
    n = m["frames"]
    if args.gap < 1 or args.gap > 96:
        raise ValueError("gap must be 1..96 frames")
    requested = numbers(args.keys)
    cuts = numbers(args.cuts)
    if any(t < 0 or t >= n for t in requested + cuts):
        raise ValueError("frame index outside the video")
    diff = [0.0]
    jump = [0.0] * n
    before = prev = None
    size = small_size(m, 360)
    for t, now in enumerate(decoded(args.video, m, size)):
        if prev is not None:
            diff.append(pair(prev, now))
        if before is not None:
            jump[t - 1] = max(0.0, min(diff[t - 1], diff[t]) - pair(before, now))
        before, prev = prev, now
    proposed = [
        t
        for t in range(1, n)
        if diff[t] >= max(12.0, 3.5 * np.median(diff[max(0, t - 9) : t + 10]))
    ]
    holds = [t for t in range(1, n) if diff[t] <= args.hold_threshold]
    starts = sorted(set([0] + (proposed if args.cuts is None else cuts)))
    keys = find_keys(diff, starts, args.gap, requested)
    plan = {
        "schema": 1,
        "source": m,
        "shots": starts,
        "keys": keys,
        "holds": [],
        "overrides": {},
        "possible_cuts": proposed,
        "possible_holds": holds,
    }
    with new_folder(args.out) as out:
        dump(out / "plan.json", plan)
        chosen = set(keys)
        table(
            out / "frames.csv",
            "frame pts_s delta_8bit flash_hint shot_start hold_hint suggested_key",
            (
                [
                    t,
                    round(float(pts[t] - pts[0]), 7),
                    round(diff[t], 4),
                    round(jump[t], 4),
                    int(t in starts),
                    int(t in holds),
                    int(t in chosen),
                ]
                for t in range(n)
            ),
        )
        refs = out / "reference_only"
        refs.mkdir()

        def thumbnails():
            for t, b in enumerate(decoded(args.video, m)):
                if t in chosen:
                    if args.guides:
                        save(refs / f"reference_{t:06d}.png", b)
                    yield labeled(
                        cv.resize(b, size, interpolation=cv.INTER_AREA), f"{t:04} REF"
                    )

        sheets(refs, thumbnails(), 4, 4)
    print(
        f"{n} frames at {m['fps']} fps | {len(starts)} shots | {len(keys)} candidate keys"
    )
    if not m["cfr"]:
        print("VFR: timings recorded. Select a CFR working copy before rendering.")
    print("Review the proposed cuts and holds. No hold is applied automatically.")


def joined(a, b):
    """Both iterators run to completion, including their decoder status checks."""
    from itertools import zip_longest

    for x, y in zip_longest(a, b):
        if x is None or y is None:
            raise ValueError("decoder lengths differ")
        yield x, y


def review(args):
    m, _ = ffprobe(args.video)
    b, _ = ffprobe(args.candidate)
    match(m, b)
    head, tail = args.start, m["frames"] - 1 if args.end is None else args.end
    if not 0 <= head < tail < m["frames"]:
        raise ValueError("use an inclusive review range of at least two frames")
    if not 1 <= args.slow <= 16 or not 64 <= args.tile <= 640:
        raise ValueError("slow must be 1..16 and tile must be 64..640")
    x, y, w, h = region(args.roi, m)
    if h % 2:
        raise ValueError("ROI height must be even for H.264")
    tw = args.tile
    th = max(32, round(h * tw / w))
    if th > 1600:
        raise ValueError("use a wider review crop or smaller tile size")

    def part(img):
        return img[y : y + h, x : x + w]

    def tile(img):
        return cv.resize(
            img, (tw, th), interpolation=cv.INTER_AREA if tw < w else cv.INTER_CUBIC
        )

    with new_folder(args.out) as out:
        rows = []
        stream = joined(decoded(args.video, m), decoded(args.candidate, b))
        with video(out / "sync.mp4", (w * 2, h), m["fps"]) as write:

            def tiles():
                prev = None
                for t, (s, u) in enumerate(stream):
                    if not head <= t <= tail:
                        continue
                    a0, a1 = part(s), part(u)
                    panel = np.hstack((a0, a1))
                    for _ in range(args.slow):
                        write(panel)
                    motion = (
                        [round(pair(old, cur), 4) for old, cur in zip(prev, (a0, a1))]
                        if prev
                        else ["", ""]
                    )
                    rows.append([t, (t - head) * args.slow, *motion])
                    prev = (a0, a1)
                    yield np.vstack(
                        [labeled(tile(a0), f"{t:04} A"), labeled(tile(a1), f"{t:04} B")]
                    )

            sheets(
                out,
                tiles(),
                min(8, max(1, 1720 // tw)),
                max(1, min(3, 2000 // (th * 2))),
            )
        table(
            out / "motion.csv", "frame first_output_frame ref_step generated_step", rows
        )
        dump(
            out / "review.json",
            {
                "left_top": m,
                "right_bottom": b,
                "roi": [x, y, w, h],
                "start": head,
                "end_inclusive": tail,
                "repeat": args.slow,
                "sha256": sha(out / "sync.mp4"),
            },
        )
    print(
        f"review: {len(rows)} frames, each shown {args.slow} time(s); A reference, B candidate"
    )


def freeze(args):
    """Allow local changes inside explicit, inclusive time windows only."""
    m, _ = ffprobe(args.video)
    b, _ = ffprobe(args.candidate)
    match(m, b)
    boxes = read(args.allow) if args.allow else []
    if not isinstance(boxes, list) or not 0 <= args.tolerance < 255:
        raise ValueError(
            "expected a JSON array of edit windows and tolerance in [0,254]"
        )
    parsed = []
    for z in boxes:
        a, end = z["start"], z["end"]
        if not (type(a) is int and type(end) is int and 0 <= a <= end < m["frames"]):
            raise ValueError("invalid edit window")
        parsed.append((a, end, region(z["roi"], m)))
    rows = []
    with new_folder(args.out) as out:
        for t, (old, new) in enumerate(
            joined(decoded(args.video, m), decoded(args.candidate, b))
        ):
            d = cv.absdiff(old, new).max(axis=2)
            for a, end, (x, y, w, h) in parsed:
                if a <= t <= end:
                    d[y : y + h, x : x + w] = 0
            rows.append([t, int(d.max()), int((d > args.tolerance).sum())])
        violations = [t for t, peak, count in rows if count]
        table(
            out / "freeze.csv", "frame outside_peak outside_pixels_over_tolerance", rows
        )
        dump(
            out / "verdict.json",
            {
                "before": m,
                "after": b,
                "allowed": boxes,
                "tolerance": args.tolerance,
                "flagged": violations,
            },
        )
    print(f"{len(violations)} frames over tolerance outside the allowed windows")
    return 1 if violations else 0
