"""A short-shot baseline. Reuse geometry, never source RGB, for the output."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import cv2 as cv
import numpy as np
from media import (
    decoded,
    dump,
    ffprobe,
    imread,
    match,
    new_folder,
    read,
    require_cfr,
    save,
    sha,
    small_size,
    table,
    video,
)


def grid(h, w):
    return np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()


def sample(img, xy):
    return cv.remap(img, xy, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def validate(plan, m):
    n = m["frames"]
    if plan.get("schema") != 1 or plan["source"]["sha256"] != m["sha256"]:
        raise ValueError("use the same reference that created the plan")
    match(plan["source"], m)
    for label in ("shots", "keys", "holds"):
        indices = plan[label]
        if (
            not isinstance(indices, list)
            or any(type(t) is not int or not 0 <= t < n for t in indices)
            or sorted(set(indices)) != indices
        ):
            raise ValueError(f"{label} must be sorted, unique frame integers")
    starts, keys = plan["shots"], plan["keys"]
    if not starts or starts[0] != 0:
        raise ValueError("shots must start with 0")
    if set(keys) & set(plan["holds"]):
        raise ValueError("a frame cannot be both key and hold")
    groups = []
    for a, b in zip(starts, starts[1:] + [n]):
        marks = [i for i in keys if a <= i < b]
        if a not in marks or b - 1 not in marks:
            raise ValueError(f"shot {a}..{b - 1} needs a first and last key")
        if any(right - left > 96 for left, right in zip(marks, marks[1:])):
            raise ValueError("more than 96 frames between keys; add a drawing")
        groups.append(marks)
    for name, v in plan["overrides"].items():
        t = int(name)
        if str(t) != name or type(v) is not int or t in plan["holds"]:
            raise ValueError("invalid frame override")
        if not any(
            left < t < right and v in (left, right)
            for ks in groups
            for left, right in zip(ks, ks[1:])
        ):
            raise ValueError(f"frame {t} may use one of its two bracketing keys only")
    return groups


def load_layers(config, m, holds):
    """Each sprite has one appearance. Occlusion is explicit per frame."""
    if not config:
        return []
    cfg = Path(config).expanduser().resolve(strict=True)

    def asset(name):
        f = (cfg.parent / name).resolve(strict=True)
        if not f.is_relative_to(cfg.parent):
            raise ValueError("layer files must stay under the layer directory")
        return f

    layers = []
    for desc in read(cfg):
        sprite = imread(asset(desc["sprite"]), 4)
        alpha = sprite[:, :, 3:].astype("f") / 255.0
        premul = np.concatenate([sprite[:, :, :3] * alpha, alpha], axis=2).astype("f")
        pivot = np.array(
            desc.get("pivot", [(sprite.shape[1] - 1) / 2, (sprite.shape[0] - 1) / 2]),
            float,
        )
        if pivot.shape != (2,) or not np.isfinite(pivot).all():
            raise ValueError("pivot must be [x,y]")
        rows = {}
        with asset(desc["track"]).open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                t = int(row["frame"])
                if not 0 <= t < m["frames"] or t in rows:
                    raise ValueError("duplicate or invalid sprite frame")
                if row["visible"] not in ("0", "1"):
                    raise ValueError("visible must be 0 or 1")
                if row["visible"] == "0":
                    rows[t] = None
                    continue
                x, y = float(row["x"]), float(row["y"])
                angle, scale = (
                    float(row.get("degrees") or "0"),
                    float(row.get("scale") or "1"),
                )
                if (
                    not all(math.isfinite(v) for v in (x, y, angle, scale))
                    or not 0 < scale <= 100
                ):
                    raise ValueError("invalid transform")
                mat = cv.getRotationMatrix2D(tuple(pivot), angle, scale)
                mat[:, 2] += [x, y] - pivot
                mask = asset(row["occluder"]) if row.get("occluder") else None
                rows[t] = (mat, mask)
        missing = set(range(m["frames"])) - set(rows) - set(holds)
        if missing:
            raise ValueError(
                f"missing sprite row at {min(missing)}; set visible=0 if hidden"
            )
        layers.append((premul, rows))
    return layers


def composite(img, t, layers):
    for rgba, rows in layers:
        if rows[t] is None:
            continue
        mat, mask = rows[t]
        h, w = img.shape[:2]
        # Transform the premultiplied colors and alpha together, once.
        layer = cv.warpAffine(rgba, mat, (w, h), flags=cv.INTER_LINEAR)
        if mask:
            occ = cv.imdecode(np.fromfile(str(mask), np.uint8), cv.IMREAD_GRAYSCALE)
            if occ is None or occ.shape != (h, w):
                raise ValueError("occluder must be the size of the full frame")
            layer *= 1.0 - occ[:, :, None].astype("f") / 255.0
        img = (
            np.rint(layer[:, :, :3] + img * (1.0 - layer[:, :, 3:]))
            .clip(0, 255)
            .astype("uint8")
        )
    return img


def flow_pair(a, b, alg, xy):
    ab = alg.calc(a, b, None)
    ba = alg.calc(b, a, None)

    def route(fwd, rev):
        target = xy + fwd
        opposite = sample(rev, target)

        def norm(u):
            return np.linalg.norm(u, axis=2)

        bad = norm(fwd + opposite) > 0.75 + 0.025 * (norm(fwd) + norm(opposite))
        tx, ty = target.transpose(2, 0, 1)
        invalid = (
            bad | (tx < 0) | (ty < 0) | (tx > a.shape[1] - 1) | (ty > a.shape[0] - 1)
        )
        return fwd, invalid.astype("f")

    return route(ab, ba), route(ba, ab)


def stretch(uv):
    """Diagnostics in motion-grid units. Positive determinant is necessary, not sufficient."""
    dx, dy = uv.transpose(2, 0, 1)
    ux, uy = np.gradient(dx, axis=1), np.gradient(dx, axis=0)
    vx, vy = np.gradient(dy, axis=1), np.gradient(dy, axis=0)
    det = (1.0 + ux) * (1.0 + vy) - uy * vx
    large = 0.5 * (np.hypot(2.0 + ux + vy, vx - uy) + np.hypot(ux - vy, vx + uy))
    small = abs(det) / np.maximum(0.0001, large)
    return det <= 0, (large > 2.0) | (small < 0.5)


def propagate(steps, xy):
    h, w = xy.shape[:2]
    uv = np.zeros_like(xy)
    bad = np.zeros((h, w), "f")
    for shift, uncertain in steps:
        at = xy + shift
        uv = shift + sample(uv, at)
        bad = np.maximum(uncertain, sample(bad, at))
        yield uv, bad


def transfer(plate, uv):
    h, w = plate.shape[:2]
    disp = cv.resize(uv, (w, h), interpolation=cv.INTER_LINEAR)
    disp *= [w / uv.shape[1], h / uv.shape[0]]
    return cv.remap(
        plate, grid(h, w) + disp, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE
    )


def intervals(frames, marks, alg, xy, overrides, holds):
    """Only retain the selected route to each frame in a short interval."""
    left = marks[0]
    prev = next(frames)
    yield left, left, None, None
    for right in marks[1:]:
        routes = {}
        count = right - left
        choices = {
            t: overrides.get(str(t), left if t - left <= right - t else right)
            for t in range(left + 1, right)
            if t not in holds
        }
        if choices:
            fwd, rev = [], []
            for t in range(left + 1, right + 1):
                now = next(frames)
                forward, backward = flow_pair(prev, now, alg, xy)
                fwd.append(forward)
                rev.append(backward)
                prev = now
            for t, data in enumerate(propagate(rev, xy), start=left + 1):
                if choices.get(t) == left:
                    routes[t] = data
            for j, data in enumerate(propagate(reversed(fwd), xy), start=1):
                if choices.get(right - j) == right:
                    routes[right - j] = data
            del fwd, rev
        else:
            for _ in range(count):
                prev = next(frames)
        for t in range(left + 1, right):
            if t in holds:
                yield t, None, None, None
            else:
                yield t, choices[t], *routes.pop(t)
        yield right, right, None, None
        left = right


def render(args):
    m, _ = ffprobe(args.video)
    require_cfr(m)
    plan = read(args.plan)
    groups = validate(plan, m)
    plates = Path(args.drawings).expanduser()
    if plates.name == "reference_only":
        raise ValueError("supply independent final artwork")
    w, h = m["width"], m["height"]
    size = small_size(m, args.motion_size)
    if min(size) < 16 or not 64 <= args.motion_size <= 1280:
        raise ValueError(
            "use --motion-size 64..1280 and at least 16 px on the short side"
        )
    longest = max((b - a for ks in groups for a, b in zip(ks, ks[1:])), default=0)
    if longest * size[0] * size[1] * 36 > 2_000_000_000:
        raise ValueError(
            "large flow cache: use a smaller --motion-size or tighter key spacing"
        )
    paths = {k: plates / f"{k:06d}.png" for k in plan["keys"]}
    for t, p in paths.items():
        if not p.is_file():
            raise ValueError(f"missing drawing {p.name} for frame {t}")

    def get(k):
        b = imread(paths[k], 3)
        if b.shape[:2] != (h, w):
            raise ValueError(f"drawing {k} must be {w}x{h}")
        return b

    layers = load_layers(args.layers, m, plan["holds"])
    alg = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    xy = grid(size[1], size[0])
    # The geometry branch receives only downscaled grayscale images.
    stream = (cv.cvtColor(x, cv.COLOR_BGR2GRAY) for x in decoded(args.video, m, size))
    rows = []
    with new_folder(args.out) as out:
        with video(out / "replay.mp4", (w, h), m["fps"]) as write:
            cached, key, last = None, None, None
            for keys in groups:
                for t, k, uv, bad in intervals(
                    stream, keys, alg, xy, plan["overrides"], plan["holds"]
                ):
                    if k is None:
                        write(last)
                        rows.append([t, rows[-1][1], "hold", "", "", ""])
                        if args.png:
                            save(out / f"{t:06d}.png", last)
                        continue
                    if k != key:
                        cached = get(k)
                        key = k
                    if uv is None:
                        frame = cached
                        rows.append([t, k, "key", 0, 0, 0])
                    else:
                        frame = transfer(cached, uv)
                        folded, extreme = stretch(uv)
                        risk = [
                            round(float(r.mean()), 6)
                            for r in (bad > 0.5, folded, extreme)
                        ]
                        rows.append([t, k, "flow", *risk])
                    last = composite(frame, t, layers)
                    write(last)
                    if args.png:
                        save(out / f"{t:06d}.png", last)
            if len(rows) != m["frames"] or next(stream, None) is not None:
                raise ValueError("timeline mismatch")
        table(
            out / "usage.csv",
            "frame source_key kind uncertain_fraction folded_fraction scale_risk_fraction",
            rows,
        )
        dump(
            out / "receipt.json",
            {
                "plan": plan,
                "motion_grid": size,
                "plate_sha256": {str(k): sha(p) for k, p in paths.items()},
                "layer_count": len(layers),
                "layer_manifest_sha256": sha(args.layers) if args.layers else None,
                "output_sha256": sha(out / "replay.mp4"),
            },
        )
    print(
        f"rendered {len(rows)} silent frames. Inspect usage.csv and compare the decoded result."
    )
