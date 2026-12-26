"""Timing and file I/O shared by the local tools. Frames are zero-based."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess as sp
import tempfile
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np

cv.setNumThreads(1)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def dump(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def table(path, header, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


@contextmanager
def new_folder(path):
    """Never replace an approved output. A failed run leaves no half-finished deliverable."""
    path = Path(path).expanduser().absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(exist_ok=False)
    try:
        yield path
    except BaseException:
        # Preserve evidence, even for failures. The marker is intentionally non-final.
        (path / "INCOMPLETE").touch()
        raise


def ffprobe(path):
    p = Path(path).expanduser().resolve(strict=True)
    if not p.is_file():
        raise ValueError("expected a local video file")
    data = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,r_frame_rate,color_space,color_transfer,"
                "color_primaries,color_range,sample_aspect_ratio,field_order,time_base:"
                "stream_side_data=rotation:frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(p),
            ]
        )
    )
    if not data.get("streams") or not data.get("frames"):
        raise ValueError("video stream or timestamps unavailable")
    v = data["streams"][0]
    if any(float(f.get("rotation", 0)) % 360 for f in v.get("side_data_list", [])):
        raise ValueError("bake display rotation into a working copy before analysis")
    if v.get("sample_aspect_ratio", "1:1") not in ("1:1", "0:1", "N/A"):
        raise ValueError("use square pixels for an unambiguous drawing canvas")
    if v.get("field_order", "unknown") not in ("progressive", "unknown"):
        raise ValueError("deinterlace a working copy first")
    if v.get("color_transfer") in ("smpte2084", "arib-std-b67"):
        raise ValueError("tone-map HDR into an SDR working copy before analysis")
    try:
        pts = np.array([float(f["best_effort_timestamp_time"]) for f in data["frames"]])
    except (KeyError, ValueError) as exc:
        raise ValueError("missing frame timestamp") from exc
    if len(pts) < 2 or not np.isfinite(pts).all() or np.min(np.diff(pts)) <= 0:
        raise ValueError("need at least two frames with strictly increasing timestamps")
    rates = []
    for key in ("r_frame_rate", "avg_frame_rate"):
        try:
            q = Fraction(v[key])
            if 0 < q <= 500:
                rates.append(q)
        except (ValueError, KeyError, ZeroDivisionError):
            pass
    if not rates:
        raise ValueError("missing video rate")

    def drift(fps):
        return float(np.max(np.abs(pts - pts[0] - np.arange(len(pts)) / float(fps))))

    rate = min(rates, key=drift)
    cfr = drift(rate) <= min(0.0011, 0.05 / float(rate))
    meta = {
        "width": v["width"],
        "height": v["height"],
        "fps": str(rate),
        "frames": len(pts),
        "cfr": bool(cfr),
        "max_pts_error_s": round(drift(rate), 7),
        "start_s": float(pts[0]),
        "matrix": v.get("color_space", "unknown"),
        "range": v.get("color_range", "unknown"),
        "sha256": sha(p),
    }
    return meta, pts


def require_cfr(m):
    if not m["cfr"]:
        raise ValueError(
            "variable or discontinuous timestamps. Inspect the CSV and choose a CFR master explicitly."
        )


def match(a, b):
    for key in ("frames", "width", "height", "fps"):
        if a[key] != b[key]:
            raise ValueError(f"{key} mismatch: {a[key]} vs {b[key]}")
    require_cfr(a)
    require_cfr(b)


def decoded(path, meta, size=None):
    """Decode the first video stream in display order. Deliberately ignore audio."""
    w, h = size or (meta["width"], meta["height"])
    vf = f"scale={w}:{h}:flags=area+accurate_rnd:out_range=pc"
    if meta["matrix"] in ("bt709", "bt470bg", "smpte170m"):
        vf += ":in_color_matrix=" + meta["matrix"]
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-protocol_whitelist",
        "file",
        "-threads",
        "2",
        "-i",
        str(Path(path).expanduser().resolve()),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-filter_threads",
        "1",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    with sp.Popen(cmd, stdout=sp.PIPE) as proc:
        try:
            for t in range(meta["frames"]):
                buf = proc.stdout.read(w * h * 3)
                if len(buf) != w * h * 3:
                    raise ValueError(f"short decode at frame {t}")
                yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            if proc.stdout.read(1) or proc.wait():
                raise ValueError("decoded frame count or FFmpeg exit mismatch")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()


@contextmanager
def video(path, size, rate):
    w, h = size
    if w % 2 or h % 2:
        raise ValueError("H.264 4:2:0 requires even width and height")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        tmp = Path(td) / "video.mp4"
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-framerate",
            str(rate),
            "-i",
            "pipe:0",
            "-an",
            "-filter_threads",
            "1",
            "-vf",
            "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd,"
            "format=yuv420p,setsar=1",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "fast",
            "-threads",
            "3",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart+write_colr",
            str(tmp),
        ]
        count = 0
        with sp.Popen(cmd, stdin=sp.PIPE) as proc:

            def push(img):
                nonlocal count
                if img.shape != (h, w, 3) or img.dtype != np.uint8:
                    raise ValueError("output frame shape or dtype mismatch")
                proc.stdin.write(np.ascontiguousarray(img).tobytes())
                count += 1

            try:
                yield push
            finally:
                proc.stdin.close()
            if proc.wait():
                raise ValueError("FFmpeg could not encode video")
        m, _ = ffprobe(tmp)
        require_cfr(m)
        if (m["width"], m["height"], m["frames"], m["fps"]) != (
            w,
            h,
            count,
            str(Fraction(rate)),
        ):
            raise ValueError("encoded output failed timeline verification")
        if path.exists():
            raise FileExistsError(path)
        os.rename(tmp, path)


def imread(path, channels):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"missing image {path.name}")
    img = cv.imdecode(np.fromfile(str(path), dtype=np.uint8), cv.IMREAD_UNCHANGED)
    if (
        img is None
        or img.ndim != 3
        or img.shape[2] != channels
        or img.dtype != np.uint8
    ):
        raise ValueError(
            f"expected an 8-bit image with {channels} channels: {path.name}"
        )
    return img


def save(path, mat):
    ok, buf = cv.imencode(Path(path).suffix, mat)
    if not ok:
        raise ValueError("image encoding failed")
    buf.tofile(str(path))


def numbers(text):
    if text in ("", None):
        return []
    return [int(p.strip()) for p in text.split(",")]


def region(roi, m):
    w, h = m["width"], m["height"]
    x, y, rw, rh = numbers(roi) if roi else (0, 0, w, h)
    if min(x, y) < 0 or min(rw, rh) < 2 or x + rw > w or y + rh > h:
        raise ValueError("ROI must be x,y,width,height inside the frame")
    return x, y, rw, rh


def small_size(meta, bound):
    w, h = meta["width"], meta["height"]
    s = min(1.0, bound / max(w, h))
    return max(2, round(w * s)), max(2, round(h * s))


def ready():
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise ValueError(f"please install {tool} and add it to PATH")
