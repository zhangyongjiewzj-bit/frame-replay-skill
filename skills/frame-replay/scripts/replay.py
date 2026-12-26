#!/usr/bin/env python3
"""Local command line interface. Run with --help or any subcommand --help."""

from __future__ import annotations

import argparse
import subprocess
import sys

import cv2 as cv
import inspection
import motion
import tracking
from media import ready


def parser():
    p = argparse.ArgumentParser(
        description="Frame Replay: inspect, draw, render and compare an authorized clip."
    )
    commands = p.add_subparsers(dest="command", required=True)

    def sub(name, fn, helptext):
        c = commands.add_parser(name, help=helptext, description=helptext)
        c.set_defaults(run=fn)
        c.add_argument("video", help="local reference video (baseline for freeze)")
        c.add_argument("--out", required=True, help="new folder, never overwritten")
        return c

    a = sub(
        "inspect",
        inspection.inspect,
        "Analyze timestamps, cut and hold candidates, and propose drawing frames.",
    )
    a.add_argument(
        "--cuts",
        help="comma-separated shot starts, zero-based. Use 0 to insist on one shot",
    )
    a.add_argument("--keys", help="additional important frames, comma-separated")
    a.add_argument("--gap", default=12, type=int, help="maximum key spacing in frames")
    a.add_argument(
        "--hold-threshold",
        type=float,
        default=0.45,
        help="8-bit mean difference. Hints only",
    )
    a.add_argument(
        "--guides",
        action="store_true",
        help="export local reference PNGs, separate from artwork",
    )

    a = sub(
        "track",
        tracking.track,
        "Follow a point within one shot. Stop each pass on loss.",
    )
    a.add_argument("--anchor", required=True, help="frame,x,y in original pixels")
    a.add_argument("--start", type=int, required=True)
    a.add_argument("--end", type=int, required=True, help="inclusive")
    a.add_argument(
        "--fb",
        type=float,
        default=1.25,
        help="maximum forward-backward error in original pixels",
    )

    a = sub(
        "render",
        motion.render,
        "Render a silent CFR shot from aligned opaque PNG drawings.",
    )
    a.add_argument("--plan", required=True, help="reviewed plan.json from inspect")
    a.add_argument("--drawings", required=True, help="folder of opaque 000000.png etc.")
    a.add_argument(
        "--layers", help="JSON of independently tracked RGBA ornaments, back to front"
    )
    a.add_argument(
        "--motion-size",
        type=int,
        default=480,
        help="largest side for estimating motion, default 480",
    )
    a.add_argument(
        "--png", action="store_true", help="also keep lossless frames before encoding"
    )

    a = sub(
        "review",
        inspection.review,
        "Make a synchronized comparison and frame strips for a selected region.",
    )
    a.add_argument("candidate")
    a.add_argument("--roi", help="x,y,width,height in source pixels")
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--end", type=int, help="last frame, inclusive")
    a.add_argument(
        "--slow", type=int, default=1, help="display each frame this many times"
    )
    a.add_argument(
        "--tile", type=int, default=204, help="width in pixels of a comparison tile"
    )

    a = sub(
        "freeze",
        inspection.freeze,
        "Detect changes outside allowed edit windows. Exit 1 on differences.",
    )
    a.add_argument("candidate")
    a.add_argument(
        "--allow",
        help="JSON array of {start,end,roi}, inclusive. No file means freeze all.",
    )
    a.add_argument(
        "--tolerance",
        type=int,
        default=0,
        help="absolute per-channel limit for decoded pixels",
    )
    return p


def main():
    args = parser().parse_args()
    try:
        ready()
        return args.run(args) or 0
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        cv.error,
        subprocess.CalledProcessError,
    ) as exc:
        print("frame-replay:", exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
