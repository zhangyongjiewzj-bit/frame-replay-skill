"""Run with python -m unittest discover -s tests -v. No downloads or cloud calls."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as A
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/frame-replay/scripts"
sys.path.insert(0, str(SCRIPTS))

import inspection
import media
import motion
import tracking


class Workflow(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.m = {
            "width": 120,
            "height": 96,
            "fps": "30",
            "frames": 6,
            "cfr": True,
            "sha256": "fixture",
        }
        self.plan = {
            "source": self.m,
            "schema": 1,
            "shots": [0, 3],
            "keys": [0, 2, 3, 5],
            "holds": [],
            "overrides": {},
        }

    def test_cut_endpoints(self):
        self.assertEqual(motion.validate(self.plan, self.m), [[0, 2], [3, 5]])
        self.plan["keys"] = [0, 3, 5]
        with self.assertRaisesRegex(ValueError, "first and last"):
            motion.validate(self.plan, self.m)

    def test_cross_scene_override(self):
        self.plan["overrides"] = {"1": 3}
        with self.assertRaisesRegex(ValueError, "bracketing"):
            motion.validate(self.plan, self.m)

    def test_manual_hold_cannot_replace_key(self):
        self.plan["holds"] = [3]
        with self.assertRaisesRegex(ValueError, "both key and hold"):
            motion.validate(self.plan, self.m)

    def test_variable_and_mismatched_timing(self):
        with self.assertRaisesRegex(ValueError, "variable"):
            media.require_cfr(dict(self.m, cfr=False))
        with self.assertRaisesRegex(ValueError, "fps mismatch"):
            media.match(self.m, dict(self.m, fps="30000/1001"))
        with self.assertRaisesRegex(ValueError, "frames mismatch"):
            media.match(self.m, dict(self.m, frames=7))

    def test_reject_changed_source(self):
        with self.assertRaisesRegex(ValueError, "same reference"):
            motion.validate(self.plan, dict(self.m, sha256="different"))

    def test_invalid_roi(self):
        for s in ("-1,0,2,2", "0,1,120,96", "0,0,4,0"):
            with self.assertRaises(ValueError):
                media.region(s, self.m)

    def test_non_overwrite(self):
        self.root.joinpath("keep").write_text("preserve")
        with self.assertRaises(FileExistsError):
            with media.new_folder(self.root):
                self.fail("an existing path was opened for replacement")
        self.assertEqual((self.root / "keep").read_text(), "preserve")

    def test_incomplete_marker(self):
        dest = self.root / "incomplete"
        with self.assertRaises(RuntimeError):
            with media.new_folder(dest):
                raise RuntimeError("simulate failure")
        self.assertTrue((dest / "INCOMPLETE").exists())

    def test_key_selection(self):
        marks = inspection.find_keys(
            [0.0, 0.0, 3.0, 0.6, 1.0, 0.1, 9.0, 1.0, 1.0, 0.0, 1.0], [0, 6], 3, [4]
        )
        self.assertTrue({0, 4, 5, 6, 10}.issubset(marks))
        self.assertLessEqual(max(np.diff(marks)), 3)

    def test_mapping_and_reversal(self):
        grid = motion.grid(48, 64)
        delta = np.zeros_like(grid)
        delta[:, :, 0] = 2
        bad = np.zeros((48, 64), "f")
        bad[24, 12] = 1
        uv, flags = list(motion.propagate([(delta, bad), (delta, bad)], grid))[-1]
        self.assertEqual(uv[24, 30, 0], 4)
        self.assertEqual(flags[24, 10], 1)
        self.assertFalse(motion.stretch(uv)[0].any())
        delta[:, :, 0] = -2 * grid[:, :, 0]
        self.assertTrue(motion.stretch(delta)[0].all())

    def test_occlusion(self):
        g = np.zeros((17, 17, 3), np.uint8)
        g[:, :, 1] = 120
        sprite = np.zeros((7, 7, 4), np.uint8)
        sprite[:, :, :] = [0, 0, 255, 255]
        media.save(self.root / "sprite.png", sprite)
        occluder = np.zeros((17, 17), np.uint8)
        occluder[:, 9:] = 255
        media.save(self.root / "mask.png", occluder)
        p = self.root / "layer.json"
        media.dump(p, [dict(sprite="sprite.png", track="track.csv")])
        media.table(
            self.root / "track.csv",
            "frame x y visible occluder",
            [[0, 8, 8, 1, "mask.png"], [1, "", "", 0, ""]],
        )
        layers = motion.load_layers(p, dict(self.m, frames=2), [])
        result = motion.composite(g, 0, layers)
        self.assertTrue(np.array_equal(result[8, 8], [0, 0, 255]))
        self.assertTrue(np.array_equal(result[8, 9], [0, 120, 0]))
        self.assertTrue(np.array_equal(motion.composite(g, 1, layers), g))

    def test_reject_implicit_asset_traversal(self):
        path = self.root / "sub"
        path.mkdir()
        media.save(self.root / "outside.png", np.zeros((7, 7, 4), np.uint8))
        media.dump(
            path / "layer.json", [dict(sprite="../outside.png", track="pins.csv")]
        )
        with self.assertRaisesRegex(ValueError, "under"):
            motion.load_layers(path / "layer.json", self.m, [])

    def test_vfr_probe_from_timestamps(self):
        f = self.root / "timestamps.mp4"
        f.touch()
        import json

        sample = {
            "streams": [
                {
                    "width": 128,
                    "height": 96,
                    "avg_frame_rate": "30",
                    "r_frame_rate": "30",
                }
            ],
            "frames": [
                {"best_effort_timestamp_time": t} for t in [0, 0.033, 0.086, 0.10]
            ],
        }
        with patch.object(media.sp, "check_output", return_value=json.dumps(sample)):
            m, _ = media.ffprobe(f)
            self.assertFalse(m["cfr"])

    def test_integration(self):
        v = self.root / "reference.mp4"
        rng = np.random.default_rng(123)
        block = rng.integers(40, 239, (20, 20, 3), dtype="uint8")
        with media.video(v, (120, 96), "30000/1001") as write:
            for t in range(6):
                x = np.full((96, 120, 3), 30 if t < 3 else 190, np.uint8)
                x[30:50, 40 + 2 * t : 60 + 2 * t] = block
                write(x)
        a = self.root / "analysis"
        inspection.inspect(
            A(
                video=v,
                out=a,
                gap=3,
                keys="",
                cuts=None,
                guides=True,
                hold_threshold=0.15,
            )
        )
        plan = media.read(a / "plan.json")
        self.assertEqual(plan["shots"], [0, 3])
        self.assertEqual(plan["keys"], [0, 2, 3, 5])
        self.assertEqual(plan["source"]["fps"], "30000/1001")
        plates = self.root / "art"
        plates.mkdir()
        args = A(
            video=v,
            plan=a / "plan.json",
            out=self.root / "replay",
            motion_size=96,
            drawings=plates,
            layers=None,
            png=True,
        )
        with self.assertRaisesRegex(ValueError, "missing drawing"):
            motion.render(args)
        plan["holds"] = [1]
        plan["overrides"] = {"4": 5}
        media.dump(a / "plan.json", plan)
        for k in plan["keys"]:
            media.save(
                plates / f"{k:06}.png", np.full((96, 120, 3), 30 + k * 28, np.uint8)
            )
        motion.render(args)
        for i, src in enumerate([0, 0, 2, 3, 5, 5]):
            px = media.imread(args.out / f"{i:06}.png", 3)
            # A moving noise patch is never copied from the reference.
            self.assertTrue(np.all(px == 30 + src * 28))
        film = args.out / "replay.mp4"
        inspection.review(
            A(
                video=v,
                candidate=film,
                start=1,
                end=3,
                slow=4,
                out=self.root / "review",
                tile=100,
                roi="20,10,60,54",
            )
        )
        probe, _ = media.ffprobe(self.root / "review/sync.mp4")
        self.assertEqual(
            (probe["width"], probe["height"], probe["frames"]), (120, 54, 12)
        )
        self.assertEqual(
            inspection.freeze(
                A(
                    video=v,
                    candidate=film,
                    allow=None,
                    tolerance=0,
                    out=self.root / "alert",
                )
            ),
            1,
        )
        allowed = self.root / "allowed.json"
        media.dump(allowed, [{"start": 0, "end": 5, "roi": "0,0,120,96"}])
        self.assertEqual(
            inspection.freeze(
                A(
                    video=v,
                    candidate=film,
                    allow=allowed,
                    tolerance=0,
                    out=self.root / "allowed",
                )
            ),
            0,
        )
        tracking.track(
            A(
                video=v,
                anchor="1,52,40",
                start=0,
                end=2,
                fb=1.25,
                out=self.root / "pins",
            )
        )
        with (self.root / "pins/track.csv").open(encoding="utf-8-sig") as f:
            csvrows = list(csv.DictReader(f))
        self.assertLess(abs(float(csvrows[2]["x"]) - 54), 1)
        self.assertEqual(csvrows[3]["visible"], "0")


if __name__ == "__main__":
    unittest.main()
