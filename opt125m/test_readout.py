"""Offline regression tests. Generated rows stay in a temporary directory."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import readout as opt
from . import inputs
from gpt2 import readout as r


def fixture_timing():
    seconds = 0.8
    deadline = r.cap(256, 12, 1000, 1, seconds)
    return dict(model=inputs.MODEL, revision=inputs.REVISION, inputs=inputs.JOBS_SHA256,
                reference="B", n=256, timed_book="10146", threads=1,
                times=[seconds] * 9, ms=800.0, deadline=deadline, grid=opt.grid_for(deadline))


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class BudgetTests(unittest.TestCase):
    def test_opt_deadline_and_fixed_budgets(self):
        info = opt.validate_timing(fixture_timing())
        m = info["deadline"]
        self.assertNotEqual(m, r.ARCHIVED["deadline"])
        self.assertEqual(info["grid"], [23918, m, 265752, 2391765])
        self.assertLessEqual(r.waves(256, 12, m, 1000), 800000)
        self.assertGreater(r.waves(256, 12, m + 1, 1000), 800000)
        self.assertEqual(opt.grid_for(265752), [23918, 265752, 2391765])
        with self.assertRaises(ValueError):
            opt.grid_for(0)

    def test_reject_stale_calibration(self):
        for change in (dict(grid=r.ARCHIVED["grid"]), dict(model="gpt2"), dict(threads=2),
                       dict(times=[0.8] * 8), dict(times=[float("nan")] * 9),
                       dict(reference="A"), dict(ms=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                opt.validate_timing({**fixture_timing(), **change})

    def test_anchor_counts(self):
        anchors = inputs.anchors()
        self.assertEqual(len(anchors), 300)
        self.assertEqual(next(iter(anchors)), ("pg19", "10146"))


class PairingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        trials = self.root / "trials"
        trials.mkdir()
        self.p = trials / "projected_trials.csv"
        self.d = trials / "native_trials.csv"
        self.info = fixture_timing()
        (trials / "timing.json").write_text(json.dumps(self.info))
        projected, control, keys = [], [], []
        for g in ("news", "pg19", "random"):
            for i in range(100):
                doc = str(i)
                pos = -1 if g == "random" else 400 + i
                digest = r.sha(f"fixture-{g}-{doc}".encode())
                keys.append([g, doc, pos, digest, 100])
                for j, m in enumerate(self.info["grid"]):
                    base = dict(group=g, doc=doc, position=pos, prefix=digest,
                                target=100, a=50260, m=m, nll_a=3.2)
                    hit = i < [35, 81, 91, 96][j]
                    projected.append(dict(**base, model=inputs.MODEL, n=256, b=2,
                                          c=2 if hit else 3, gap=i / 100,
                                          nll_b=5, nll_c=6, tv_ab=.7, tv_bc=.1, tv_ac=.8))
                    control.append(dict(**base, d=50260, gap_a=.1, nll_d=3.3, tv_ad=.1))
        write_csv(self.p, projected)
        write_csv(self.d, control)
        self.signature = r.sha(json.dumps(sorted(keys)).encode())

    def test_outputs_and_grid(self):
        with patch.object(opt, "KEYS_SHA256", self.signature):
            opt.audit(self.root)
        out = self.root / "results"
        for name, count in (("native_summary", 12), ("projected_summary", 12),
                            ("thresholds", 15), ("joint_feasibility", 20)):
            actual = read_csv(out / (name + ".csv"))
            reference = read_csv(r.RESULTS / (name + ".csv"))
            self.assertEqual(list(actual[0]), list(reference[0]))
            self.assertEqual(len(actual), count)
        both = [x for x in actual if x["scope"] == "both_real_text"]
        self.assertEqual([x["status"] for x in both], ["fit", "late", "late", "late", "miss"])
        self.assertEqual(int(both[0]["lowest_tested_m"]), self.info["deadline"])
        page = (self.root / "feasibility.html").read_text()
        self.assertIn("OPT-125M", page)
        self.assertIn("const cpu=800.0;", page)
        self.assertNotIn("GPT-2", page)
        self.assertNotIn("173886", page)

    def test_wrong_input_fingerprint(self):
        with self.assertRaisesRegex(ValueError, "Unexpected OPT document"):
            opt.audit(self.root)

    def test_reject_misaligned_or_incomplete_controls(self):
        rows = read_csv(self.d)
        for change in (dict(position=99), dict(prefix="wrong"), dict(d=50272), dict(m=173886)):
            with self.subTest(change=change), patch.object(opt, "KEYS_SHA256", self.signature):
                write_csv(self.d, [{**rows[0], **change}, *rows[1:]])
                with self.assertRaises(ValueError):
                    opt.audit(self.root)
        for invalid in (rows[:-1], [rows[0], *rows]):
            write_csv(self.d, invalid)
            with self.assertRaises(ValueError):
                opt.native.read_rows(self.d, self.info["grid"])
        self.assertFalse((self.root / "results").exists())

    def test_preserve_trial_directory(self):
        with self.assertRaises(FileExistsError):
            opt.record([], self.info, self.p.parent, 1)


if __name__ == "__main__":
    unittest.main()
