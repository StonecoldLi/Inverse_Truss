"""Check the two CPU examples and published aggregate counts in a clean checkout."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from math import comb
from pathlib import Path

from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
FORWARD = ROOT / "Phase_2/第3章_局部荷载与损伤增量_20261228"
INVERSE = ROOT / "Phase_3/Inverse_20261226/toolkit"
TABLES = ROOT / "docs/results"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def cli(folder, *args):
    subprocess.run([sys.executable, "-B", *args], cwd=folder, check=True, stdout=subprocess.PIPE)


class Examples(unittest.TestCase):
    def test_local_loads_and_derivatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "g106"
            cli(FORWARD, "joint.py", "--model", "inputs/examples/G106_2.json",
                "--request", "inputs/examples/G106_request.json", "--out", out,
                "--verify", "--jacobian")
            summary = json.loads((out / "summary.json").read_bytes())
            self.assertTrue(summary["verified"])
            readings = records(out / "readings.csv")
            derivatives = records(out / "derivatives.csv")
            self.assertEqual(len(readings), 8)
            self.assertEqual(len(derivatives), 8 * 12)
            for r in readings:
                self.assertAlmostEqual(float(r["altered_um"]), float(r["altered_FE_um"]), delta=1e-9)
            for r in derivatives:
                self.assertAlmostEqual(float(r["derivative_m"]), float(r["FE_derivative_m"]), delta=1e-14)

    def test_paired_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "estimate.json"
            cli(INVERSE, "inverse.py", "infer", "truss", "--out", out)
            result = json.loads(out.read_bytes())
            self.assertTrue(result["alarm"])
            self.assertEqual(result["readings"], 72)
            first = result["suspects"][0]
            self.assertEqual(first["member1"], 6)
            self.assertAlmostEqual(first["estimate"], .207048274, places=7)


class Tables(unittest.TestCase):
    def test_coverage(self):
        rows = records(TABLES / "coverage.csv")
        self.assertEqual(len(rows), 9)
        for k in (1, 2, 3):
            group = {r["study"]: r for r in rows if int(r["members"]) == k}
            self.assertEqual(set(group), {"C3", "C4", "union"})
            for row in group.values():
                self.assertEqual(int(row["possible"]), comb(75, k))
                self.assertLessEqual(int(row["distinct"]), min(int(row["cases"]), comb(75, k)))
            a, b, total = (int(group[s]["distinct"]) for s in ("C3", "C4", "union"))
            self.assertLessEqual(max(a, b), total)
            self.assertLessEqual(total, a + b)

    def test_three_member_counts(self):
        rows = [r for r in records(TABLES / "c4.csv") if r["form"] == "triple" and r["policy"] == "width"]
        # Independently cross-checked against the combination census by member type.
        self.assertEqual(len({r["scenario"] for r in rows}), 6)
        totals = tuple(sum(int(r[key]) for r in rows) for key in ("n", "target", "tight"))
        self.assertEqual(totals, (60000, 55401, 19526))

    def test_station_intervals(self):
        p = .05 / (2 * 3630)
        rows = records(TABLES / "station.csv")
        self.assertEqual(len(rows), 12)
        for row in rows:
            n, k = int(row["n"]), int(row["success"])
            self.assertAlmostEqual(beta.ppf(p, k, n-k+1), float(row["lo"]), places=10)
            self.assertAlmostEqual(beta.ppf(1-p, k+1, n-k), float(row["hi"]), places=10)

    def test_lab_conditions(self):
        bands, splits = records(TABLES / "bands.csv"), records(TABLES / "splits.csv")
        self.assertEqual(len({(r["band"], r["method"]) for r in bands}), 9)
        self.assertEqual(len({r["split"] for r in splits}), 3)
        for r in bands:
            self.assertEqual(int(r["n"]), 24)
            self.assertLessEqual(float(r["median"]), float(r["p90"]))
        for r in splits:
            self.assertEqual(int(r["conditions"]), 24)
            self.assertTrue(0 <= int(r["exact"]) <= 24)


if __name__ == "__main__":
    unittest.main()
