"""Benchmark/CLI tests (Slice B).

Stub-free: when the real `immune` core package is present these run
small real benchmarks; when it is absent they verify the exit-2 /
no-fabrication behaviour and skip the rest gracefully.
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_benchmark():
    spec = importlib.util.spec_from_file_location(
        "immune_benchmark", REPO_ROOT / "bench" / "benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _load_benchmark()


def core_present():
    try:
        bench.load_core()
        return True
    except bench.CoreMissing:
        return False


SMALL = {"n_nodes": 3, "detectors_per_node": 20,
         "self_sample_per_node": 100, "generations": 3,
         "attack_batch": 40, "self_batch": 80,
         "learn_cap_per_generation": 5, "immunity_max_ticks": 5,
         "immunity_batch_per_node": 15}


class TestPureHelpers(unittest.TestCase):
    def test_time_to_immunity(self):
        self.assertEqual(bench.time_to_immunity([0.2, 0.95]), 2)
        self.assertEqual(bench.time_to_immunity([0.9]), 1)
        self.assertIsNone(bench.time_to_immunity([0.1, 0.89]))
        self.assertIsNone(bench.time_to_immunity([]))

    def test_rate_and_mean(self):
        self.assertEqual(bench._rate(1, 4), 0.25)
        self.assertEqual(bench._rate(0, 0), 0.0)
        self.assertEqual(bench._mean([]), 0.0)


class TestCoreMissingBehaviour(unittest.TestCase):
    def test_missing_core_exits_2_and_writes_nothing(self):
        if core_present():
            self.skipTest("core present; missing-core path not applicable")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results.json"
            code = bench.main(["--out", str(out), "--quick"])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists(),
                             "results must never be fabricated")

    def test_cli_missing_core_exits_2(self):
        if core_present():
            self.skipTest("core present; missing-core path not applicable")
        for command in ("demo", "bench"):
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "bin" / "immune"), command],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2, proc.stderr)

    def test_cli_usage_error_exits_1(self):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "bin" / "immune"), "nope"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1)


@unittest.skipUnless(core_present(), "immune core package not present yet")
class TestBenchmarkAgainstRealCore(unittest.TestCase):
    def test_small_run_shape_and_ranges(self):
        results = bench.run_benchmark(seeds=[11], config=SMALL)
        self.assertTrue(results["simulation"])
        self.assertEqual(results["seeds"], [11])
        for label in ("vaccination_on", "vaccination_off"):
            agg = results["conditions"][label]["aggregate"]
            for key in ("detection_rate_by_generation",
                        "static_detection_rate_by_generation",
                        "autoimmune_rate_by_generation",
                        "static_autoimmune_rate_by_generation"):
                self.assertEqual(len(agg[key]), SMALL["generations"])
                for value in agg[key]:
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)
            self.assertEqual(
                len(agg["time_to_immunity_ticks_per_seed"]), 1)
        self.assertIn("vaccination_ablation", results)
        json.dumps(results)  # must be JSON-serialisable

    def test_deterministic_given_seed(self):
        first = bench.run_benchmark(seeds=[11], config=SMALL)
        second = bench.run_benchmark(seeds=[11], config=SMALL)
        self.assertEqual(first, second)

    def test_main_writes_results_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results.json"
            code = bench.main(["--out", str(out), "--quick"])
            self.assertEqual(code, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["benchmark"], "immune-protocol")

    def test_cli_demo_runs(self):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "bin" / "immune"), "demo"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("simulation", proc.stdout.lower())


if __name__ == "__main__":
    unittest.main()
