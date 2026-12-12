#!/usr/bin/env python3
"""Immune Protocol benchmark — simulation only, simulated attacks.

Compares immune nodes (negative-selection detectors + memory, with and
without vaccination) against a static-rule baseline under evolving
(drifting) attack strains. Metrics: detection rate per generation,
autoimmune false-positive rate on self traffic, time-to-immunity after
a new strain appears, and the vaccination on/off ablation.

Honesty rules (CONTRACT.md):
- Results are generated only against the real `immune` core package.
  If the core is missing, this script exits 2 and writes nothing.
  It never fabricates numbers.
- Seeds are fixed by default and recorded in the output.

Exit codes: 0 success, 2 core package missing/incomplete,
1 any other failure.

Usage: python3 bench/benchmark.py [--out PATH] [--seeds 1,2,3] [--quick]
"""

import argparse
import importlib
import inspect
import json
import random
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_SEEDS = [11, 23, 37, 41, 53]
IMMUNITY_THRESHOLD = 0.90

DEFAULT_CONFIG = {
    "n_nodes": 12,
    "detectors_per_node": 60,
    "self_sample_per_node": 300,
    "generations": 6,
    "attack_batch": 200,
    "self_batch": 500,
    "learn_cap_per_generation": 20,
    "new_strain_index": 10,
    "immunity_max_ticks": 20,
    "immunity_batch_per_node": 30,
}


class CoreMissing(Exception):
    """The immune core package (Slice A) is absent or incomplete."""


# ---------------------------------------------------------------- core load

def load_core():
    """Import the core package and verify the contract surface exists."""
    modules = {}
    for name in ("immune.detectors", "immune.node",
                 "immune.attacks", "immune.static_rules"):
        try:
            modules[name] = importlib.import_module(name)
        except ImportError as exc:
            raise CoreMissing(
                f"core package missing: cannot import {name} ({exc}). "
                "Benchmark not run; no results written.") from exc
    required = [
        ("immune.detectors", "Detector"),
        ("immune.detectors", "matches"),
        ("immune.detectors", "generate_detectors"),
        ("immune.node", "Node"),
        ("immune.attacks", "self_traffic"),
        ("immune.attacks", "attack_traffic"),
    ]
    for mod_name, attr in required:
        if not hasattr(modules[mod_name], attr):
            raise CoreMissing(
                f"core package incomplete: {mod_name}.{attr} not found. "
                "Benchmark not run; no results written.")
    return modules


# ------------------------------------------------------------------ adapters
# The contract fixes names but leaves some shapes open (strain argument
# form, static-baseline constructor). These adapters probe the real core
# once and then use it as-is; they never substitute fake behaviour.

def _call_with_supported_kwargs(func, args, kwargs):
    """Call func(*args, **kwargs) dropping kwargs it does not accept."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func(*args, **kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return func(*args, **kwargs)
    supported = {k: v for k, v in kwargs.items() if k in params}
    return func(*args, **supported)


class Core:
    def __init__(self, modules):
        self.detectors_mod = modules["immune.detectors"]
        self.node_mod = modules["immune.node"]
        self.attacks_mod = modules["immune.attacks"]
        self.static_mod = modules["immune.static_rules"]
        self._strain_form = None  # probed lazily

    # -- traffic ------------------------------------------------------
    def self_points(self, rng, n):
        return [tuple(p) for p in self.attacks_mod.self_traffic(rng, n)]

    def _strain_candidates(self, index):
        yield index
        yield f"strain-{index}"
        yield f"strain_{index}"
        yield f"strain{index}"
        # A Strain-like class exported by the core, if any.
        for name in dir(self.attacks_mod):
            obj = getattr(self.attacks_mod, name)
            if inspect.isclass(obj) and "strain" in name.lower():
                for make in (lambda: obj(index),
                             lambda: obj(seed=index),
                             lambda: obj(name=f"strain-{index}"),
                             lambda: obj()):
                    try:
                        yield make()
                    except Exception:
                        continue

    def attack_points(self, rng, n, strain_index):
        """Attack points for a strain/generation index (centre drifts
        with the index, per the contract's mutation model)."""
        if self._strain_form is not None:
            strain = self._strain_form(strain_index)
            return [tuple(p) for p in
                    self.attacks_mod.attack_traffic(rng, n, strain)]
        errors = []
        for candidate in self._strain_candidates(strain_index):
            try:
                points = [tuple(p) for p in self.attacks_mod.attack_traffic(
                    random.Random(999), 4, candidate)]
            except Exception as exc:  # probing: try next form
                errors.append(f"{candidate!r}: {exc}")
                continue
            if not points:
                errors.append(f"{candidate!r}: empty batch")
                continue
            # Remember how to build this form for other indices.
            if isinstance(candidate, int):
                self._strain_form = lambda i: i
            elif isinstance(candidate, str):
                template = candidate.replace(str(strain_index), "{i}", 1)
                self._strain_form = lambda i, t=template: t.format(i=i)
            else:
                cls = type(candidate)
                self._strain_form = lambda i, c=cls: c(i)
            return [tuple(p) for p in
                    self.attacks_mod.attack_traffic(rng, n, candidate)]
        raise RuntimeError(
            "could not call immune.attacks.attack_traffic(rng, n, strain) "
            "with any probed strain form; tried: " + "; ".join(errors))

    # -- nodes ----------------------------------------------------------
    def make_node(self, node_id, self_sample, detector_count, rng):
        detectors = self.detectors_mod.generate_detectors(
            self_sample, detector_count, rng)
        try:
            return self.node_mod.Node(node_id, detectors)
        except TypeError:
            return self.node_mod.Node(str(node_id), detectors)

    def make_static_baseline(self, initial_attack_points):
        """Static rules learned from the initial strain only."""
        mod = self.static_mod
        # Factory functions first.
        for name in ("make_static_rules", "build_static_rules",
                     "train_static_rules", "static_rules", "from_points"):
            func = getattr(mod, name, None)
            if callable(func) and not inspect.isclass(func):
                try:
                    obj = func(initial_attack_points)
                except Exception:
                    continue
                if hasattr(obj, "inspect"):
                    return obj
        # Classes with an inspect method.
        for name in dir(mod):
            cls = getattr(mod, name)
            if not (inspect.isclass(cls) and hasattr(cls, "inspect")):
                continue
            for factory_name in ("from_points", "train", "fit", "learn",
                                 "build"):
                factory = getattr(cls, factory_name, None)
                if callable(factory):
                    try:
                        obj = factory(initial_attack_points)
                    except Exception:
                        continue
                    if hasattr(obj, "inspect"):
                        return obj
            try:
                return cls(initial_attack_points)
            except Exception:
                pass
            try:
                obj = cls()
            except Exception:
                continue
            for method_name in ("train", "fit", "learn", "add_rules",
                                "observe"):
                method = getattr(obj, method_name, None)
                if not callable(method):
                    continue
                try:
                    method(initial_attack_points)
                    return obj
                except Exception:
                    try:
                        for point in initial_attack_points:
                            method(point)
                        return obj
                    except Exception:
                        continue
        raise RuntimeError(
            "could not construct static-rule baseline from "
            "immune.static_rules (no class/factory with inspect found "
            "that accepts initial-strain points)")

    # -- memory / vaccination -------------------------------------------
    @staticmethod
    def memory_cells(node):
        cells = node.memory_cells
        return list(cells() if callable(cells) else cells)

    @staticmethod
    def vaccinate(node, cells):
        try:
            node.vaccinate(cells)
        except TypeError:
            node.vaccinate(list(cells))


# ---------------------------------------------------------------- simulation

def _rate(flagged, total):
    return flagged / total if total else 0.0


def _mean(values):
    return statistics.fmean(values) if values else 0.0


def time_to_immunity(detection_by_tick, threshold=IMMUNITY_THRESHOLD):
    """First tick (1-based) at which detection >= threshold, else None."""
    for tick, rate in enumerate(detection_by_tick, start=1):
        if rate >= threshold:
            return tick
    return None


def _build_nodes(core, cfg, rng):
    nodes = []
    for node_id in range(cfg["n_nodes"]):
        self_sample = core.self_points(
            random.Random(rng.random()), cfg["self_sample_per_node"])
        nodes.append(core.make_node(
            node_id, self_sample, cfg["detectors_per_node"],
            random.Random(rng.random())))
    return nodes


def _broadcast_memory(core, nodes):
    union = []
    seen = set()
    for node in nodes:
        for cell in core.memory_cells(node):
            key = repr(cell)
            if key not in seen:
                seen.add(key)
                union.append(cell)
    for node in nodes:
        core.vaccinate(node, union)


def _learn_flagged(core, nodes, attack_batch, cap):
    for node in nodes:
        learned = 0
        for point in attack_batch:
            if learned >= cap:
                break
            if node.inspect(point):
                node.learn(point)
                learned += 1


def run_seed(core, seed, cfg, vaccination):
    """One paired run: evolving strains + new-strain immunity race."""
    rng = random.Random(seed)
    nodes = _build_nodes(core, cfg, rng)

    # Static baseline: initial strain only, never retrained.
    initial = core.attack_points(
        random.Random(rng.random()), cfg["attack_batch"], 0)
    static = core.make_static_baseline(initial)

    detection, static_detection = [], []
    autoimmune, static_autoimmune = [], []

    for generation in range(cfg["generations"]):
        attack = core.attack_points(
            random.Random(rng.random()), cfg["attack_batch"], generation)
        self_batch = core.self_points(
            random.Random(rng.random()), cfg["self_batch"])

        per_node = [_rate(sum(node.inspect(p) for p in attack), len(attack))
                    for node in nodes]
        detection.append(_mean(per_node))
        static_detection.append(
            _rate(sum(static.inspect(p) for p in attack), len(attack)))
        per_node_fp = [
            _rate(sum(node.inspect(p) for p in self_batch), len(self_batch))
            for node in nodes]
        autoimmune.append(_mean(per_node_fp))
        static_autoimmune.append(
            _rate(sum(static.inspect(p) for p in self_batch),
                  len(self_batch)))

        # Confirmed attacks become memory; optionally vaccinate peers.
        _learn_flagged(core, nodes, attack,
                       cfg["learn_cap_per_generation"])
        if vaccination:
            _broadcast_memory(core, nodes)

    # Time-to-immunity: a new, unseen strain appears. Each tick every
    # node inspects a fresh batch; detection is measured before that
    # tick's learning, then flagged points are learned (and broadcast
    # if vaccination is on).
    detection_by_tick = []
    for _tick in range(cfg["immunity_max_ticks"]):
        rates = []
        batches = []
        for node in nodes:
            batch = core.attack_points(
                random.Random(rng.random()),
                cfg["immunity_batch_per_node"], cfg["new_strain_index"])
            batches.append(batch)
            rates.append(_rate(sum(node.inspect(p) for p in batch),
                               len(batch)))
        detection_by_tick.append(_mean(rates))
        if detection_by_tick[-1] >= IMMUNITY_THRESHOLD:
            break
        for node, batch in zip(nodes, batches):
            learned = 0
            for point in batch:
                if learned >= cfg["learn_cap_per_generation"]:
                    break
                if node.inspect(point):
                    node.learn(point)
                    learned += 1
        if vaccination:
            _broadcast_memory(core, nodes)

    return {
        "seed": seed,
        "vaccination": vaccination,
        "detection_rate_by_generation": detection,
        "static_detection_rate_by_generation": static_detection,
        "autoimmune_rate_by_generation": autoimmune,
        "static_autoimmune_rate_by_generation": static_autoimmune,
        "new_strain_detection_by_tick": detection_by_tick,
        "time_to_immunity_ticks": time_to_immunity(detection_by_tick),
        "final_memory_cells_per_node": [
            len(core.memory_cells(node)) for node in nodes],
    }


def _aggregate(runs, cfg):
    def by_generation(key):
        return [_mean([r[key][g] for r in runs])
                for g in range(cfg["generations"])]

    ttis = [r["time_to_immunity_ticks"] for r in runs]
    reached = [t for t in ttis if t is not None]
    return {
        "detection_rate_by_generation":
            by_generation("detection_rate_by_generation"),
        "static_detection_rate_by_generation":
            by_generation("static_detection_rate_by_generation"),
        "autoimmune_rate_by_generation":
            by_generation("autoimmune_rate_by_generation"),
        "static_autoimmune_rate_by_generation":
            by_generation("static_autoimmune_rate_by_generation"),
        "time_to_immunity_ticks_per_seed": ttis,
        "time_to_immunity_mean_ticks_reached_only":
            _mean(reached) if reached else None,
        "time_to_immunity_reached_seeds": len(reached),
        "time_to_immunity_total_seeds": len(ttis),
    }


def run_benchmark(seeds=None, config=None):
    """Run the full benchmark against the real core. Raises CoreMissing
    if the core package is absent; never fabricates results."""
    seeds = list(DEFAULT_SEEDS if seeds is None else seeds)
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)
    core = Core(load_core())

    conditions = {}
    for vaccination in (True, False):
        runs = [run_seed(core, seed, cfg, vaccination) for seed in seeds]
        conditions["vaccination_on" if vaccination else "vaccination_off"] = {
            "aggregate": _aggregate(runs, cfg),
            "runs": runs,
        }

    on = conditions["vaccination_on"]["aggregate"]
    off = conditions["vaccination_off"]["aggregate"]
    ablation = {
        "final_generation_detection_delta_on_minus_off":
            on["detection_rate_by_generation"][-1]
            - off["detection_rate_by_generation"][-1],
        "final_generation_autoimmune_delta_on_minus_off":
            on["autoimmune_rate_by_generation"][-1]
            - off["autoimmune_rate_by_generation"][-1],
        "time_to_immunity_mean_delta_on_minus_off": (
            on["time_to_immunity_mean_ticks_reached_only"]
            - off["time_to_immunity_mean_ticks_reached_only"]
            if on["time_to_immunity_mean_ticks_reached_only"] is not None
            and off["time_to_immunity_mean_ticks_reached_only"] is not None
            else None),
    }

    return {
        "benchmark": "immune-protocol",
        "simulation": True,
        "note": ("Simulated attacks only. Generated by bench/benchmark.py "
                 "against the real immune core package; see SPEC.md "
                 "Section 8 for honest limits."),
        "seeds": seeds,
        "config": cfg,
        "immunity_threshold": IMMUNITY_THRESHOLD,
        "conditions": conditions,
        "vaccination_ablation": ablation,
    }


def summarise(results):
    lines = ["Immune Protocol benchmark (simulation; simulated attacks)"]
    for label in ("vaccination_on", "vaccination_off"):
        agg = results["conditions"][label]["aggregate"]
        det = ", ".join(f"{v:.3f}"
                        for v in agg["detection_rate_by_generation"])
        fp = ", ".join(f"{v:.3f}"
                       for v in agg["autoimmune_rate_by_generation"])
        lines.append(f"{label}: detection by generation [{det}]")
        lines.append(f"{label}: autoimmune FP by generation [{fp}]")
        lines.append(
            f"{label}: time-to-immunity per seed "
            f"{agg['time_to_immunity_ticks_per_seed']} "
            f"(reached {agg['time_to_immunity_reached_seeds']}/"
            f"{agg['time_to_immunity_total_seeds']})")
    agg = results["conditions"]["vaccination_on"]["aggregate"]
    static = ", ".join(
        f"{v:.3f}" for v in agg["static_detection_rate_by_generation"])
    lines.append(f"static rules: detection by generation [{static}]")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(REPO_ROOT / "bench" /
                                             "results.json"))
    parser.add_argument("--seeds", default=None,
                        help="comma-separated seeds (default fixed set)")
    parser.add_argument("--quick", action="store_true",
                        help="smaller run for smoke-checking")
    args = parser.parse_args(argv)

    seeds = ([int(s) for s in args.seeds.split(",") if s.strip()]
             if args.seeds else None)
    config = None
    if args.quick:
        config = {"n_nodes": 4, "detectors_per_node": 30,
                  "self_sample_per_node": 150, "generations": 3,
                  "attack_batch": 60, "self_batch": 150,
                  "immunity_max_ticks": 8}
        seeds = seeds or [11]

    try:
        results = run_benchmark(seeds=seeds, config=config)
    except CoreMissing as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"error: benchmark failed: {exc}", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(summarise(results))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
