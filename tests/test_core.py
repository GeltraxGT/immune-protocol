"""Core tests for Slice A: detectors, node, attacks, static rules.

Simulation only -- every point here is synthetic.
"""

import random
import unittest

from immune import (
    STRAINS,
    Box,
    Detector,
    Node,
    StaticRules,
    Strain,
    attack_traffic,
    distance,
    generate_detectors,
    get_strain,
    matches,
    self_traffic,
    strain_center,
)
from immune.detectors import DEFAULT_RADIUS


def rate(detector_like, points):
    return sum(detector_like.inspect(p) for p in points) / len(points)


class TestDetectorAndMatches(unittest.TestCase):
    def test_matches_inside_outside_and_boundary(self):
        d = Detector(center=(0.5, 0.5), radius=0.25)
        self.assertTrue(matches(d, (0.5, 0.5)))          # centre
        self.assertTrue(matches(d, (0.75, 0.5)))         # exactly radius: inclusive
        self.assertTrue(matches(d, (0.6, 0.6)))          # inside diagonal
        self.assertFalse(matches(d, (0.76, 0.5)))        # just outside
        self.assertFalse(matches(d, (0.9, 0.9)))

    def test_detector_method_agrees_with_function(self):
        d = Detector(center=(0.1, 0.2, 0.3, 0.4), radius=0.3)
        for point in [(0.1, 0.2, 0.3, 0.4), (0.9, 0.9, 0.9, 0.9), (0.2, 0.2, 0.3, 0.4)]:
            self.assertEqual(d.matches(point), matches(d, point))

    def test_center_coerced_to_float_tuple_and_frozen(self):
        d = Detector(center=[1, 2], radius=1)
        self.assertEqual(d.center, (1.0, 2.0))
        self.assertEqual(d.dim, 2)
        with self.assertRaises(Exception):
            d.radius = 2.0  # frozen dataclass

    def test_invalid_detector_rejected(self):
        with self.assertRaises(ValueError):
            Detector(center=(), radius=0.1)
        with self.assertRaises(ValueError):
            Detector(center=(0.5, float("nan")), radius=0.1)
        with self.assertRaises(ValueError):
            Detector(center=(0.5,), radius=-0.1)
        with self.assertRaises(ValueError):
            Detector(center=(0.5,), radius=float("inf"))

    def test_zero_radius_matches_only_centre(self):
        d = Detector(center=(0.5, 0.5), radius=0.0)
        self.assertTrue(matches(d, (0.5, 0.5)))
        self.assertFalse(matches(d, (0.5001, 0.5)))

    def test_dimension_mismatch_raises(self):
        d = Detector(center=(0.5, 0.5), radius=0.5)
        with self.assertRaises(ValueError):
            matches(d, (0.5, 0.5, 0.5))
        with self.assertRaises(ValueError):
            distance((0.0,), (0.0, 0.0))

    def test_distance_known_values(self):
        self.assertAlmostEqual(distance((0.0, 0.0), (3.0, 4.0)), 5.0)
        self.assertAlmostEqual(distance((0.2, 0.3), (0.2, 0.3)), 0.0)


class TestNegativeSelection(unittest.TestCase):
    def test_generated_detectors_never_match_self(self):
        rng = random.Random(42)
        self_points = self_traffic(rng, 300)
        detectors = generate_detectors(self_points, 60, rng)
        self.assertEqual(len(detectors), 60)
        for detector in detectors:
            for point in self_points:
                self.assertFalse(
                    matches(detector, point),
                    f"detector {detector} matches self point {point}",
                )

    def test_never_matches_self_across_seeds_radii_and_dims(self):
        for seed in (0, 1, 7):
            for radius in (0.05, 0.12, 0.25):
                rng = random.Random(seed)
                self_points = self_traffic(rng, 120)
                detectors = generate_detectors(self_points, 25, rng, radius=radius)
                self.assertTrue(all(d.radius == radius for d in detectors))
                self.assertFalse(
                    any(matches(d, p) for d in detectors for p in self_points)
                )

    def test_node_with_only_detectors_flags_no_training_self(self):
        rng = random.Random(3)
        self_points = self_traffic(rng, 200)
        node = Node("n", generate_detectors(self_points, 50, rng))
        self.assertEqual(rate(node, self_points), 0.0)

    def test_deterministic_given_seed(self):
        def build(seed):
            rng = random.Random(seed)
            return generate_detectors(self_traffic(rng, 100), 20, rng)

        self.assertEqual(build(99), build(99))
        self.assertNotEqual(build(99), build(100))

    def test_no_global_rng_state_touched(self):
        random.seed(1234)
        before = random.random()
        random.seed(1234)
        rng = random.Random(5)
        generate_detectors(self_traffic(rng, 50), 10, rng)
        self.assertEqual(random.random(), before)

    def test_count_zero_and_empty_self(self):
        rng = random.Random(0)
        self.assertEqual(generate_detectors([(0.5,) * 4], 0, rng), [])
        detectors = generate_detectors([], 5, rng)  # dim defaults to 4
        self.assertEqual(len(detectors), 5)
        self.assertTrue(all(d.dim == 4 for d in detectors))
        detectors2 = generate_detectors([], 5, random.Random(0), dim=2)
        self.assertTrue(all(d.dim == 2 for d in detectors2))

    def test_centers_within_bounds(self):
        rng = random.Random(11)
        detectors = generate_detectors(
            [(0.5, 0.5)], 30, rng, radius=0.05, bounds=(0.2, 0.8)
        )
        for d in detectors:
            self.assertTrue(all(0.2 <= c <= 0.8 for c in d.center))

    def test_per_dimension_bounds(self):
        rng = random.Random(11)
        detectors = generate_detectors(
            [(0.5, 0.5)], 30, rng, radius=0.02,
            bounds=[(0.0, 0.1), (0.9, 1.0)],
        )
        for d in detectors:
            self.assertTrue(0.0 <= d.center[0] <= 0.1)
            self.assertTrue(0.9 <= d.center[1] <= 1.0)

    def test_impossible_request_fails_loudly(self):
        # Self points tile the whole space and the radius is huge: no
        # candidate can survive negative selection.
        rng = random.Random(0)
        grid = [(x / 4, y / 4) for x in range(5) for y in range(5)]
        with self.assertRaises(RuntimeError):
            generate_detectors(grid, 5, rng, radius=0.9, max_attempts=200)

    def test_invalid_arguments(self):
        rng = random.Random(0)
        with self.assertRaises(ValueError):
            generate_detectors([(0.5, 0.5), (0.5,)], 1, rng)   # ragged self
        with self.assertRaises(ValueError):
            generate_detectors([(0.5, 0.5)], -1, rng)
        with self.assertRaises(ValueError):
            generate_detectors([(0.5, 0.5)], 1, rng, radius=-1)
        with self.assertRaises(ValueError):
            generate_detectors([(0.5, 0.5)], 1, rng, dim=3)
        with self.assertRaises(ValueError):
            generate_detectors([(0.5, 0.5)], 1, rng, bounds=(0.9, 0.1))
        with self.assertRaises(ValueError):
            generate_detectors([(0.5, 0.5)], 1, rng, bounds=[(0.0, 1.0)])


class TestNodeMemoryAndVaccination(unittest.TestCase):
    def make_node(self, node_id="n1", seed=42, detectors=60):
        rng = random.Random(seed)
        self_points = self_traffic(rng, 300)
        return Node(node_id, generate_detectors(self_points, detectors, rng))

    def test_inspect_flags_detector_match_only(self):
        node = Node("x", [Detector(center=(0.9, 0.9), radius=0.1)])
        self.assertTrue(node.inspect((0.9, 0.85)))
        self.assertFalse(node.inspect((0.1, 0.1)))
        self.assertEqual(node.explain((0.9, 0.85)), "detector")
        self.assertIsNone(node.explain((0.1, 0.1)))

    def test_learn_then_recognise_attack_and_variants(self):
        node = Node("x", [])  # no detectors: memory alone must do it
        attack = (0.8, 0.8, 0.8, 0.8)
        self.assertFalse(node.inspect(attack))
        self.assertTrue(node.learn(attack))
        self.assertTrue(node.inspect(attack))
        self.assertEqual(node.explain(attack), "memory")
        # A nearby variant (drifted strain) is also recognised...
        self.assertTrue(node.inspect((0.85, 0.78, 0.82, 0.79)))
        # ...but a far-away point is not.
        self.assertFalse(node.inspect((0.1, 0.1, 0.1, 0.1)))

    def test_learn_dedupes_covered_points(self):
        node = Node("x", [])
        self.assertTrue(node.learn((0.8, 0.8)))
        self.assertFalse(node.learn((0.81, 0.79)))   # already covered
        self.assertEqual(len(node.memory_cells), 1)
        self.assertTrue(node.learn((0.1, 0.1)))      # genuinely new
        self.assertEqual(len(node.memory_cells), 2)

    def test_memory_checked_before_detectors(self):
        point = (0.8, 0.8)
        node = Node("x", [Detector(center=point, radius=0.3)])
        node.learn(point)
        self.assertEqual(node.explain(point), "memory")

    def test_vaccination_spreads_immunity(self):
        donor = self.make_node("donor")
        attack = attack_traffic(random.Random(1), 100, "alpha")
        for point in attack[:5]:
            donor.learn(point)
        self.assertGreater(rate(donor, attack), 0.8)

        recipient = self.make_node("recipient", seed=7)
        before = rate(recipient, attack)
        added = recipient.vaccinate(donor.memory_cells)
        self.assertEqual(added, len(donor.memory_cells))
        after = rate(recipient, attack)
        self.assertGreater(after, before)
        self.assertGreater(after, 0.8)
        # Recipient now holds exactly the donor's cells.
        self.assertEqual(set(recipient.memory_cells), set(donor.memory_cells))

    def test_vaccination_idempotent_and_accepts_bare_points(self):
        node = Node("x", [])
        cells = [Detector(center=(0.8, 0.8), radius=0.2)]
        self.assertEqual(node.vaccinate(cells), 1)
        self.assertEqual(node.vaccinate(cells), 0)       # second dose: no-op
        self.assertEqual(len(node.memory_cells), 1)
        self.assertEqual(node.vaccinate([(0.1, 0.1)]), 1)  # bare point wrapped
        self.assertTrue(node.inspect((0.1, 0.1)))

    def test_initial_memory_in_constructor(self):
        node = Node("x", [], memory=[(0.8, 0.8), Detector(center=(0.1, 0.1), radius=0.1)])
        self.assertEqual(len(node.memory_cells), 2)
        self.assertTrue(node.inspect((0.8, 0.8)))
        self.assertTrue(node.inspect((0.1, 0.1)))

    def test_memory_cells_snapshot_is_immutable(self):
        node = Node("x", [])
        node.learn((0.8, 0.8))
        snapshot = node.memory_cells
        self.assertIsInstance(snapshot, tuple)
        node.learn((0.1, 0.1))
        self.assertEqual(len(snapshot), 1)          # snapshot unchanged
        self.assertEqual(len(node.memory_cells), 2)

    def test_memory_improves_detection_of_seen_strain(self):
        node = self.make_node()
        attack = attack_traffic(random.Random(2), 200, "beta")
        before = rate(node, attack)
        node.learn(attack[0])
        after = rate(node, attack)
        self.assertGreater(after, before)
        self.assertGreater(after, 0.8)

    def test_autoimmune_risk_learning_self_flags_self(self):
        # Honest limit, pinned by test: memory does not verify hostility.
        node = Node("x", [])
        node.learn((0.35, 0.35, 0.35, 0.35))  # centre of self traffic
        fresh_self = self_traffic(random.Random(4), 200)
        self.assertGreater(rate(node, fresh_self), 0.5)

    def test_node_rejects_non_detector_repertoire(self):
        with self.assertRaises(TypeError):
            Node("x", [(0.5, 0.5)])


class TestAttacks(unittest.TestCase):
    def test_points_in_unit_hypercube(self):
        rng = random.Random(0)
        for points in (
            self_traffic(rng, 200),
            attack_traffic(rng, 200, "alpha"),
            attack_traffic(rng, 200, "gamma", tick=500),  # long drift, reflected
        ):
            self.assertTrue(all(0.0 <= c <= 1.0 for p in points for c in p))
            self.assertTrue(all(len(p) == 4 for p in points))

    def test_deterministic_given_seed(self):
        self.assertEqual(
            self_traffic(random.Random(8), 50), self_traffic(random.Random(8), 50)
        )
        self.assertEqual(
            attack_traffic(random.Random(8), 50, "beta", tick=10),
            attack_traffic(random.Random(8), 50, "beta", tick=10),
        )
        self.assertNotEqual(
            self_traffic(random.Random(8), 50), self_traffic(random.Random(9), 50)
        )

    def test_no_global_rng_state_touched(self):
        random.seed(777)
        expected = random.random()
        random.seed(777)
        self_traffic(random.Random(1), 100)
        attack_traffic(random.Random(1), 100, "alpha", tick=30)
        self.assertEqual(random.random(), expected)

    def test_strain_selectors_agree(self):
        # Generation 0 of the alpha lineage is alpha itself.
        by_name = attack_traffic(random.Random(6), 20, "alpha")
        by_generation = attack_traffic(random.Random(6), 20, 0)
        by_object = attack_traffic(random.Random(6), 20, STRAINS["alpha"])
        self.assertEqual(by_name, by_generation)
        self.assertEqual(by_name, by_object)
        with self.assertRaises(ValueError):
            get_strain("omega")
        with self.assertRaises(ValueError):
            get_strain(-1)

    def test_integer_strain_is_drifting_generation(self):
        # Higher generations have mutated further from the initial strain;
        # a large generation is effectively a new strain (benchmark model).
        gen0 = strain_center(0)
        gen5 = strain_center(5)
        gen10 = strain_center(10)
        self.assertGreater(distance(gen0, gen5), 0.15)
        self.assertGreater(distance(gen0, gen10), distance(gen0, gen5))
        self.assertGreater(distance(gen5, gen10), 0.15)
        self.assertEqual(get_strain(3).name, "alpha-gen3")

    def test_strains_are_distinct_and_away_from_self(self):
        centers = [strain_center(name) for name in STRAINS]
        for i, a in enumerate(centers):
            self.assertGreater(distance(a, (0.35,) * 4), 0.4)
            for b in centers[i + 1:]:
                self.assertGreater(distance(a, b), 0.3)

    def test_strain_drifts_over_time(self):
        strain = get_strain("alpha")
        start = strain.center_at(0)
        later = strain.center_at(40)
        self.assertNotEqual(start, later)
        # Movement follows the drift vector (before any wall reflection).
        for c0, c1, d in zip(start, later, strain.drift):
            self.assertAlmostEqual(c1 - c0, d * 40, places=9)
        self.assertGreater(distance(start, later), DEFAULT_RADIUS)

    def test_attack_traffic_mean_follows_drift(self):
        n = 2000
        early = attack_traffic(random.Random(13), n, "alpha", tick=0)
        late = attack_traffic(random.Random(13), n, "alpha", tick=40)
        mean = lambda pts: tuple(sum(p[i] for p in pts) / n for i in range(4))
        self.assertGreater(distance(mean(early), mean(late)), 0.15)
        self.assertLess(distance(mean(late), strain_center("alpha", tick=40)), 0.03)

    def test_drift_reflects_instead_of_pinning(self):
        strain = Strain(name="t", center=(0.95, 0.5), drift=(0.07, 0.0), spread=0.0)
        centers = [strain.center_at(t)[0] for t in range(8)]
        self.assertTrue(all(0.0 <= c <= 1.0 for c in centers))
        self.assertEqual(len(set(centers)), len(centers))  # keeps moving

    def test_zero_spread_strain_is_exact_centre(self):
        strain = Strain(name="t", center=(0.8, 0.2), drift=(0.01, -0.01), spread=0.0)
        points = attack_traffic(random.Random(0), 3, strain, tick=5, dim=2)
        self.assertTrue(all(p == strain.center_at(5) for p in points))

    def test_custom_dim(self):
        self.assertTrue(all(len(p) == 2 for p in self_traffic(random.Random(0), 10, dim=2)))
        self.assertTrue(
            all(len(p) == 6 for p in attack_traffic(random.Random(0), 10, "beta", dim=6))
        )
        with self.assertRaises(ValueError):
            attack_traffic(random.Random(0), 10, STRAINS["beta"], dim=2)

    def test_invalid_arguments(self):
        rng = random.Random(0)
        with self.assertRaises(ValueError):
            self_traffic(rng, -1)
        with self.assertRaises(ValueError):
            attack_traffic(rng, 10, "alpha", tick=-1)
        with self.assertRaises(ValueError):
            Strain(name="bad", center=(1.5, 0.5), drift=(0.0, 0.0))
        self.assertEqual(self_traffic(rng, 0), [])
        self.assertEqual(attack_traffic(rng, 0, "alpha"), [])


class TestStaticRules(unittest.TestCase):
    def learn_alpha(self):
        initial = attack_traffic(random.Random(21), 200, "alpha", tick=0)
        return StaticRules.from_initial_strain(initial)

    def test_box_contains_inclusive(self):
        box = Box(low=(0.2, 0.2), high=(0.4, 0.4))
        self.assertTrue(box.contains((0.2, 0.4)))
        self.assertTrue(box.contains((0.3, 0.3)))
        self.assertFalse(box.contains((0.41, 0.3)))
        with self.assertRaises(ValueError):
            Box(low=(0.5, 0.5), high=(0.4, 0.6))

    def test_learns_initial_strain_and_flags_it(self):
        static = self.learn_alpha()
        same_strain = attack_traffic(random.Random(22), 300, "alpha", tick=0)
        self.assertGreater(rate(static, same_strain), 0.9)
        self.assertEqual(static.explain(strain_center("alpha")), "static")

    def test_does_not_flag_self_or_other_strain(self):
        static = self.learn_alpha()
        self.assertEqual(rate(static, self_traffic(random.Random(23), 300)), 0.0)
        other = attack_traffic(random.Random(23), 300, "beta", tick=0)
        self.assertLess(rate(static, other), 0.05)

    def test_drift_defeats_static_rules(self):
        static = self.learn_alpha()
        early = rate(static, attack_traffic(random.Random(24), 300, "alpha", tick=0))
        late = rate(static, attack_traffic(random.Random(24), 300, "alpha", tick=60))
        self.assertGreater(early, 0.9)
        self.assertLess(late, 0.1)
        self.assertLess(late, early)

    def test_static_rules_never_adapt(self):
        static = self.learn_alpha()
        attack = attack_traffic(random.Random(25), 100, "beta")
        before = rate(static, attack)
        self.assertFalse(static.learn(attack[0]))
        self.assertEqual(static.vaccinate([Detector(center=attack[0], radius=0.5)]), 0)
        self.assertEqual(static.memory_cells, ())
        self.assertEqual(rate(static, attack), before)

    def test_margin_expands_box(self):
        points = [(0.5, 0.5), (0.6, 0.4)]
        tight = StaticRules.from_initial_strain(points, margin=0.0)
        wide = StaticRules.from_initial_strain(points, margin=0.1)
        self.assertFalse(tight.inspect((0.65, 0.5)))
        self.assertTrue(wide.inspect((0.65, 0.5)))
        self.assertEqual(len(wide.boxes), 1)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            StaticRules.from_initial_strain([])
        with self.assertRaises(ValueError):
            StaticRules.from_initial_strain([(0.5, 0.5)], margin=-0.1)
        with self.assertRaises(TypeError):
            StaticRules([(0.0, 0.0)])


class TestEndToEndSimulation(unittest.TestCase):
    """The story the benchmark will quantify, pinned qualitatively."""

    def test_memory_and_vaccination_beat_static_under_drift(self):
        rng = random.Random(42)
        self_points = self_traffic(rng, 300)
        node = Node("a", generate_detectors(self_points, 80, rng))
        static = StaticRules.from_initial_strain(
            attack_traffic(random.Random(31), 200, "alpha", tick=0)
        )

        # The node is re-exposed as the strain drifts and learns each
        # confirmed attack (memory alone, like a static signature, would
        # be left behind by drift -- adaptation is the re-learning loop).
        # A peer that was never attacked is then vaccinated with the
        # accumulated memory.
        for tick in range(0, 51, 10):
            node.learn(
                attack_traffic(random.Random(32 + tick), 1, "alpha", tick=tick)[0]
            )
        peer_rng = random.Random(43)
        peer = Node("b", generate_detectors(self_traffic(peer_rng, 300), 80, peer_rng))
        peer.vaccinate(node.memory_cells)

        drifted = attack_traffic(random.Random(33), 300, "alpha", tick=55)
        self.assertGreater(rate(node, drifted), rate(static, drifted))
        self.assertGreater(rate(peer, drifted), rate(static, drifted))

        # Autoimmune cost on fresh self traffic stays small for all three.
        fresh_self = self_traffic(random.Random(34), 500)
        for system in (node, peer, static):
            self.assertLess(rate(system, fresh_self), 0.05)

    def test_full_pipeline_deterministic(self):
        def run(seed):
            rng = random.Random(seed)
            node = Node("n", generate_detectors(self_traffic(rng, 200), 40, rng))
            node.learn(attack_traffic(rng, 1, "gamma")[0])
            return (
                node.memory_cells,
                [node.inspect(p) for p in attack_traffic(rng, 50, "gamma", tick=10)],
            )

        self.assertEqual(run(2026), run(2026))


if __name__ == "__main__":
    unittest.main()
