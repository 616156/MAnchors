"""Synthetic pruning regressions; no NLP/image models or datasets required."""

import contextlib
import copy
import io
import itertools
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchorx import anchor_base, anchor_pruning


def normalized(value):
    """Compare nested explanation dictionaries, including example arrays."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: normalized(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalized(item) for item in value]
    return value


def coverage_grid(n_features):
    return np.array(list(itertools.product((0, 1), repeat=n_features)))


def original_anchor(n_features):
    # Deliberately stale statistics must not survive in a shortened rule.
    return {
        "feature": list(range(n_features)),
        "mean": [0.99] * n_features,
        "precision": [0.99] * n_features,
        "coverage": [0.01] * n_features,
        "examples": [{"covered": np.array([[-999]])}] * n_features,
        "all_precision": 0,
        "num_preds": 123,
        "custom": {"preserve": [1, 2]},
    }


class ConditionalSampler:
    """Record conditioning sets; each returned row identifies its true source."""

    def __init__(self, n_features, required=(), agreement=None):
        self.n_features = n_features
        self.required = set(required)
        self.agreement = agreement
        self.calls = []

    def __call__(self, present, n_samples, compute_labels=True):
        present = tuple(present)
        self.calls.append((present, n_samples, compute_labels))
        if not compute_labels:
            data = np.resize(coverage_grid(self.n_features),
                             (n_samples, self.n_features))
            return data.copy(), data, np.array([])
        data = np.zeros((n_samples, self.n_features), dtype=int)
        data[:, list(present)] = 1
        if self.agreement is None:
            labels = np.full(n_samples, int(self.required.issubset(present)))
        else:
            labels = np.asarray(self.agreement(present, n_samples), dtype=int)
        raw = np.column_stack((data, labels))
        return raw, data, labels

    @property
    def labeled_samples(self):
        return sum(n for _, n, labeled in self.calls if labeled)


class PruningTests(unittest.TestCase):
    def prune(self, sampler, anchor=None, **kwargs):
        if anchor is None:
            anchor = original_anchor(sampler.n_features)
        return anchor_pruning.prune_final_anchor(
            sampler, anchor, coverage_grid(sampler.n_features),
            threshold=kwargs.pop("threshold", 0.9), **kwargs)

    def test_deletes_only_redundant_predicates_using_fresh_samples(self):
        sampler = ConditionalSampler(3, required={0})
        original = original_anchor(3)
        before = normalized(copy.deepcopy(original))
        result, info = self.prune(sampler, original)
        self.assertEqual(result["feature"], [0])
        self.assertEqual(info["removed_features"], [1, 2])
        self.assertGreater(info["final_precision"], 0.9)
        self.assertEqual(info["extra_samples"], sampler.labeled_samples)
        self.assertEqual(result["num_preds"], 123 + sampler.labeled_samples)
        self.assertEqual(normalized(original), before)
        self.assertIsNot(result["custom"], original["custom"])
        self.assertTrue(all(len(present) < 3 for present, _, _ in sampler.calls))

    def test_stronger_rule_success_cannot_certify_weaker_rule(self):
        sampler = ConditionalSampler(2, required={0, 1})
        result, info = self.prune(sampler)
        self.assertEqual(result["feature"], [0, 1])
        self.assertEqual({call[0] for call in sampler.calls}, {(0,), (1,)})
        self.assertTrue(all(candidate["status"] == "rejected"
                            for candidate in info["candidates"]))
        self.assertIsNone(info["final_lower_bound"])

    def test_restarts_after_each_deletion_instead_of_deleting_jointly(self):
        sampler = ConditionalSampler(
            3, agreement=lambda present, n: np.full(
                n, bool({0, 1}.intersection(present))))
        result, info = self.prune(sampler)
        self.assertEqual(result["feature"], [1])
        accepted = [entry["features"] for entry in info["candidates"]
                    if entry["status"] == "accepted"]
        self.assertEqual(accepted, [[1, 2], [1]])
        self.assertEqual(info["stop_reason"], "min_predicates")

    def test_rebuilds_prefix_statistics_coverage_and_examples(self):
        sampler = ConditionalSampler(3, required={0, 2})
        result, info = self.prune(sampler, min_predicates=2)
        self.assertEqual(result["feature"], [0, 2])
        self.assertEqual(result["precision"], [0.0, 1.0])
        self.assertEqual(result["mean"], result["precision"])
        self.assertEqual(result["coverage"], [0.5, 0.25])
        self.assertEqual(info["prefix_samples"], 100)
        self.assertEqual(info["extra_samples"], sampler.labeled_samples)
        self.assertEqual(len(result["examples"]), 2)
        for index, examples in enumerate(result["examples"]):
            expected = [1, 0, int(index == 1), int(index == 1)]
            np.testing.assert_array_equal(
                examples["covered"], np.tile(expected, (10, 1)))
            category = "covered_true" if index == 1 else "covered_false"
            self.assertEqual(len(examples[category]), 10)

    def test_exact_matching_prefix_samples_can_be_reused(self):
        sampler = ConditionalSampler(3, required={0, 2})
        result, info = self.prune(sampler)
        self.assertEqual(result["feature"], [0, 2])
        self.assertEqual(result["precision"], [0.0, 1.0])
        # The unsuccessful later attempt (0,) also supplies prefix statistics.
        self.assertEqual(info["prefix_samples"], 0)

    def test_equal_precision_keeps_predicates_and_finishes_every_test(self):
        sampler = ConditionalSampler(
            2, agreement=lambda present, n: np.arange(n) % 2)
        result, info = self.prune(
            sampler, threshold=0.5, batch_size=20,
            max_samples_per_candidate=100, max_samples_total=150)
        self.assertEqual(result["feature"], [0, 1])
        self.assertEqual(sampler.labeled_samples, 200)
        self.assertEqual(info["extra_samples"], 200)
        self.assertEqual(info["stop_reason"], "no_further_deletion")
        self.assertEqual([entry["n_samples"] for entry in info["candidates"]],
                         [100, 100])
        self.assertTrue(all(entry["status"] == "rejected"
                            for entry in info["candidates"]))

    def test_precision_strictly_above_threshold_deletes_with_100_samples(self):
        def agreement(present, n):
            successes = 95 if present == (1,) else 96
            return np.arange(n) < successes

        sampler = ConditionalSampler(2, agreement=agreement)
        result, info = self.prune(sampler, threshold=0.95)
        self.assertEqual(result["feature"], [0])
        self.assertEqual(result["precision"], [0.96])
        self.assertEqual(info["final_precision"], 0.96)
        self.assertEqual([entry["n_samples"] for entry in info["candidates"]],
                         [100, 100])
        self.assertEqual([entry["status"] for entry in info["candidates"]],
                         ["rejected", "accepted"])
        self.assertLess(info["final_lower_bound"], 0.95)

    def test_precision_of_one_keeps_predicates_at_threshold_one(self):
        result, info = self.prune(ConditionalSampler(2), threshold=1.0)
        self.assertEqual(result["feature"], [0, 1])
        self.assertTrue(all(entry["status"] == "rejected"
                            for entry in info["candidates"]))

    def test_pruning_can_exceed_previous_5000_sample_limit(self):
        sampler = ConditionalSampler(51, required=range(51))
        result, info = anchor_pruning.prune_final_anchor(
            sampler, original_anchor(51), np.ones((1, 51)), threshold=0.95)
        self.assertEqual(result["feature"], list(range(51)))
        self.assertEqual(len(info["candidates"]), 51)
        self.assertEqual(info["extra_samples"], 5100)
        self.assertEqual(sampler.labeled_samples, 5100)
        self.assertEqual(result["num_preds"], 123 + 5100)

    def test_prefix_rebuild_is_counted_without_a_total_limit(self):
        sampler = ConditionalSampler(4, required={0, 2, 3})
        result, info = self.prune(
            sampler, min_predicates=3, batch_size=100,
            max_samples_per_candidate=100, max_samples_total=1)
        self.assertEqual(result["feature"], [0, 2, 3])
        self.assertEqual(info["prefix_samples"], 200)
        self.assertEqual(info["extra_samples"], 400)
        self.assertEqual(sampler.labeled_samples, 400)
        self.assertEqual(result["precision"], [0.0, 0.0, 1.0])

    def test_legacy_total_budget_does_not_disable_pruning(self):
        for total in (None, 0, -1, 100):
            with self.subTest(total=total):
                sampler = ConditionalSampler(3)
                original = original_anchor(3)
                result, info = self.prune(
                    sampler, original, max_samples_total=total)
                self.assertEqual(result["feature"], [2])
                self.assertEqual(info["extra_samples"], 200)
                self.assertEqual(sampler.labeled_samples, 200)
                self.assertEqual(info["stop_reason"], "min_predicates")

    def test_prefix_samples_respect_candidate_size_when_batch_is_larger(self):
        sampler = ConditionalSampler(3, required={0, 2})
        result, info = self.prune(
            sampler, min_predicates=2, batch_size=1000,
            max_samples_per_candidate=25)
        self.assertEqual(result["feature"], [0, 2])
        self.assertEqual(info["prefix_samples"], 25)
        self.assertTrue(all(n == 25 for _, n, _ in sampler.calls))

    def test_single_predicate_requires_no_sampling(self):
        sampler = ConditionalSampler(1)
        result, info = self.prune(sampler)
        self.assertEqual(result["feature"], [0])
        self.assertEqual(info["stop_reason"], "min_predicates")
        self.assertEqual(sampler.calls, [])

    def test_seed_reproduces_sampling_decisions_and_examples(self):
        def run():
            np.random.seed(41)
            sampler = ConditionalSampler(
                3, agreement=lambda present, n: (
                    np.random.random(n) < (0.99 if 0 in present else 0.1)))
            result, info = self.prune(sampler)
            info.pop("elapsed_seconds")
            return normalized((result, info)), sampler.calls
        self.assertEqual(run(), run())

    def test_custom_candidate_count_is_fully_sampled_across_batches(self):
        sampler = ConditionalSampler(4, required={0, 1, 2, 3})
        _, info = self.prune(sampler, delta=0.03, batch_size=30,
                             max_samples_per_candidate=95)
        self.assertEqual([n for _, n, _ in sampler.calls], [30, 30, 30, 5] * 4)
        self.assertEqual([entry["n_samples"] for entry in info["candidates"]],
                         [95] * 4)
        budget = info["confidence_budget"]
        self.assertEqual(budget["max_checks_per_candidate"], 1)
        max_checks = (budget["max_candidates"] *
                      budget["max_checks_per_candidate"])
        self.assertLessEqual(
            2 * max_checks * budget["one_sided_error_per_check"],
            0.03 + 1e-12)

    def test_invalid_options_fail_before_prediction(self):
        for options in ({"delta": 0}, {"threshold": float("nan")},
                        {"batch_size": 0}, {"max_samples_per_candidate": 1.5},
                        {"min_predicates": 0}):
            with self.subTest(options=options):
                sampler = ConditionalSampler(3)
                with self.assertRaises(ValueError):
                    self.prune(sampler, **options)
                self.assertEqual(sampler.calls, [])


class SearchIntegrationTests(unittest.TestCase):
    def search(self, sampler, **kwargs):
        options = dict(
            desired_confidence=0.9, epsilon=1.0, batch_size=100,
            beam_size=2, min_samples_start=50, coverage_samples=64,
            stop_on_first=True)
        options.update(kwargs)
        with contextlib.redirect_stdout(io.StringIO()):
            return anchor_base.AnchorBaseBeam.anchor_beam(sampler, **options)

    def test_default_enabled_matches_explicit_enabled(self):
        first = ConditionalSampler(2, required={0, 1})
        second = ConditionalSampler(2, required={0, 1})
        with mock.patch.object(
                anchor_pruning, "prune_final_anchor",
                wraps=anchor_pruning.prune_final_anchor) as helper:
            np.random.seed(12)
            default = self.search(first)
            np.random.seed(12)
            enabled = self.search(second, prune=True)
        self.assertEqual(helper.call_count, 2)
        self.assertEqual(helper.call_args.kwargs["max_samples_per_candidate"], 100)
        self.assertIsNone(helper.call_args.kwargs["max_samples_total"])
        # Timing is the only nondeterministic metadata.
        default[0]["prune_info"].pop("elapsed_seconds")
        enabled[0]["prune_info"].pop("elapsed_seconds")
        self.assertEqual(normalized(default), normalized(enabled))
        self.assertEqual(first.calls, second.calls)
        self.assertIn("prune_info", default[0])

    def test_explicit_disabled_has_no_pruning_calls_or_metadata(self):
        with mock.patch.object(anchor_pruning, "prune_final_anchor") as helper:
            disabled = self.search(
                ConditionalSampler(2, required={0, 1}), prune=False)
        helper.assert_not_called()
        self.assertNotIn("prune_info", disabled[0])

    def test_memory_hit_prunes_output_but_preserves_memory_summary(self):
        memory = [0, 2, {0: [], 1: [(0, 1, 2)]}, {},
                  {0: [], 1: [(0, 1, 2)]}]
        original = copy.deepcopy(memory)
        options = dict(flag=True, ustate=memory,
                       mapping={0: [0], 1: [1], 2: [2]})
        np.random.seed(7)
        unpruned, unpruned_state = self.search(
            ConditionalSampler(3, required={0}), prune=False, **options)
        sampler = ConditionalSampler(3, required={0})
        np.random.seed(7)
        pruned, pruned_state = self.search(sampler, prune=True, **options)
        self.assertEqual(unpruned["feature"], [0, 1, 2])
        self.assertEqual(pruned["feature"], [0])
        self.assertEqual(memory, original)
        self.assertEqual(pruned_state, unpruned_state)
        self.assertEqual(pruned["num_preds"], sampler.labeled_samples)

    def test_normal_search_also_applies_pruning(self):
        with mock.patch.object(
                anchor_pruning, "prune_final_anchor",
                wraps=anchor_pruning.prune_final_anchor) as helper:
            explanation, _ = self.search(
                ConditionalSampler(2, required={0, 1}), prune=True, flag=False)
        helper.assert_called_once()
        self.assertCountEqual(explanation["feature"], [0, 1])
        self.assertEqual(explanation["prune_info"]["removed_features"], [])

    def test_fallback_does_not_invoke_pruning(self):
        with mock.patch.object(anchor_pruning, "prune_final_anchor") as helper:
            explanation, _ = self.search(
                ConditionalSampler(2, required={0, 1}), prune=True,
                max_anchor_size=1)
        helper.assert_not_called()
        self.assertEqual(explanation["prune_info"]["stop_reason"],
                         "fallback_not_eligible")
        self.assertEqual(explanation["prune_info"]["extra_samples"], 0)

    def test_unconditional_anchor_keeps_pair_return_interface(self):
        with mock.patch.object(anchor_pruning, "prune_final_anchor") as helper:
            explanation, memory = self.search(
                ConditionalSampler(2), prune=True, min_samples_start=1000)
        helper.assert_not_called()
        self.assertEqual(explanation["feature"], [])
        self.assertEqual(explanation["prune_info"]["stop_reason"], "empty_rule")
        self.assertEqual(memory[4], [])


if __name__ == "__main__":
    unittest.main()
