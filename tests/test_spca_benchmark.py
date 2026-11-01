"""Independent checks for benchmark preprocessing, metrics and comparison rules.

Optional dependencies: tools/requirements-spca.txt. No timing assertions.
"""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "benchmark_spca", Path(__file__).resolve().parents[1] / "tools/benchmark_spca.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class BenchmarkTests(unittest.TestCase):
    def test_axis_projection_has_known_error(self):
        train = np.diag([3., 2., 1.])
        test = np.array([[2., 1., 0.], [0., 0., 3.]])
        b = np.array([[2., 0.], [0., 0.], [0., 0.]])
        result = benchmark.quality(train, test, b)
        self.assertEqual(result["span_rank"], 1)
        self.assertEqual(result["supports"], [1, 0])
        self.assertAlmostEqual(result["train_relative_error"], 5 / 14)
        self.assertAlmostEqual(result["test_relative_error"], 10 / 14)
        self.assertEqual(result["zero_components"], 1)

    def test_zero_and_duplicate_columns(self):
        x = np.eye(3)
        result = benchmark.quality(x, x, np.zeros((3, 2)))
        self.assertEqual(result["train_relative_error"], 1)
        self.assertEqual(result["span_rank"], 0)
        duplicated = benchmark.quality(x, x, np.array([[1., -3.], [0., 0.], [0., 0.]]))
        self.assertEqual(duplicated["span_rank"], 1)
        self.assertAlmostEqual(duplicated["train_variance_fraction"], 1 / 3)

    def test_metrics_ignore_loading_scale_and_sign(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(12, 4))
        b = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 0.]])
        first = benchmark.quality(x, x, b)
        second = benchmark.quality(x, x, b * np.array([-7., .2]))
        self.assertEqual(first["nnz"], second["nnz"])
        self.assertAlmostEqual(first["test_relative_error"], second["test_relative_error"])

    def test_preprocessing_uses_training_statistics(self):
        x = np.array([[1., 5.], [2., 5.], [3., 5.], [100., 5.]])
        indices = np.random.default_rng(8).permutation(4)
        train, test = benchmark.prepare_data(x, 8)
        original = x[indices[1:]]
        mean, scale = original.mean(axis=0), original.std(axis=0)
        scale[scale == 0] = 1
        np.testing.assert_allclose(train.mean(axis=0), 0, atol=1e-15)
        np.testing.assert_allclose(test, (x[indices[:1]] - mean) / scale)
        self.assertTrue(np.isfinite(train).all())

    def test_matching_uses_sparsity_and_labels_mismatch(self):
        base = dict(dataset="fixture", seed=0, runs=1, usable_runs=1,
                    fit_seconds=1., test_relative_error=.4, statuses=["IterationLimit"])
        rows = [dict(base, method="l0l2-bcr", parameter=.2, density=.25),
                dict(base, method="sklearn", parameter=1., density=.27),
                dict(base, method="sklearn", parameter=2., density=.8, test_relative_error=.01)]
        pair = benchmark.match_sparsity(rows, .01)[0]
        self.assertEqual(pair["alpha"], 1.)
        self.assertFalse(pair["matched"])
        self.assertTrue(benchmark.match_sparsity(rows, .03)[0]["matched"])
        rows[0]["usable_runs"] = 0
        self.assertEqual(benchmark.match_sparsity(rows, .03), [])

    def test_invalid_loading_is_rejected(self):
        with self.assertRaises(ValueError):
            benchmark.quality(np.eye(2), np.eye(2), np.array([[np.nan], [0.]]))

    def test_weights_are_uniform_only_on_nonzero_projection_curvatures(self):
        d = np.array([4., 0., 1.])
        weights = benchmark.uniform_nonzero_weights(d)
        np.testing.assert_array_equal(weights, [.5, 0., .5])
        np.testing.assert_array_equal(d * weights, [2., 0., .5])
        np.testing.assert_array_equal(d, [4., 0., 1.])
        self.assertIsNone(benchmark.uniform_nonzero_weights(np.zeros(3)))
        for invalid in ([1., -1.], [np.nan], [], [[1.]]):
            with self.assertRaises(ValueError):
                benchmark.uniform_nonzero_weights(invalid)

    def test_wbcr_pairs_are_labeled_and_do_not_pair_to_other_native_methods(self):
        base = dict(dataset="fixture", seed=0, runs=1, usable_runs=1,
                    fit_seconds=1., test_relative_error=.4, statuses=["IterationLimit"])
        rows = [dict(base, method="l0l2-wbcr", parameter=1., density=.25),
                dict(base, method="l0l2-bcr", parameter=1., density=.25),
                dict(base, method="sklearn", parameter=.6, density=.27)]
        pairs = benchmark.match_sparsity(rows, .05)
        self.assertEqual({row["native_method"] for row in pairs}, {"l0l2-bcr", "l0l2-wbcr"})
        self.assertTrue(all(row["alpha"] == .6 for row in pairs))

    def test_summary_retains_failure_status_and_separates_timings(self):
        base = dict(dataset="fixture", seed=0, method="l0l2-bcr", parameter=.2)
        good = dict(base, usable=True, status="IterationLimit", fit_seconds=2.,
                    nnz=1, density=.25, train_relative_error=.2, test_relative_error=.3,
                    train_variance_fraction=.8, test_variance_fraction=.7, iterations=20, span_rank=1)
        failed = dict(base, usable=False, status="InnerFailure", fit_seconds=.01)
        record = benchmark.summarize([good, failed])[0]
        self.assertEqual(record["usable_runs"], 1)
        self.assertEqual(record["runs"], 2)
        self.assertEqual(record["fit_seconds"], 2.)
        self.assertIn("InnerFailure", record["statuses"])
        self.assertEqual(benchmark.match_sparsity([record], .1), [])


if __name__ == "__main__":
    unittest.main()
