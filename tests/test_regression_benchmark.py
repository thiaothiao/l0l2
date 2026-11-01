"""Independent regression expectations and sample-count parameter identities."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import regression_reference as reference
import benchmark_regression as benchmark


def controls(**overrides):
    values = dict(beta=.01, max_sweeps=10000, tol=1e-11, otr_iterations=5,
                  otr_gap=1e-6, zeta=.01, otr_policy="optimized", zero_tolerance=1e-8,
                  deltas=[.4, 1., 10.], alphas=[.0001, .001], l1_ratios=[.5, .9])
    values.update(overrides)
    return SimpleNamespace(**values)


class RegressionTests(unittest.TestCase):
    def test_both_parameter_links_use_samples(self):
        for m in (2, 17, 240, 332):
            for delta in (0., .4, 1., 10.):
                la, ea, ratio = reference.linked_parameters(.01, delta, m)
                self.assertAlmostEqual(m * la, .01 * delta)
                self.assertAlmostEqual(m * ea * ratio, .01 * delta)
                self.assertAlmostEqual(m * ea * (1 - ratio), .01)
        for beta, delta, m in ((0, 1, 2), (.01, -1, 2), (.01, 1, 0), (.01, 1, 2.5)):
            with self.assertRaises(ValueError):
                reference.linked_parameters(beta, delta, m)

    def test_orthogonal_lasso_en_ols_ridge(self):
        a, b = np.eye(2), np.array([2., -1.])
        for alpha, ratio, expected in ((.05, 1., [1.9, -.9]), (.05, .5, [1.95 / 1.05, -.95 / 1.05]),
                                       (0., 1., [2., -1.]), (.05, 0., [2 / 1.1, -1 / 1.1])):
            x, _, result = reference.fit_sklearn(a, b, alpha, ratio, controls())
            np.testing.assert_allclose(x, expected, atol=1e-10)
            self.assertEqual(result["status"], "Converged")
            self.assertLess(result["kkt"], 1e-10)

    def test_warning_retains_candidate_and_limit(self):
        rng = np.random.default_rng(31)
        a = rng.normal(size=(12, 5))
        x, _, result = reference.fit_sklearn(a, rng.normal(size=12), 1e-6, .5, controls(max_sweeps=1))
        self.assertEqual(result["status"], "WorkLimit")
        self.assertTrue(result["warnings"])
        self.assertTrue(np.isfinite(x).all())

    def test_preprocessing_training_only_and_constant_column(self):
        x = np.array([[1., 5.], [2., 5.], [3., 5.], [100., 5.]])
        y = np.array([2., 4., 6., 200.])
        a, b, test, targets, prep = reference.prepare(x, y, 8)
        np.testing.assert_allclose(a.mean(axis=0), 0, atol=1e-15)
        self.assertAlmostEqual(b.mean(), 0)
        order = np.random.default_rng(8).permutation(4)
        np.testing.assert_allclose(test, (x[order[:1]] - prep["feature_means"]) / prep["feature_scales"])
        np.testing.assert_allclose(targets, y[order[:1]] - prep["target_mean"])

    def test_jobs_and_linked_pairing_cannot_switch_delta(self):
        args = controls()
        jobs = benchmark.reference_jobs(args, "linked", 17)
        self.assertEqual(len(jobs), 2 * len(args.deltas))
        for method, delta, alpha, ratio in jobs:
            self.assertAlmostEqual(17 * alpha * ratio, args.beta * delta)
            if method == "elasticnet":
                self.assertAlmostEqual(17 * alpha * (1 - ratio), args.beta)
        base = dict(dataset="x", seed=0, runs=1, usable_runs=1, density=.2, rss=1., l2_squared=1., exact_nnz=1, test_mse=.1)
        rows = [dict(base, method="bcr", delta=1., alpha=None, l1_ratio=None),
                dict(base, method="lasso", delta=.4, alpha=.01, l1_ratio=1.),
                dict(base, method="lasso", delta=1., alpha=.02, l1_ratio=1., density=.8)]
        pair = benchmark.comparisons(rows, "linked", args.beta)[0]
        self.assertEqual(pair["alpha"], .02)
        self.assertEqual(pair["selection"], "parameter-link")


if __name__ == "__main__":
    unittest.main()
