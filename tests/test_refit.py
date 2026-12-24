"""Tests with synthetic or public summary data only."""
import json
import unittest
import numpy as np
from numpy.testing import assert_array_equal
from prepare_bins import ROOT, COLUMNS, MATCH, assign_folds, quantize
from models.fit import BinnedGBM, combine, order, evaluate, numeric_check, scalar_exp
from models.trees import HistGBM
from refit import validate

class TrainingTests(unittest.TestCase):
    def test_mask(self):
        self.assertEqual((len(COLUMNS), MATCH.sum()), (276, 241))
        self.assertFalse(any(n.startswith("dis_") and m for n, m in zip(COLUMNS, MATCH)))

    def test_quantization_and_training(self):
        r = np.random.RandomState(8)
        x = r.normal(size=(520, 12)).astype('f4')
        x[::11, 1] = np.nan
        x[:, 2] = 4
        y = (x[:, 0] + x[:, 4] > 0).astype(int)
        tr, te = quantize(x[:420], x[420:])
        tr2, _ = quantize(x[:420], x[420:] * 100)
        assert_array_equal(tr, tr2)
        self.assertTrue((tr[::11, 1] == 63).all())
        for cls, inputs, test in [(HistGBM, x[:420], x[420:]), (BinnedGBM, tr, te)]:
            model = cls(n_estimators=8, max_depth=4, random_state=4)
            model.exp_function = scalar_exp
            scores = model.fit(inputs, y[:420]).decision_function(test)
            if cls is HistGBM:
                original = scores
            else:
                assert_array_equal(original, scores)

    def test_static_folds(self):
        prior = np.arange(409) % 3 == 0
        fold = assign_folds(prior)
        self.assertTrue((fold[prior] == -1).all())
        self.assertEqual(np.bincount(fold[~prior]).tolist(), [68] * 4)
        assert_array_equal(fold, assign_folds(prior))
        self.assertTrue(all((prior & (fold == k)).sum() == 0 for k in range(4)))

    def test_aggregation_and_ties(self):
        scores = combine([np.array([0., 0., 1.]), np.array([1., 1., 0.])])
        assert_array_equal(order(scores), [0, 1, 2])
        y = np.array([1, 0, 0])
        self.assertEqual(evaluate(y, [1., 1., 1.], True)["ap"], 1.0)
        self.assertAlmostEqual(evaluate(y, [1., 1., 1.], False)["ap"], 1/3)

    def test_feature_selection(self):
        import csv
        with (ROOT / "data/predictors.tsv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        ref = json.loads((ROOT / "data/importance.json").read_text())
        self.assertEqual(set(ref["groups"]), {r["Group"] for r in rows})
        self.assertEqual((len(ref["groups"]), len(ref["singles"])), (19, 40))
        for design, group, width, *_ in ref["ablations"]:
            n = sum(r["Attention"] == "Yes" if group == "Research attention" else
                    r["Group"] == group for r in rows)
            self.assertEqual(n if design == "Use alone" else 276-n, width)

    def test_reference_exp(self):
        import math
        if np.finfo(np.longdouble).nmant < 63 and not hasattr(math, 'fma'):
            self.skipTest('Use Linux x86-64 for the reference exponential')
        numeric_check()

if __name__ == "__main__":
    unittest.main()
