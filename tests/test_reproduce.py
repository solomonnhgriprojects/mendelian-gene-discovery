"""Run from the project root with python -m unittest discover -s tests."""
import json
import unittest

import reproduce as rep


class ScoreTests(unittest.TestCase):
    def test_score_ties(self):
        y, s = [1, 0, 1, 0], [2, 2, 1, 0]
        auc, ap, *_ = rep.ranking(y, range(4), s)
        self.assertAlmostEqual(auc, 0.625)
        self.assertAlmostEqual(ap, (0.5 + 2 / 3) / 2)
        ordinal = rep.ranking(y, range(4), s, threshold_ap=False)
        self.assertAlmostEqual(ordinal[1], (1 + 2 / 3) / 2)

    def test_delete_one(self):
        # The paired data can be in a different order from the evaluated scores.
        scores, y = [1, 0, 2, 1, 2, 0, 0], [0, 0, 1, 1, 0, 0, 1]
        order = sorted(range(len(y)), key=scores.__getitem__, reverse=True)
        blocks = rep.ranking(y, order, scores)[4]
        for i, observed in enumerate(rep.leave_one_out_ap(y, blocks)):
            events = y[:i] + y[i + 1:]
            s = scores[:i] + scores[i + 1:]
            indices = sorted(range(len(events)), key=s.__getitem__, reverse=True)
            self.assertAlmostEqual(observed, rep.ranking(events, indices, s)[1])

    def test_exact_tests_and_holm(self):
        self.assertEqual(rep.exact_mcnemar(0, 0), 1.0)
        self.assertEqual(rep.exact_mcnemar(3, 0), 0.25)
        self.assertAlmostEqual(rep.fisher_two_sided(0, 4, 4, 4), 2 / 70)
        self.assertEqual(rep.holm([0.25, 0.12, 0.13]), [0.36, 0.36, 0.36])

    def test_reject_corrupt_ranks(self):
        data = '\t'.join(rep.FULL_COLUMNS) + '\n1\t1\t1\n0\t1\t1\n1\t3\t1\n0\t4\t0\n'
        with self.assertRaisesRegex(ValueError, 'invalid ranks'):
            rep.read_scores('S10d', data.encode())

    def test_fixed_predictions(self):
        files = rep.read_files()
        results = rep.calculate(files)
        self.assertEqual(rep.verify(results, json.loads(files['expected.json'])), 362)
        self.assertEqual(results['S6e'][-1][6:8], [82, 46])
        self.assertEqual(results['S6b'][0][-4:], [21, 83, 134, 200])
        # A tiny P value must not pass if it is replaced by zero.
        results['S6g'][2][-1] = 0.
        with self.assertRaisesRegex(ValueError, 'Holm P'):
            rep.verify(results, json.loads(files['expected.json']))


if __name__ == '__main__':
    unittest.main()
