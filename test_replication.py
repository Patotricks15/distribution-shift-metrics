import unittest
from unittest.mock import patch

import numpy as np

from replication import evaluate, paired_accuracy_interval


class ReplicationTests(unittest.TestCase):
    def test_paired_interval_is_reproducible_and_paired(self):
        clean = np.array([True, False, True, False])
        shifted = np.array([False, True, True, False])
        self.assertEqual(paired_accuracy_interval(clean, clean, 4), [0., 0.])
        self.assertEqual(paired_accuracy_interval(np.ones(4), np.zeros(4), 4), [-1., -1.])
        self.assertEqual(paired_accuracy_interval(clean, shifted, 4),
                         paired_accuracy_interval(clean, shifted, 4))
        with self.assertRaises(ValueError):
            paired_accuracy_interval(clean, shifted[:2], 4)

    def test_relabeling_changes_only_target_not_input_distances(self):
        x = np.zeros((2, 1, 1, 3), dtype=np.uint8)
        labels = np.array([0, 1])
        logits = np.array([[2, 0, 0], [0, 2, 0]])
        features = np.array([[0., 0.], [1., 1.]])
        with patch("replication.infer", return_value=(logits, features)), \
                patch("replication.shifted", return_value=x):
            run = evaluate(None, x, x, labels, 1)
        self.assertEqual(run["rows"][0]["accuracy"], 1.)
        self.assertEqual(run["hypothetical_cyclic_relabel_accuracy"], 0.)
        self.assertEqual(run["rows"][0]["sliced_wasserstein"], 0.)
        self.assertEqual(run["rows"][0]["mmd2_biased"], 0.)
        self.assertIsNone(run["spearman_vs_error"]["mmd2_biased"])


if __name__ == "__main__":
    unittest.main()
