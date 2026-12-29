import unittest

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from common import binary_metrics, ece_binary
from study import rbf_mmd2, sliced_wasserstein


class ResearchPrimitiveTests(unittest.TestCase):
    def test_distribution_distances(self):
            x = np.array([[0., 0.], [1., 1.]])
            directions = np.eye(2)
            self.assertAlmostEqual(sliced_wasserstein(x, x, directions), 0)
            self.assertAlmostEqual(sliced_wasserstein(x, x + 1, directions), 1)
            self.assertAlmostEqual(rbf_mmd2(x, x, 1), 0)
            with self.assertRaises(ValueError):
                sliced_wasserstein(x, x[:1], directions)


if __name__ == "__main__":
    unittest.main()
