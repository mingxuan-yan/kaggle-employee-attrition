"""Small deterministic checks for cross-fitting, pooled metrics and input alignment."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import KFold

from attrition import update
from attrition.__main__ import OutOfFold
from attrition.data import load_data
from attrition.features import hierarchical_values


class ValidationTests(unittest.TestCase):
    def test_pool_before_scoring(self):
        y = np.tile([0, 1], 5)
        result = OutOfFold(len(y))
        for i in range(5):
            result.add([2 * i, 2 * i + 1], [0.1 * i, 0.1 * i + 0.02])
        # All five fold AUCs are 1. Across folds only 15 out of 25 pairs are ordered.
        self.assertAlmostEqual(result.score(y), 0.60)
        with self.assertRaises(ValueError):
            result.add([0], [0.8])

    def test_invalid_coverage(self):
        result = OutOfFold(2)
        for idx, prob in [
            ([0, 0], [0.1, 0.2]),
            ([-1], [0.1]),
            ([2], [0.1]),
            ([0], [np.nan]),
            ([0], [1.01]),
        ]:
            with self.assertRaises(ValueError):
                result.add(idx, prob)
        result.add([1], [0.6])
        with self.assertRaises(ValueError):
            result.score([0, 1])

    def test_held_out_block_cannot_change_own_encoding(self):
        frame = pd.DataFrame({"hours": np.arange(100) % 7})
        y = np.arange(100) % 2
        seed = 31

        def encode(labels):
            return hierarchical_values(frame, labels, [], [], seed)[0][0]

        original = encode(y)
        for _, b in KFold(5, shuffle=True, random_state=seed).split(y):
            changed = y.copy()
            changed[b] = 1 - y[b]
            np.testing.assert_array_equal(original[b], encode(changed)[b])

    def test_unseen_value_uses_training_bin(self):
        frame = pd.DataFrame({"hours": np.arange(32)})
        unseen = pd.DataFrame({"hours": [31.5]})
        for y in [np.arange(32) % 2, (np.arange(32) > 10).astype(int)]:
            encoded, _ = hierarchical_values(frame, y, [unseen], [], 31)
            # Upper bin contains 30 and 31. Its prior depends on this training set.
            prob = (y[-2:].sum() + 50 * y.mean()) / 52
            np.testing.assert_allclose(encoded[1][0], [logit(prob), 0.0, 0.0], atol=1e-6)

    def test_update_does_not_read_own_targets(self):
        frame = pd.DataFrame({"hours": np.arange(50) % 4})
        state = update.coding(frame, np.arange(len(frame)), 12)
        one = update.encode(frame, state)
        test = update.encode(pd.DataFrame({"hours": [100]}), state)
        parts = list(KFold(5, shuffle=True, random_state=7).split(frame))

        def predict(y):
            return update.fit(one, test, np.full(50, 0.3), y, state, parts, 600, "exact")[0]

        y = np.arange(50) % 2
        original = predict(y)
        self.assertEqual(original["test"][0], 0)
        for _, b in parts:
            changed = y.copy()
            changed[b] = 1 - y[b]
            np.testing.assert_array_equal(original["val"][b], predict(changed)["val"][b])

    def test_reject_misaligned_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "train.csv").write_text("id,x,attrition\n0,9,Yes\n1,4,No\n")
            (folder / "test.csv").write_text("id,x\n2,7\n")
            (folder / "sample_submission.csv").write_text("id,attrition\n3,0\n")
            with self.assertRaisesRegex(ValueError, "Sample IDs"):
                load_data(folder, "Yes")


if __name__ == "__main__":
    unittest.main()
