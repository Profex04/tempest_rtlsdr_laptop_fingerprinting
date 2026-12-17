"""Offline tests of the receiver's rolling window and frequency masks."""

from pathlib import Path
import tempfile
import unittest
import numpy as np
from stream_features import (
    BLOCKS,
    MASKED,
    Live,
    MODES,
    classify,
    encode,
    summarize,
    train,
)


class StreamingTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(719)
        self.power = self.rng.normal(45, 2, (160, 4096)).astype(np.float32)

    def test_masks(self):
        grid = BLOCKS[:, 6:10]
        self.assertEqual(np.intersect1d(grid, MASKED).size, 0)
        self.assertTrue(np.array_equal(np.union1d(grid, MASKED), BLOCKS.ravel()))
        self.assertTrue((np.diff(BLOCKS.reshape(48, -1), axis=1) == 1).all())
        changed = self.power.copy()
        changed[:, grid.ravel()] += 10
        for mode in MODES:
            before = encode(self.power, mode, "contrast")
            after = encode(changed, mode, "contrast")
            self.assertEqual(np.array_equal(before, after), mode == "masked")
            np.testing.assert_allclose(
                summarize(before + 5, "contrast"),
                summarize(before, "contrast"),
                atol=2e-6,
            )

    def test_streaming_equivalence(self):
        for kind in ("dynamic", "contrast", "level"):
            for mode in MODES:
                x = encode(self.power, mode, kind)
                samples = np.stack(
                    [summarize(x[i : i + 64], kind) for i in range(0, 96, 8)]
                )
                y = np.arange(len(samples)) % 4
                for arch in ("ridge", "rbf"):
                    m = train(samples, y, arch)
                    with tempfile.TemporaryDirectory() as td:
                        path = Path(td) / "weights.npz"
                        np.savez(path, **m, mode=mode, length=64, kind=kind)
                        live = Live(path)
                        self.assertIsNone(live.append(self.power[:32]))
                        for end in range(64, 161, 32):
                            expected = summarize(x[end - 64 : end], kind)
                            predicted = live.append(self.power[end - 32 : end])
                            self.assertEqual(predicted, classify(m, expected[None])[0])
                            np.testing.assert_array_equal(
                                np.stack(live.buf), x[end - 64 : end]
                            )


if __name__ == "__main__":
    unittest.main()
