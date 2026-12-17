"""Hardware-free tests for the rediscovery protocol, features and held-out scores."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rediscover import (
    indices,
    extract,
    BANDS,
    MODES,
    INDEX,
    fit,
    cross_map,
    Live,
    classify,
    search_test,
)
from rediscover_capture import CONDITIONS, schedules, SEED


class RediscoveryTests(unittest.TestCase):
    def test_plan(self):
        for c in CONDITIONS:
            o = [dict(p)[c] for p in schedules(SEED)]
            for row in [*o, *zip(*o)]:
                self.assertEqual(sorted(row), list(BANDS))
            self.assertEqual(len({pair for row in o for pair in zip(row, row[1:])}), 12)

    def test_absolute_grid(self):
        for hz in BANDS:
            comb = indices(hz, "comb")
            masked = indices(hz, "masked")
            self.assertEqual(comb.shape, (192, 4))
            self.assertEqual(masked.shape, (192, 12))
            np.testing.assert_array_equal(np.union1d(comb, masked), INDEX)
            f = hz + (comb - 2048) * 500
            self.assertLess(np.abs((f + 4250) % 8000 - 4000).max(), 1000)
        np.testing.assert_array_equal(
            indices(BANDS[0], "comb"), INDEX.reshape(-1, 16)[:, 6:10]
        )

    def test_projection(self):
        rng = np.random.default_rng(445)
        d = dict(
            y=np.tile([0, 1, 1, 2, 2, 3, 3], 4),
            n=np.tile([0, 2, 4, 2, 4, 2, 4], 4),
            group=np.repeat(np.arange(4), 7),
        )
        x = rng.normal(size=(28, 1536))
        h = cross_map(x, d)
        for y in (d["y"], np.array([0, 2, 3, 1])[d["y"]]):
            scores = h @ (np.eye(4)[y] - 0.25)
            for g in range(4):
                i = d["group"] == g
                self.assertTrue((h[i][:, i] == 0).all())
                model = fit(x[~i], y[~i])
                direct = ((x[i] - model["center"]) / model["scale"]) @ model["beta"]
                np.testing.assert_allclose(scores[i], direct, atol=1e-9)
        check = search_test(d, [h], 0, draws=20)
        self.assertEqual(check["p"], 1)

    def test_live(self):
        rng = np.random.default_rng(72)
        a = rng.normal(33, 2, (96, 4096)).astype("f")
        for mode in MODES:
            hz = BANDS[-1]
            bins = indices(hz, mode)
            x = extract(a[-64:], bins)
            np.testing.assert_allclose(extract(a[-64:] + 4, bins), x, atol=4e-5)
            model = fit(rng.normal(size=(8, len(x))), np.arange(8) % 4)
            with TemporaryDirectory() as temp:
                path = Path(temp) / "model.npz"
                np.savez(path, **model, hz=hz, mode=mode, kind="rediscovery", length=64)
                live = Live(path)
                self.assertEqual(live.hz, hz)
                self.assertIsNone(live.append(a[:32]))
                live.append(a[32:64])
                self.assertEqual(live.append(a[64:]), classify(model, x[None])[0])


if __name__ == "__main__":
    unittest.main()
