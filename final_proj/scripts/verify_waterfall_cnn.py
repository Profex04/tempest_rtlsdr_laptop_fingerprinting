"""Verify splits, checkpoints and CPU replay of archived cross-height predictions."""

import argparse
from pathlib import Path
import json

import numpy as np
import torch
from cnn_data import CACHE, OUT, DATA
from predict_waterfall_cnn import Classifier, read_trial, trial_inputs
from train_waterfall_cnn import load_data, SEEDS, VARIANTS, metrics
from waterfall_cnn import WaterfallCNN


def verify(cache, check_full):
    torch.set_num_threads(4)
    trials = json.loads((OUT / "trials.json").read_text())
    assert len(trials) == 112
    for variant in VARIANTS:
        saved = OUT / variant
        summary = json.loads((saved / "results.json").read_text())
        x = load_data(cache, variant)
        with np.load(saved / "predictions.npz") as pred:
            y = pred["truth"]
            assert np.array_equal(y, [r["label"] for r in trials])
            fold_out = pred["dev"]
            scores = pred["transfer"]
        assert np.isfinite(x).all()
        errors = []
        for i, seed in enumerate(SEEDS):
            seen = []
            for j in range(4):
                with np.load(saved / f"fold{j}_{seed}.npz") as f:
                    idx = f["validation"]
                    assert np.array_equal(idx, np.arange(j * 14, (j + 1) * 14))
                    assert np.allclose(fold_out[i][idx], f["p"][summary["epochs"] - 1])
                    seen.extend(idx.tolist())
            assert seen == list(range(56))
            ckpt = torch.load(
                saved / f"transfer_{seed}.pt", map_location="cpu", weights_only=True
            )
            assert set(ckpt["train_sets"]) == {r["set_id"] for r in trials[:56]}
            assert not set(ckpt["train_sets"]).intersection(
                r["set_id"] for r in trials[56:]
            )
            net = WaterfallCNN().eval()
            net.load_state_dict(ckpt["state"])
            assert len(ckpt["training_loss"]) == summary["epochs"]
            assert sum(p.numel() for p in net.parameters()) == 9924
            with torch.inference_mode():
                for j in range(0, 56, 4):
                    batch = (
                        torch.from_numpy(x[56 + j : 56 + j + 4])
                        / ckpt["scale"][:, :, None, None]
                    )
                    p = net(batch).softmax(1).numpy()
                    errors.append(np.max(abs(p - scores[i, j : j + 4])))
        assert max(errors) < 0.0005
        assert metrics(y[56:], scores.mean(0))["cm"] == summary["transfer"]["cm"]
        print(variant, "max CPU probability error", max(errors), flush=True)
        if variant != "shuffled" and check_full:
            clf = Classifier(variant)
            assert clf.sets == {r["set_id"] for r in trials}
            for i in (0, 56, 111):
                r = trials[i]
                f = read_trial(DATA, r["set_id"], r["trial"], variant)
                assert np.array_equal(trial_inputs(f, variant), x[i])
                p = clf.probabilities(f)
                assert np.isfinite(p).all() and np.isclose(p.sum(), 1)
            print(variant, "full-data inference verified", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--transfer-only", action="store_true")
    args = ap.parse_args()
    verify(args.cache, not args.transfer_only)
