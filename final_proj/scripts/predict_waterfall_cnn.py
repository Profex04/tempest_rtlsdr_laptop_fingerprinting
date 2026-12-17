"""Predict one archived trial or a trailing single-tuning buffer using fitted CNNs."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import numpy as np
import torch
from cnn_data import DATA, OUT, normalize_file
from waterfall_cnn import WaterfallCNN, CROPS, LABELS
from waterfall_dataset import load_power_db


def trial_inputs(files, kind):
    """files maps center Hz to a float32 array of the last 1000 rows, in dB."""
    views = []
    for hz in dict.fromkeys(b for b, _ in CROPS[kind]):
        starts = [j for b, j in CROPS[kind] if b == hz]
        views.extend(normalize_file(files[hz], starts))
    return np.stack(views)


class Classifier:
    def __init__(self, kind="single", split="all", device="cpu", folder=OUT):
        self.kind = kind
        self.device = device
        states = []
        for seed in (11, 29, 47):
            state = torch.load(
                folder / kind / f"{split}_{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
            if (
                state["crops"] != CROPS[kind]
                or state["labels"] != LABELS
                or state["seed"] != seed
            ):
                raise ValueError("Checkpoint does not match expected inputs")
            net = WaterfallCNN()
            net.load_state_dict(state["state"])
            states.append(
                (net.to(device).eval(), state["scale"].to(device)[:, :, None, None])
            )
        self.models = states
        self.sets = set(state["train_sets"])

    @torch.inference_mode()
    def predict_with_embedding(self, files):
        x = (
            torch.from_numpy(trial_inputs(files, self.kind))
            .unsqueeze(0)
            .to(self.device)
        )
        embeddings = [net.embedding(x / scale) for net, scale in self.models]
        scores = [
            net.head(z).softmax(1)[0] for (net, _), z in zip(self.models, embeddings)
        ]
        return (
            torch.stack(scores).mean(0).cpu().numpy(),
            torch.cat(embeddings, dim=1)[0].cpu().numpy(),
        )

    def probabilities(self, files):
        return self.predict_with_embedding(files)[0]


def read_trial(root, set_id, trial, kind):
    with closing(
        sqlite3.connect(
            (root.resolve() / "dataset.sqlite3").as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        rows = db.execute(
            """SELECT center_hz,file_path FROM training_waterfalls WHERE set_id=? AND trial_number=?
                  AND fft_size=4096 AND row_period_s=0.008 AND bin_spacing_hz=500""",
            (set_id, trial),
        ).fetchall()
    needed = set(b for b, _ in CROPS[kind])
    files = {b: load_power_db(root / path) for b, path in rows if b in needed}
    if set(files) != needed:
        raise ValueError("Missing or incompatible trial")
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("set_id")
    ap.add_argument("trial", type=int)
    ap.add_argument("--dataset", type=Path, default=DATA)
    ap.add_argument("--kind", choices=["single", "four"], default="single")
    ap.add_argument("--split", choices=["transfer", "all"], default="all")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    classifier = Classifier(args.kind, args.split, args.device)
    probabilities = classifier.probabilities(
        read_trial(args.dataset, args.set_id, args.trial, args.kind)
    )
    print(
        json.dumps(
            dict(
                prediction=LABELS[int(probabilities.argmax())],
                training_set=args.set_id in classifier.sets,
                probabilities=dict(zip(LABELS, probabilities.tolist())),
            ),
            indent=2,
        )
    )
