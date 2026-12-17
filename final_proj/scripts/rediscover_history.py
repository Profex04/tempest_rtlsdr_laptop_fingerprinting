"""Descriptive replay on the two earlier, previously inspected center runs."""

import json
import numpy as np
from keyboard_stream import VALIDATION
from rediscover import verify_frozen, OUT, P, write
from rediscover_features import extract, indices
from stream_band_analysis import NAMES
from stream_features import load_model, classify
from stream_models import score


def replay_history():
    chosen = verify_frozen()
    model = load_model(P)
    output = dict(model=chosen, runs={})
    for run in ("20261217-110609", "20261217-112113"):
        root = VALIDATION / run
        log = json.loads((root / "validation.json").read_text())
        if not (
            log["timing_ok"]
            and log["center_hz"] == chosen["hz"]
            and tuple(log["labels"]) == NAMES
            and log["position"] == "keyboard-center"
            and log["height_mm"] == 2
            and log["orientation"] == "horizontal"
        ):
            raise ValueError("Incompatible historical recording")
        bins = indices(chosen["hz"], chosen["mode"])
        trials = log["trials"]
        d = {k: np.array([t[k] for t in trials]) for k in ("y", "n")}
        x = np.stack(
            [
                extract(np.load(root / t["file"], allow_pickle=False), bins)
                for t in trials
            ]
        )
        p = classify(model, x)
        output["runs"][run] = dict(**score(d, p), predictions=p.tolist())
        print(run, score(d, p))
    write(OUT / "retrospective.json", output)


if __name__ == "__main__":
    replay_history()
