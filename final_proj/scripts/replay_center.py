"""Reproduce live decisions, score the frozen full-data CNN and a median-level control."""

import argparse
import json
import numpy as np
import torch
from keyboard_stream import evaluate, VALIDATION, validation_models
from stream_features import CENTER, DEST, train, classify
from stream_band_analysis import DATA, records
from waterfall_dataset import load_power_db
from predict_waterfall_cnn import Classifier


def level(x):
    return np.median(x[-500:, 496:3600])


def adapt_head(clf, run):
    folder = VALIDATION / run
    log = json.loads((folder / "validation.json").read_text())
    features = []
    for t in log["trials"]:
        a = np.load(folder / t["file"], allow_pickle=False)
        _, embedding = clf.predict_with_embedding({CENTER: a})
        features.append(embedding)
    y = np.asarray([t["y"] for t in log["trials"]])
    head = train(np.stack(features), y, "ridge")
    np.savez(DEST / run / "cnn_head.npz", **head, source=run)
    return head


def main(folder):
    log = json.loads((folder / "validation.json").read_text())
    torch.set_num_threads(4)
    clf = Classifier("single", "all")
    training = [r for h in (2, 10) for r in records(h) if r["center_hz"] == CENTER]
    assert clf.sets == {r["set_id"] for r in training}
    x = np.asarray([level(load_power_db(DATA / r["file_path"])) for r in training])[
        :, None
    ]
    y = np.asarray([log["labels"].index(r["workload"]) for r in training])
    control = train(x, y, "ridge")
    models = validation_models(log.get("calibration"))
    head = None
    if log.get("calibration"):
        assert folder.resolve() != (VALIDATION / log["calibration"]).resolve()
        head = adapt_head(clf, log["calibration"])
    for t in log["trials"]:
        a = np.load(folder / t["file"], allow_pickle=False)
        assert a.shape == (1000, 4096) and np.isfinite(a).all()
        for k, model in models.items():
            pred = model.append(a)
            if k in t["final"]:
                assert pred == t["final"][k], (k, t["file"])
            else:
                t["final"][k] = pred
        p, embedding = clf.predict_with_embedding({CENTER: a})
        t["cnn_scores"] = p.tolist()
        t["final"]["cnn"] = int(p.argmax())
        if head is not None:
            t["final"]["local_cnn"] = int(classify(head, embedding[None])[0])
        t["final"]["level"] = int(classify(control, np.array([[level(a)]]))[0])
        del t["predictions"]
    result = evaluate(log["trials"])
    for key, r in result.items():
        print(key, r)
    log["results"] = result
    (DEST / f"{folder.name}_scores.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    main(VALIDATION / ap.parse_args().run)
