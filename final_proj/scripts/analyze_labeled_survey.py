"""Select bands on discovery sweeps and score frozen classifiers on validation."""

import argparse
import json
from math import comb

import numpy as np


WIDTHS = (1, 5, 13)
REFERENCE_NEAR = 18
REFERENCE_FAR = 36
BAND_COUNT = 6
MIN_SEPARATION_HZ = 250_000
BASELINE_HZ = 69_719_997


def read_session(filename, role):
    with np.load(filename) as capture:
        fields = {
            name: capture[name] for name in (
                "freq_hz", "power_db", "worker_counts", "labels", "role", "position",
                "worker_cpu_pct", "started", "ended", "seed",
            )
        }
    if str(fields["role"]) != role or fields["labels"].tolist() != ["compute", "memory"]:
        raise ValueError(f"{filename} does not contain the expected {role} data")
    for name in ("power_db", "worker_cpu_pct", "started", "ended"):
        if not np.isfinite(fields[name]).all():
            raise ValueError(f"{filename} has an incomplete capture")
    return fields


def contrast_features(power_db, bins):
    linear = np.power(10.0, power_db.astype(np.float64) / 10)
    summed = np.concatenate([np.zeros_like(linear[..., :1]), np.cumsum(linear, axis=-1)], axis=-1)
    left = summed[..., bins - REFERENCE_NEAR] - summed[..., bins - REFERENCE_FAR]
    right = summed[..., bins + REFERENCE_FAR + 1] - summed[..., bins + REFERENCE_NEAR + 1]
    reference = (left + right) / (2 * (REFERENCE_FAR - REFERENCE_NEAR))
    features = []
    for width in WIDTHS:
        half = width // 2
        mean = (summed[..., bins + half + 1] - summed[..., bins - half]) / width
        features.append(10 * np.log10(mean / reference))
    return np.concatenate(features, axis=-1)


def select_bands(features, centers):
    pairs = features[:, :, 1] - features[:, :, 0]
    by_intensity = pairs.mean(axis=0)
    agreement = np.all(np.sign(by_intensity) == np.sign(by_intensity[0]), axis=0)
    paired = pairs.reshape(-1, pairs.shape[-1])
    se = paired.std(axis=0, ddof=1) / np.sqrt(paired.shape[0])
    score = np.abs(paired.mean(axis=0)) / np.maximum(se, 1e-9)
    ranked = np.flatnonzero(agreement)[np.argsort(-score[agreement], kind="stable")]
    selected = []
    for index in ranked:
        if all(abs(centers[index] - centers[prior]) >= MIN_SEPARATION_HZ for prior in selected):
            selected.append(index)
        if len(selected) == BAND_COUNT:
            return np.array(selected), score, by_intensity
    raise ValueError("Too few separated bands showed the same discovery effect at both intensities")


def decision_scores(train, test):
    flat = train.reshape(-1, train.shape[-1])
    center = flat.mean(axis=0)
    scale = np.maximum(flat.std(axis=0), 0.05)
    design = (flat - center) / scale
    target = np.tile([-1, 1], len(flat) // 2)
    penalty = 0.1 * len(flat) * np.eye(flat.shape[1])
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    return (test - center) / scale @ weights


def classify(train, test):
    decision = decision_scores(train, test)
    predictions = decision >= 0
    expected = np.array([False, True])
    correct = predictions == expected
    pair_score = correct.sum(axis=-1)
    successes = int((pair_score == 2).sum())
    informative = successes + int((pair_score == 0).sum())
    smaller_tail = min(successes, informative - successes)
    p = min(1.0, 2 * sum(comb(informative, k) for k in range(smaller_tail + 1)) / (2**informative))
    return {
        "correct": int(correct.sum()),
        "total": int(correct.size),
        "by_workers": correct.sum(axis=(0, 2)).tolist(),
        "per_worker_total": int(correct.shape[0] * 2),
        "correct_pair_order": int((decision[..., 1] > decision[..., 0]).sum()),
        "pair_count": int(decision[..., 0].size),
        "confusion_matrix": [
            [int((~predictions[..., 0]).sum()), int(predictions[..., 0].sum())],
            [int((~predictions[..., 1]).sum()), int(predictions[..., 1].sum())],
        ],
        "paired_randomization_p": p,
    }


def overview(session):
    elapsed = session["ended"] - session["started"]
    return {
        "blocks": len(elapsed),
        "median_sweep_seconds": float(np.median(elapsed)),
        "median_worker_cpu_pct": np.median(session["worker_cpu_pct"], axis=0).tolist(),
        "seed": int(session["seed"]),
        "position": str(session["position"]),
    }


def analyze(discovery_path, validation_path):
    discovery = read_session(discovery_path, "discovery")
    freq = discovery["freq_hz"]
    bins = np.arange(REFERENCE_FAR, len(freq) - REFERENCE_FAR)
    train = contrast_features(discovery["power_db"], bins)
    centers = np.tile(freq[bins], len(WIDTHS))
    selected, scores, discovery_effect = select_bands(train, centers)

    validation = read_session(validation_path, "validation")
    for name in ("freq_hz", "worker_counts"):
        if not np.array_equal(discovery[name], validation[name]):
            raise ValueError(f"{name} differs between discovery and validation")
    test = contrast_features(validation["power_db"], bins)[..., selected]
    validation_effect = (test[:, :, 1] - test[:, :, 0]).mean(axis=0)
    fixed = int(np.argmin(np.abs(freq - BASELINE_HZ)))
    bin_size = float(np.median(np.diff(freq)))
    return {
        "discovery": overview(discovery),
        "validation": overview(validation),
        "bin_size_hz": bin_size,
        "bin_count": int(freq.size),
        "worker_counts": discovery["worker_counts"].tolist(),
        "bands": [
            {
                "center_hz": centers[index],
                "width_hz": WIDTHS[index // len(bins)] * bin_size,
                "discovery_score": scores[index],
                "discovery_memory_minus_compute_db": discovery_effect[:, index].tolist(),
                "validation_memory_minus_compute_db": validation_effect[:, rank].tolist(),
            }
            for rank, index in enumerate(selected)
        ],
        "fixed_near_69_720_mhz": classify(
            discovery["power_db"][..., fixed:fixed + 1], validation["power_db"][..., fixed:fixed + 1],
        ),
        "median_sweep_level": classify(
            np.median(discovery["power_db"], axis=-1, keepdims=True),
            np.median(validation["power_db"], axis=-1, keepdims=True),
        ),
        "top_one_band": classify(train[..., selected[:1]], test[..., :1]),
        "top_six_bands_primary": classify(train[..., selected], test),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("discovery")
    parser.add_argument("validation")
    args = parser.parse_args()
    print(json.dumps(analyze(args.discovery, args.validation), indent=2))


if __name__ == "__main__":
    main()
