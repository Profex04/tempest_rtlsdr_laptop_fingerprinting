"""Construct 16-set pilot tensors using only the label-blind waterfall transform."""

import argparse
from contextlib import closing
from pathlib import Path
import json
import sqlite3
import numpy as np
from waterfall_cnn import LABELS, CROPS
from waterfall_dataset import load_power_db

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "captures/waterfall-dataset"
OUT = ROOT / "analysis/cnn"
CACHE = Path("/private/tmp/macbook-cnn-20261217")


def normalize_file(p, starts):
    if p.shape != (1000, 4096) or not np.isfinite(p).all():
        raise ValueError("Invalid recording")
    m = np.median(
        np.concatenate([p[:, 448:2044], p[:, 2053:3648]], axis=1), overwrite_input=True
    )
    for start in starts:
        part = p[:, start : start + 256]
        x = np.stack((part - m, part - np.median(part, axis=0)))
        x[:, :, abs(np.arange(start, start + 256) - 2048) <= 4] = 0
        yield x


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    with closing(
        sqlite3.connect((DATA / "dataset.sqlite3").as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        rs = db.execute("""SELECT set_id,trial_number,workload,compute_workers,memory_workers,
                      height_mm,center_hz,file_path FROM training_waterfalls
                      WHERE single_day=1 AND capture_day='2026-12-16'
                      AND height_mm IN (2,10) AND orientation='horizontal'
                      AND position='keyboard-right' AND row_period_s=.008 AND bin_spacing_hz=500
                      ORDER BY height_mm,set_id,trial_number,center_hz""").fetchall()
    assert len(rs) == 448
    meta = []
    arrays = {
        name: np.lib.format.open_memmap(
            cache / f"{name}.npy", mode="w+", dtype="f", shape=(112, 4, 2, 1000, 256)
        )
        for name in CROPS
    }
    levels = []
    for i in range(112):
        files = rs[4 * i : 4 * i + 4]
        r = files[0]
        assert [f["center_hz"] for f in files] == [b for b, _ in CROPS["four"]]
        assert all(tuple(f)[:6] == tuple(r)[:6] for f in files)
        meta.append(
            dict(
                set_id=r["set_id"],
                trial=r["trial_number"],
                height=r["height_mm"],
                label=LABELS.index(r["workload"]),
                workers=r["compute_workers"] + r["memory_workers"],
            )
        )
        levels.append([])
        for f in files:
            p = load_power_db(DATA / f["file_path"])
            entries = [
                (name, j, start)
                for name, crops in CROPS.items()
                for j, (hz, start) in enumerate(crops)
                if hz == f["center_hz"]
            ]
            for (name, j, start), x in zip(
                entries, normalize_file(p, [s for _, _, s in entries])
            ):
                arrays[name][i, j] = x
                if name == "four":
                    levels[-1].append(float(p[0, start] - x[0, 0, 0]))
        if (i + 1) % 14 == 0:
            print(i + 1, "trials", flush=True)
    for offset in range(0, 112, 7):
        block = meta[offset : offset + 7]
        assert len({r["set_id"] for r in block}) == 1
        assert len({(r["label"], r["workers"]) for r in block}) == 7
        assert all(r["height"] == (2 if offset < 56 else 10) for r in block)
    assert len({r["set_id"] for r in meta}) == 16
    for x in arrays.values():
        x.flush()
    np.save(cache / "levels.npy", levels)
    (cache / "trials.json").write_text(json.dumps(meta, indent=1) + "\n")
    (OUT / "trials.json").write_text((cache / "trials.json").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=CACHE)
    prepare(ap.parse_args().cache)
