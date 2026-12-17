"""Four counterbalanced blocks of the standard 8-second, four-tuning survey."""

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

from capture_waterfall_dataset import (
    CONDITIONS,
    SETTINGS,
    TUNINGS,
    RTL,
    capture_set,
    dataset,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "captures" / "rediscovery"
SEED = 512307
PLACEMENT = dict(
    position="keyboard-center",
    height_mm=2,
    orientation="horizontal",
    offset_x_mm=None,
    offset_y_mm=None,
    note="Counterbalanced rediscovery pilot",
)


def schedules(seed):
    rng = random.Random(seed)
    # Williams square balances each visit position and each ordered adjacent pair.
    orders = {}
    for c in CONDITIONS:
        freqs = rng.sample(TUNINGS, 4)
        orders[c] = [
            tuple(freqs[(i + j) % 4] for i in (0, 1, 3, 2))
            for j in rng.sample(range(4), 4)
        ]
    return [[(c, orders[c][b]) for c in rng.sample(CONDITIONS, 7)] for b in range(4)]


def capture(seed):
    directory = BASE / str(seed)
    plans = schedules(seed)
    with dataset.writer(directory) as conn:
        for block, plan in enumerate(plans, 1):
            existing = conn.execute(
                "SELECT * FROM capture_sets ORDER BY started_at"
            ).fetchall()
            if len(existing) >= block:
                info = existing[block - 1]
                sid = info["id"]
                saved = conn.execute(
                    "SELECT * FROM trials WHERE set_id=? ORDER BY trial_number", (sid,)
                ).fetchall()
                recorded = [
                    (
                        (r["workload"], r["compute_workers"], r["memory_workers"]),
                        tuple(json.loads(r["tune_order"])),
                    )
                    for r in saved
                ]
                if recorded != plan or info["seed"] != seed:
                    raise ValueError("Existing plan mismatch")
                if info["completed_at"]:
                    continue
            else:
                sid = dataset.create_set(conn, PLACEMENT, SETTINGS, plan, seed, "uint8")
            print(f"Block {block}/4", flush=True)
            for attempt in range(3):
                try:
                    capture_set(conn, directory, str(RTL), sid)
                    break
                except (RuntimeError, subprocess.TimeoutExpired) as error:
                    with (directory / "retries.log").open("a") as out:
                        print(dataset.utc_now(), sid, error, file=out)
                    if attempt == 2:
                        raise
                    print("Acquisition error, repeating uncommitted trial", flush=True)
                    time.sleep(3)
    dataset.show_status(directory)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--capture",
        action="store_true",
        help="Without this option only preview the plan",
    )
    args = ap.parse_args()
    if args.capture:
        capture(args.seed)
    else:
        print(json.dumps(schedules(args.seed)))
