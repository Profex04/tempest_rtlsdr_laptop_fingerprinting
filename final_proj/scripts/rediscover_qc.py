"""Read-only QC summary for a rediscovery capture SQLite index."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "captures" / "rediscovery"
BENIGN = ("sampling at ", "samples per second", "buffer size", "dongle ")
WARNINGS = (
    "warning",
    "failed",
    "pll not locked",
    "lost",
    "samples lost",
    "usb error",
    "library error",
    "error",
    "overrun",
)


def stats(values):
    values = [value for value in values if value is not None]
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "mean": round(sum(values) / len(values), 4) if values else None,
    }


def summarize(db, seed=None):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
    con.row_factory = sqlite3.Row
    try:
        clause = " WHERE seed=?" if seed is not None else ""
        params = () if seed is None else (seed,)
        sets = con.execute(
            "SELECT * FROM capture_sets" + clause + " ORDER BY started_at", params
        ).fetchall()
        out = {
            "database": "/".join(Path(db).parts[-4:]),
            "sets": [],
            "quality_flags": [],
        }
        aggregate = defaultdict(Counter)
        observations = defaultdict(list)
        for s in sets:
            trials = con.execute(
                "SELECT * FROM trials WHERE set_id=? ORDER BY trial_number", (s["id"],)
            ).fetchall()
            wins = con.execute(
                """SELECT w.*, t.workload, t.compute_workers, t.memory_workers, t.tune_order
                   FROM waterfalls w JOIN trials t USING(set_id,trial_number)
                   WHERE w.set_id=? ORDER BY w.host_started_at""",
                (s["id"],),
            ).fetchall()
            order = Counter()
            per_condition = defaultdict(Counter)
            visits = defaultdict(list)
            logs = []
            for w in wins:
                center = str(w["center_hz"])
                order[center] += 1
                key = f"{w['workload']}:{w['compute_workers']}c/{w['memory_workers']}m"
                observations[key].append(w)
                per_condition[key][center] += 1
                visit = visits[w["trial_number"]]
                visit.append(w["center_hz"])
                aggregate[(key, center)][f"visit_{len(visit)}"] += 1
                for line in (w["receiver_log"] or "").splitlines():
                    line = line.strip()
                    low = line.lower()
                    if (
                        line
                        and not any(item in low for item in BENIGN)
                        and any(item in low for item in WARNINGS)
                    ):
                        logs.append(line)
            missing = {
                key: sum(w[key] is None for w in wins)
                for key in (
                    "system_cpu_pct",
                    "cpu_temp_c",
                    "on_ac_power",
                    "external_display_count",
                    "memory_pressure_level",
                    "telemetry_at",
                )
            }
            cpu_by_workers = {}
            for count in (2, 4):
                cpu_by_workers[str(count)] = stats(
                    [
                        t["window_worker_cpu_pct"]
                        for t in wins
                        if t["compute_workers"] + t["memory_workers"] == count
                    ]
                )
            obj = {
                "id": s["id"],
                "seed": s["seed"],
                "position": s["position"],
                "height_mm": s["height_mm"],
                "orientation": s["orientation"],
                "started_at": s["started_at"],
                "completed": bool(s["completed_at"]),
                "trials": {
                    "expected": len(trials),
                    "completed": sum(t["completed_at"] is not None for t in trials),
                    "windows": len(wins),
                },
                "capture_order": [
                    {
                        "trial": t["trial_number"],
                        "workload": t["workload"],
                        "actual": visits[t["trial_number"]],
                        "matches_plan": visits[t["trial_number"]]
                        == json.loads(t["tune_order"]),
                    }
                    for t in trials
                    if t["completed_at"]
                ],
                "tuning_counts": dict(order),
                "condition_tuning_counts": {
                    k: dict(v) for k, v in per_condition.items()
                },
                "worker_cpu_pct_by_total_workers": cpu_by_workers,
                "window_worker_cpu_pct": stats(
                    [w["window_worker_cpu_pct"] for w in wins]
                ),
                "cpu_temp_c": stats([w["cpu_temp_c"] for w in wins]),
                "adc_rail_fraction": stats([w["adc_rail_fraction"] for w in wins]),
                "ac_power_counts": dict(Counter(str(w["on_ac_power"]) for w in wins)),
                "external_display_counts": dict(
                    Counter(str(w["external_display_count"]) for w in wins)
                ),
                "telemetry_missing": missing,
                "receiver_warnings": sorted(set(logs)),
            }
            flags = []
            if not all(v["matches_plan"] for v in obj["capture_order"]):
                flags.append("order_mismatch")
            if not obj["completed"] or obj["trials"]["completed"] < len(trials):
                flags.append("incomplete_set_or_trials")
            if len(wins) != len(trials) * 4:
                flags.append("window_count_mismatch")
            if logs:
                flags.append("receiver_warnings")
            if any(value > 0 for value in missing.values()):
                flags.append("telemetry_missing")
            if any((w["adc_rail_fraction"] or 0) > 0.01 for w in wins):
                flags.append("adc_rails_above_1pct")
            obj["quality_flags"] = flags
            out["sets"].append(obj)
            out["quality_flags"].extend(
                {"set_id": s["id"], "flag": flag} for flag in flags
            )

        balance = {}
        for key, counts in aggregate.items():
            balance.setdefault(key[0], {})[key[1]] = dict(counts)
        out["visit_position_counts_by_condition_frequency"] = balance
        out["workload_checks"] = {
            name: {
                k: stats([row[k] for row in windows])
                for k in ("window_worker_cpu_pct", "dram_read_gbps", "dram_write_gbps")
            }
            for name, windows in observations.items()
        }
        out["thermal_states"] = dict(
            Counter(
                str(r["thermal_state"]) for rows in observations.values() for r in rows
            )
        )
        out["counterbalance_verified"] = (
            len(sets) == 4
            and len(balance) == 7
            and len(aggregate) == 28
            and all(s["completed_at"] for s in sets)
            and all("order_mismatch" not in s["quality_flags"] for s in out["sets"])
            and all(
                all(counts.get(f"visit_{i}", 0) == 1 for i in range(1, 5))
                for frequencies in balance.values()
                for counts in frequencies.values()
            )
        )
        if len(sets) != 4 or any(not s["completed_at"] for s in sets):
            out["quality_flags"].append({"flag": "not_all_four_sets_completed"})
        out["set_count"] = len(sets)
        return out
    finally:
        con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--seed", type=int, default=512307)
    args = parser.parse_args()
    db = args.db or BASE / str(args.seed) / "dataset.sqlite3"
    print(json.dumps(summarize(db, args.seed), indent=2))
