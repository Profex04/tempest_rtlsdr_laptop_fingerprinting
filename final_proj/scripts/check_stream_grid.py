"""Unlabelled tuning-offset control. Save only collapsed grid statistics."""

import json
from datetime import datetime, timezone
import numpy as np
from capture_waterfall_dataset import record_iq, waterfall, RTL
from stream_band_analysis import BANDS, INDEX, OUT


def main():
    # 6 bins up moves a signal fixed in RF by -6 receiver bins.
    # Drop one group next to the central guard in both independent strips.
    idx = INDEX.reshape(2, -1)[:, 16:-16].ravel()
    now = datetime.now(timezone.utc).isoformat()
    powers = []
    summary = []
    for shift in (0, 6, 6, 0):
        hz = BANDS[0] + 500 * shift
        cap = record_iq(str(RTL), hz)
        x, rails = waterfall(cap.iq)
        p = x.mean(0, dtype=float)
        # Identical absolute frequency mask on both tunings.
        block = p[idx - shift].reshape(-1, 16)
        residual = block - block.mean(axis=1, keepdims=True)
        powers.append(p)
        phase = residual.mean(0)
        item = dict(
            center_hz=hz,
            start=cap.started_at,
            rail_fraction=rails,
            phase_db=phase.tolist(),
            peak_rf_index=int(phase.argmax()),
            peak_receiver_index=int((phase.argmax() - shift) % 16),
        )
        summary.append(item)
        print(
            hz,
            item["peak_rf_index"],
            item["peak_receiver_index"],
            phase.max(),
            flush=True,
        )

    def corr(a, b):
        x = np.array([a, b]).reshape(2, -1, 16)
        return float(np.corrcoef((x - x.mean(2, keepdims=True)).reshape(2, -1))[0, 1])

    before = (powers[0] + powers[3]) / 2
    after = (powers[1] + powers[2]) / 2
    report = dict(
        start=now,
        measurements=summary,
        matched_rf=corr(before[idx], after[idx - 6]),
        matched_receiver=corr(before[idx], after[idx]),
    )
    print("RF vs receiver", report["matched_rf"], report["matched_receiver"])
    path = OUT / ("grid_control_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
