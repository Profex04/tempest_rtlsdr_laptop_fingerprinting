"""Grouped development, cross-height transfer and full-data refit of the waterfall CNN."""

import argparse
import json
from pathlib import Path
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from cnn_data import CACHE, OUT
from waterfall_cnn import WaterfallCNN, optimizer, LABELS, CROPS

SEEDS = (11, 29, 47)
N_EPOCH = 60
VARIANTS = ("four", "single", "shuffled")


def metrics(y, p):
    y = np.asarray(y)
    cm = np.bincount(y * 4 + p.argmax(1), minlength=16).reshape(4, 4)
    tp = cm.diagonal()
    rec = tp / cm.sum(1)
    loss = -np.log(p[np.arange(len(y)), y].clip(1e-10))
    return dict(
        ba=float(rec.mean()),
        active=float(rec[1:].mean()),
        acc=float(tp.sum() / len(y)),
        f1=float((2 * tp / (cm.sum(1) + cm.sum(0))).mean()),
        cm=cm.tolist(),
        loss=float(np.mean([loss[y == k].mean() for k in range(4)])),
    )


def load_data(cache, variant):
    kind = "four" if variant == "four" else "single"
    data = np.load(cache / f"{kind}.npy")
    if variant == "shuffled":
        # Preserve simultaneous information in all four single-tuning crops.
        rng = np.random.default_rng(195)
        for i in range(len(data)):
            data[i] = data[i][:, :, rng.permutation(1000), :]
    return data


def scales(data, idx, kind):
    # Exclude the masked DC stripe from the variance denominator.
    crops = CROPS[kind]
    n = (
        np.array([np.sum(abs(np.arange(s, s + 256) - 2048) > 4) for _, s in crops])[
            :, None
        ]
        * 1000
        * len(idx)
    )
    total = np.zeros((4, 2))
    ss = np.zeros_like(total)
    for i in idx:
        total += data[i].sum((2, 3), dtype=np.float64)
        ss += np.square(data[i]).sum((2, 3), dtype=np.float64)
    return np.sqrt(np.maximum(ss / n - (total / n) ** 2, 0.01)).astype("f")


def learn_rate(epoch):
    if epoch < 5:
        return 0.0001 + 0.0009 * epoch / 4
    return 0.00001 + 0.00099 * 0.5 * (
        1 + math.cos(math.pi * (epoch - 4) / (N_EPOCH - 5))
    )


def run_fit(data, meta, train, test, kind, seed, epochs, device, save=None):
    assert set(meta[i]["set_id"] for i in train).isdisjoint(
        meta[i]["set_id"] for i in test
    )
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if device == "mps":
        torch.mps.manual_seed(seed)
    model = WaterfallCNN().to(device)
    opt = optimizer(model)
    assert sum(p.numel() for p in model.parameters()) == 9924
    y = np.array([r["label"] for r in meta])
    config = np.array([10 * r["label"] + r["workers"] for r in meta])
    queues = [train[config[train] == k] for k in np.unique(config)]
    assert len(queues) == 7 and len(set(map(len, queues))) == 1
    scale = scales(data, train, kind)
    x = torch.from_numpy(data).to(device) / torch.from_numpy(
        scale[:, :, None, None]
    ).to(device)
    target = torch.tensor(y, device=device, dtype=torch.long)
    weights = torch.tensor([2.0, 1.0, 1.0, 1.0], device=device)
    val = (
        [torch.as_tensor(b, device=device) for b in np.split(test, len(test) // 7)]
        if len(test)
        else []
    )

    def evaluate():
        model.eval()
        with torch.no_grad():
            return (
                torch.cat([model(x.index_select(0, b)).softmax(1) for b in val])
                .cpu()
                .numpy()
            )

    preds = []
    history = []
    for ep in range(epochs):
        model.train()
        for group in opt.param_groups:
            group["lr"] = learn_rate(ep)
        batches = np.stack([rng.permutation(q) for q in queues], axis=1)
        losses = []
        for b in batches:
            ids = torch.as_tensor(b, device=device)
            opt.zero_grad(set_to_none=True)
            z = model(x.index_select(0, ids))
            loss = F.cross_entropy(z, target.index_select(0, ids), weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            opt.step()
            losses.append(loss.detach())
        history.append(float(torch.stack(losses).mean().item()))
        if not math.isfinite(history[-1]):
            raise ArithmeticError(f"Nonfinite loss at {ep + 1}")
        if save is None:
            preds.append(evaluate())
    if save is not None:
        if val:
            preds.append(evaluate())
        torch.save(
            dict(
                state={k: v.cpu() for k, v in model.state_dict().items()},
                labels=LABELS,
                crops=CROPS[kind],
                scale=torch.from_numpy(scale),
                epochs=int(epochs),
                seed=seed,
                train_sets=sorted({meta[i]["set_id"] for i in train}),
                training_loss=history,
            ),
            save,
        )
    return np.asarray(preds), np.asarray(history)


def run(args, variant):
    start = time.monotonic()
    kind = "four" if variant == "four" else "single"
    dest = OUT / variant
    dest.mkdir(exist_ok=True, parents=True)
    meta = json.loads((args.cache / "trials.json").read_text())
    assert meta == json.loads((OUT / "trials.json").read_text())
    data = load_data(args.cache, variant)
    y = np.array([r["label"] for r in meta])
    dev = np.arange(56)
    test = np.arange(56, 112)
    prob = np.full((3, N_EPOCH, 56, 4), np.nan)
    tr_loss = np.empty((3, 4, N_EPOCH))
    summary = dict(
        device=args.device, variant=variant, seeds=SEEDS, torch=str(torch.__version__)
    )
    for i, seed in enumerate(SEEDS):
        for j, v in enumerate(np.split(dev, 4)):
            ck = dest / f"fold{j}_{seed}.npz"
            if args.resume and ck.exists():
                with np.load(ck, allow_pickle=False) as z:
                    pred, loss = z["p"], z["loss"]
            else:
                pred, loss = run_fit(
                    data,
                    meta,
                    np.setdiff1d(dev, v),
                    v,
                    kind,
                    seed,
                    N_EPOCH,
                    args.device,
                )
                np.savez(ck, p=pred, loss=loss, validation=v)
            prob[i][:, v] = pred
            tr_loss[i, j] = loss
            print(
                f"{variant} seed {seed} fold {j + 1}/4, training CE {loss[0]:.3f} -> {loss[-1]:.3f}, elapsed {time.monotonic() - start:.0f}s",
                flush=True,
            )
    assert np.allclose(prob.sum(-1), 1, atol=1e-4)
    curves = np.array([[metrics(y[dev], p)["loss"] for p in seed_p] for seed_p in prob])
    best = int(curves.mean(0).argmin())
    chosen = prob[:, best]
    summary.update(
        epochs=best + 1,
        dev=metrics(y[dev], chosen.mean(0)),
        dev_seeds=[metrics(y[dev], p) for p in chosen],
        folds=[metrics(y[v], chosen.mean(0)[v]) for v in np.split(dev, 4)],
        mean_train_loss=tr_loss.mean((0, 1)).tolist(),
        mean_val_loss=curves.mean(0).tolist(),
    )
    print(
        variant, "selected epoch", best + 1, "development", summary["dev"], flush=True
    )
    transfer = []
    for seed in SEEDS:
        p, _ = run_fit(
            data,
            meta,
            dev,
            test,
            kind,
            seed,
            best + 1,
            args.device,
            dest / f"transfer_{seed}.pt",
        )
        transfer.append(p[0])
    transfer = np.asarray(transfer)
    summary.update(
        transfer=metrics(y[test], transfer.mean(0)),
        transfer_seeds=[metrics(y[test], p) for p in transfer],
        seconds=time.monotonic() - start,
    )
    np.savez(dest / "predictions.npz", dev=chosen, transfer=transfer, truth=y)
    (dest / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        variant,
        "transfer",
        summary["transfer"],
        "seconds",
        round(summary["seconds"]),
        flush=True,
    )


def refit(args, variant):
    if variant == "shuffled":
        raise ValueError("Shuffle is a control only")
    dest = OUT / variant
    info = json.loads((dest / "results.json").read_text())
    data = load_data(args.cache, variant)
    meta = json.loads((args.cache / "trials.json").read_text())
    assert meta == json.loads((OUT / "trials.json").read_text())
    for seed in SEEDS:
        run_fit(
            data,
            meta,
            np.arange(len(meta)),
            np.array([], int),
            variant,
            seed,
            info["epochs"],
            args.device,
            dest / f"all_{seed}.pt",
        )
        print(
            "Refit", variant, seed, info["epochs"], "epochs on all 16 sets", flush=True
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Reuse finished folds with identical inputs and code",
    )
    ap.add_argument(
        "--refit",
        action="store_true",
        help="After evaluation, fit deployable versions on all trials",
    )
    args = ap.parse_args()
    print("PyTorch", torch.__version__, "device", args.device, flush=True)
    for variant in args.variants:
        if args.refit:
            if variant != "shuffled":
                refit(args, variant)
        else:
            run(args, variant)
