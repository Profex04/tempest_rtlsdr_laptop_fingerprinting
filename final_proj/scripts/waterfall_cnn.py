"""Shared, axis-specific RF waterfall CNN. Input B x 4 x 2 x 1000 x 256."""

import time
import torch
from torch import nn
from torch.nn import functional as F

LABELS = ("idle", "compute", "memory", "mixed")
# Each tuple is (receiver center in Hz, first column). Four synchronous
# subwindows in "single" cover the observed comb inside a single tuning.
CROPS = {
    "four": ((69499997, 2360), (154600000, 1920), (177400000, 1920), (221677000, 2420)),
    "single": tuple((69499997, i) for i in (816, 1072, 1584, 2352)),
}


class Temporal(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.conv = nn.Conv1d(
            16, 16, 3, padding=dilation, dilation=dilation, bias=False
        )
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        h = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return x + self.drop(F.silu(self.conv(h)))


def local(i, o, k):
    return [
        nn.Conv2d(i, o, k, padding=(k[0] // 2, k[1] // 2), bias=False),
        nn.GroupNorm(4, o),
        nn.SiLU(),
    ]


class WaterfallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            *local(2, 8, (1, 5)),
            *local(8, 8, (7, 1)),
            nn.AvgPool2d((4, 1)),
            nn.MaxPool2d((1, 2)),
            *local(8, 16, (1, 5)),
            *local(16, 16, (5, 1)),
            nn.AvgPool2d((2, 1)),
            nn.MaxPool2d((1, 4)),
        )
        self.sequence = nn.Sequential(
            nn.Conv1d(128, 16, 1), *(Temporal(2**i) for i in range(6))
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(128, 4))

    def embedding(self, x):
        b = x.shape[0]
        h = self.local(x.flatten(0, 1))
        h = h.reshape(b * 4, 16, 125, 4, 8)
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=-1)
        h = self.sequence(h.transpose(2, 3).reshape(b * 4, 128, 125))
        m = h.mean(-1)
        sd = ((h - m.unsqueeze(-1)).square().mean(-1) + 1e-8).sqrt()
        return torch.cat([m, sd], dim=1).reshape(b, 128)

    def forward(self, x):
        return self.head(self.embedding(x))


def optimizer(model):
    groups = [
        dict(
            params=[p for p in model.parameters() if (p.ndim > 1) == decay],
            weight_decay=0.01 if decay else 0.0,
        )
        for decay in (True, False)
    ]
    return torch.optim.AdamW(groups, lr=0.001, foreach=False)


if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(11)
    net = WaterfallCNN().to(device)
    print(device, sum(p.numel() for p in net.parameters()), flush=True)
    opt = optimizer(net)
    x = torch.randn(7, 4, 2, 1000, 256, device=device)
    y = torch.tensor([0, 1, 1, 2, 2, 3, 3], device=device)
    for i in range(6):
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x), y)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=False)
        opt.step()
        if device == "mps":
            torch.mps.synchronize()
        print(
            i,
            round(time.perf_counter() - start, 4),
            loss.item(),
            norm.item(),
            flush=True,
        )
