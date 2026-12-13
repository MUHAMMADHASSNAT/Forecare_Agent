"""LSTM and a compact Temporal Fusion Transformer (TFT) in plain PyTorch.

The TFT follows Lim et al. (2021): variable selection, LSTM encoder-decoder, gated
residual networks and interpretable attention. It is small enough for a laptop CPU, and
static covariates are left out because each dataset has a single hospital.

Both networks read the past 7 days and output, for each of the next 72 hours, a mean
and the 10th and 90th percentiles. The mean is a learned correction to the 28-day moving
average, the same starting point as XGBoost.
"""
import copy

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.forecasting.baselines import moving_average
from src.forecasting.dataset import HORIZON

ENCODER = 168
# Calendar columns grouped into variables: hour, time of year, weekday, holiday, Ramadan, Eid
GROUPS = [6, 2, 7, 1, 1, 1]


def batch(s, origins):
    """Inputs known at each origin. Arrivals are divided by the last 7 days' mean."""
    o = np.asarray(origins)
    scale = s.scale(o)
    past = o[:, None] + np.arange(-ENCODER, 0)
    future = o[:, None] + np.arange(HORIZON)
    cal = s.calendar.values
    base = np.maximum(moving_average(s, o), 0.05)
    level = np.log(base.mean(axis=1) / scale)[:, None]          # 28-day level vs 7-day level
    prof = base / scale[:, None]
    prof_past = np.take_along_axis(base, (np.arange(-ENCODER, 0) % 24)[None].repeat(len(o), 0), 1) / scale[:, None]
    enc = np.concatenate([(s.filled[past] / scale[:, None])[..., None], np.isnan(s.y[past])[..., None],
                          prof_past[..., None], np.repeat(level, ENCODER, 1)[..., None], cal[past]], -1)
    dec = np.concatenate([prof[..., None], np.repeat(level, HORIZON, 1)[..., None], cal[future]], -1)
    f = lambda a: torch.as_tensor(np.asarray(a, dtype="float32"))
    return f(enc), f(dec), f(prof), f(scale)


class Head(nn.Module):
    """Turns hidden states into mean, 10th and 90th percentile (in scaled units)."""
    def __init__(self, d):
        super().__init__()
        self.out = nn.Linear(d, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, profile):
        r = self.out(x)
        mean = profile * torch.exp(r[..., 0].clamp(-3, 3))
        lo = mean * torch.sigmoid(r[..., 1])
        hi = mean + F.softplus(r[..., 2])
        return mean, lo, hi


class LSTMNet(nn.Module):
    def __init__(self, d=32, dropout=0.1):
        super().__init__()
        n = sum(GROUPS)
        self.enc = nn.LSTM(4 + n, d, batch_first=True)
        self.dec = nn.LSTM(2 + n, d, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = Head(d)

    def forward(self, enc, dec, profile):
        _, state = self.enc(enc)
        return self.head(self.drop(self.dec(dec, state)[0]), profile)


class GRN(nn.Module):
    """Gated residual network: lets the model skip layers it does not need."""
    def __init__(self, d_in, d, d_out=None, dropout=0.1):
        super().__init__()
        d_out = d_out or d
        self.a, self.b = nn.Linear(d_in, d), nn.Linear(d, d)
        self.gate = nn.Linear(d, 2 * d_out)
        self.skip = nn.Identity() if d_in == d_out else nn.Linear(d_in, d_out)
        self.norm, self.drop = nn.LayerNorm(d_out), nn.Dropout(dropout)

    def forward(self, x):
        z = self.drop(self.b(F.elu(self.a(x))))
        return self.norm(self.skip(x) + F.glu(self.gate(z), -1))


class VariableSelection(nn.Module):
    """Embeds each variable and learns how much weight it gets at each hour."""
    def __init__(self, sizes, d, dropout):
        super().__init__()
        self.sizes = sizes
        self.embed = nn.ModuleList(nn.Linear(k, d) for k in sizes)
        self.weights = GRN(d * len(sizes), d, len(sizes), dropout)
        self.each = nn.ModuleList(GRN(d, d, dropout=dropout) for _ in sizes)

    def forward(self, x):
        e = [m(v) for m, v in zip(self.embed, x.split(self.sizes, -1))]
        w = torch.softmax(self.weights(torch.cat(e, -1)), -1)
        return (torch.stack([g(v) for g, v in zip(self.each, e)], -1) * w.unsqueeze(-2)).sum(-1)


class TFTNet(nn.Module):
    def __init__(self, d=16, dropout=0.1, heads=4):
        super().__init__()
        self.sel_enc = VariableSelection([1, 1, 1, 1, *GROUPS], d, dropout)
        self.sel_dec = VariableSelection([1, 1, *GROUPS], d, dropout)
        self.enc, self.dec = nn.LSTM(d, d, batch_first=True), nn.LSTM(d, d, batch_first=True)
        self.gate1, self.norm1 = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        self.enrich = GRN(d, d, dropout=dropout)
        # Interpretable attention: every head shares one value projection.
        self.heads, self.dk = heads, d // heads
        self.q, self.k = nn.Linear(d, heads * self.dk), nn.Linear(d, heads * self.dk)
        self.v, self.proj = nn.Linear(d, self.dk), nn.Linear(self.dk, d)
        self.gate2, self.norm2 = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        self.ff = GRN(d, d, dropout=dropout)
        self.gate3, self.norm3 = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.head = Head(d)
        # A future hour may attend to the past and to itself or earlier future hours.
        pos = torch.arange(ENCODER + HORIZON)
        self.register_buffer("mask", pos[None] > pos[ENCODER:, None], persistent=False)

    def forward(self, enc, dec, profile):
        e, d = self.sel_enc(enc), self.sel_dec(dec)
        he, state = self.enc(e)
        hd, _ = self.dec(d, state)
        x = self.norm1(torch.cat([e, d], 1) + F.glu(self.gate1(self.drop(torch.cat([he, hd], 1))), -1))
        local = x[:, ENCODER:]
        x = self.enrich(x)
        b, n, _ = x.shape
        q = self.q(x[:, ENCODER:]).view(b, HORIZON, self.heads, self.dk).transpose(1, 2)
        k = self.k(x).view(b, n, self.heads, self.dk).transpose(1, 2)
        att = (q @ k.transpose(-1, -2) / self.dk ** 0.5).masked_fill(self.mask, -1e9).softmax(-1).mean(1)
        z = self.proj(att @ self.v(x))
        z = self.norm2(x[:, ENCODER:] + F.glu(self.gate2(self.drop(z)), -1))
        z = self.norm3(local + F.glu(self.gate3(self.ff(z)), -1))
        return self.head(z, profile)


def loss_fn(out, y, scale):
    """Poisson loss for the mean plus pinball loss for the two percentiles."""
    mean, lo, hi = out
    ok = ~torch.isnan(y)
    s = scale[:, None].expand_as(y)[ok]
    y, mean, lo, hi = y[ok], mean[ok] * s, lo[ok] * s, hi[ok] * s
    pin = lambda q, a: torch.maximum(a * (y - q), (a - 1) * (y - q)).mean()
    return (mean - y * torch.log(mean + 1e-6)).mean() + pin(lo, 0.1) + pin(hi, 0.9)


NETS = {"lstm": LSTMNet, "tft": TFTNet}


class Neural:
    def __init__(self, kind, d):
        self.kind, self.d = kind, d

    def fit(self, s, seed=0, epochs=20, patience=4, per_epoch=6400, size=64, lr=2e-3, log=print):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.net = NETS[self.kind](self.d)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-3)
        train, val = s.origins("train", 1), s.origins("val", 13)
        self.val_loss, best, wait = float("inf"), None, 0
        for epoch in range(epochs):
            self.net.train()
            pick = rng.choice(train, min(per_epoch, len(train)), replace=False)
            for i in range(0, len(pick), size):
                o = pick[i:i + size]
                enc, dec, prof, scale = batch(s, o)
                loss = loss_fn(self.net(enc, dec, prof), torch.as_tensor(s.targets(o), dtype=torch.float32), scale)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            v = self._val(s, val)
            log(f"    {self.kind} d={self.d} seed={seed} epoch={epoch + 1} val_loss={v:.4f}", flush=True)
            if v < self.val_loss - 1e-5:
                self.val_loss, best, wait = v, copy.deepcopy(self.net.state_dict()), 0
            else:
                wait += 1
                if wait >= patience:
                    break
        self.net.load_state_dict(best)
        return self

    @torch.no_grad()
    def _val(self, s, origins):
        self.net.eval()
        tot = [loss_fn(self.net(*(b := batch(s, o))[:3]), torch.as_tensor(s.targets(o), dtype=torch.float32), b[3]).item() * len(o)
               for o in np.array_split(origins, max(1, len(origins) // 128))]
        return sum(tot) / len(origins)

    @torch.no_grad()
    def predict(self, s, origins):
        self.net.eval()
        out = []
        for o in np.array_split(np.asarray(origins), max(1, len(origins) // 128)):
            enc, dec, prof, scale = batch(s, o)
            out.append([(v * scale[:, None]).numpy() for v in self.net(enc, dec, prof)])
        return tuple(np.concatenate(p).astype("float64") for p in zip(*out))

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": self.kind, "d": self.d, "state": self.net.state_dict()}, folder / f"{self.kind}.pt")

    @classmethod
    def load(cls, path):
        c = torch.load(path, weights_only=True)
        self = cls(c["kind"], c["d"])
        self.net = NETS[self.kind](self.d)
        self.net.load_state_dict(c["state"])
        return self
