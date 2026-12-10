"""Surrogate architectures (notebook Section 6.1) and the model input tensor (Section 5.2), used by the demo on the CPU:
verbatim copies of the notebook cells. Keep in sync with the notebook."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# ---- Section 6.1 · model architectures
class WaferCNN(nn.Module):
    """Spatial branch: global signature context + local feature sampled at the die position."""
    def __init__(self, d):
        super().__init__()
        blk = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.SiLU(), nn.MaxPool2d(2))
        self.s1, self.s2, self.s3, self.s4 = blk(3, 16), blk(16, 32), blk(32, 64), blk(64, 96)
        self.fc = nn.Sequential(nn.Linear(96 + 64, d), nn.SiLU())
    def forward(self, m, rc):
        f3 = self.s3(self.s2(self.s1(m))); f4 = self.s4(f3)
        loc = F.grid_sample(f3, (rc.flip(1) * 2 - 1).view(-1, 1, 1, 2), align_corners=False).flatten(1)
        return self.fc(torch.cat([f4.mean((2, 3)), loc], 1))

class SeqLSTM(nn.Module):
    """Sequential branch: bidirectional LSTM along the Cu/cap interface coordinate."""
    def __init__(self, d, c=3, h=48):
        super().__init__()
        self.lstm = nn.LSTM(c, h, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Linear(4 * h, d), nn.SiLU())
    def forward(self, s):
        o, _ = self.lstm(s)
        return self.fc(torch.cat([o.mean(1), o[:, -1]], 1))

class Encoder(nn.Module):
    def __init__(self, d, use_map=True, use_seq=True):
        super().__init__()
        self.cnn = WaferCNN(d) if use_map else None
        self.rnn = SeqLSTM(d) if use_seq else None
        self.out_dim = d * (int(use_map) + int(use_seq))
    def forward(self, m, rc, s):
        z = ([self.cnn(m, rc)] if self.cnn is not None else []) + ([self.rnn(s)] if self.rnn is not None else [])
        return torch.cat(z, 1)

class FusionCNNLSTM(nn.Module):
    """Multi-modal fusion network -> (bounded EM risk score via sigmoid, log10 time-to-nucleation)."""
    def __init__(self, d, use_map=True, use_seq=True):
        super().__init__()
        self.enc = Encoder(d, use_map, use_seq)
        self.head = nn.Sequential(nn.Linear(self.enc.out_dim, 128), nn.SiLU(), nn.Linear(128, 2))
    def forward(self, m, rc, s):
        o = self.head(self.enc(m, rc, s))
        return o[:, 0], o[:, 1]

class DeepONetEM(nn.Module):
    """Neural operator: branch = multi-modal encoder, trunk = MLP on (log-time, position).
    Predicts the whole stress field sigma(x, t)/sigma_ref at arbitrary query points plus the die's critical stress."""
    def __init__(self, d, p=64):
        super().__init__()
        self.enc = Encoder(d)
        self.branch = nn.Sequential(nn.Linear(self.enc.out_dim, 128), nn.SiLU(), nn.Linear(128, p))
        self.crit = nn.Sequential(nn.Linear(self.enc.out_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.trunk = nn.Sequential(nn.Linear(2, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, p))
        self.b0 = nn.Parameter(torch.zeros(1))
    def encode(self, m, rc, s):
        z = self.enc(m, rc, s)
        return self.branch(z), 0.05 + 1.1 * torch.sigmoid(self.crit(z)).squeeze(1)
    def forward(self, m, rc, s, q):
        b, crit = self.encode(m, rc, s)
        return b @ self.trunk(q).T + self.b0, crit

# ---- Section 5.2 · wafer-map tensor with the die-location channel
P = 64
DEVICE = "cpu"
_g = torch.arange(P, device=DEVICE, dtype=torch.float32)
def map_tensor(w2, rc):
    r = rc[:, 0].view(-1, 1, 1) * P - 0.5; c = rc[:, 1].view(-1, 1, 1) * P - 0.5
    blob = torch.exp(-((_g.view(1, -1, 1) - r) ** 2 + (_g.view(1, 1, -1) - c) ** 2) / (2 * 1.5 ** 2))
    return torch.cat([w2, blob.unsqueeze(1)], 1)
