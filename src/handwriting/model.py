"""PyTorch reimplementation of the handwriting synthesis model (Graves 2013, sjvasquez implementation).

Architecture: 3x LSTM(400) with Gaussian window attention (10 components) between layers 1 and 2,
output as a mixture of 20 bivariate Gaussians + Bernoulli for "pen up".
Input/output per time step: (dx, dy, eos) as normalized offsets.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .alphabet import Alphabet


@dataclass
class State:
    h1: torch.Tensor
    c1: torch.Tensor
    h2: torch.Tensor
    c2: torch.Tensor
    h3: torch.Tensor
    c3: torch.Tensor
    kappa: torch.Tensor
    w: torch.Tensor
    phi: torch.Tensor


class HandwritingRNN(nn.Module):
    def __init__(self, n_chars: int, lstm_size: int = 400, n_attn: int = 10, n_mix: int = 20):
        super().__init__()
        self.n_chars, self.lstm_size, self.n_attn, self.n_mix = n_chars, lstm_size, n_attn, n_mix
        H, V = lstm_size, n_chars
        self.lstm1 = nn.LSTMCell(V + 3, H)
        self.attention = nn.Linear(V + 3 + H, 3 * n_attn)
        self.lstm2 = nn.LSTMCell(3 + H + V, H)
        self.lstm3 = nn.LSTMCell(3 + H + V, H)
        self.gmm = nn.Linear(H, 6 * n_mix + 1)

    # ------------------------------------------------------------------ State
    def zero_state(self, B: int, U: int, device) -> State:
        z = lambda n: torch.zeros(B, n, device=device)
        H = self.lstm_size
        return State(z(H), z(H), z(H), z(H), z(H), z(H), z(self.n_attn), z(self.n_chars), z(U))

    # ------------------------------------------------------------------ single time step
    def step(self, x: torch.Tensor, s: State, onehot: torch.Tensor, mask: torch.Tensor) -> State:
        """x: [B,3]; onehot: [B,U,V]; mask: [B,U] (1 = valid character)."""
        h1, c1 = self.lstm1(torch.cat([s.w, x], 1), (s.h1, s.c1))
        a = F.softplus(self.attention(torch.cat([s.w, x, h1], 1)))
        alpha, beta, kappa = a.chunk(3, 1)
        kappa = s.kappa + kappa / 25.0
        beta = beta.clamp(min=0.01)
        U = onehot.shape[1]
        u = torch.arange(U, device=x.device, dtype=x.dtype).view(1, 1, U)
        phi = (alpha.unsqueeze(2) * torch.exp(-(kappa.unsqueeze(2) - u) ** 2 / beta.unsqueeze(2))).sum(1)  # [B,U]
        w = torch.bmm((phi * mask).unsqueeze(1), onehot).squeeze(1)  # [B,V]
        h2, c2 = self.lstm2(torch.cat([x, h1, w], 1), (s.h2, s.c2))
        h3, c3 = self.lstm3(torch.cat([x, h2, w], 1), (s.h3, s.c3))
        return State(h1, c1, h2, c2, h3, c3, kappa, w, phi)

    def split_params(self, z: torch.Tensor):
        M = self.n_mix
        return torch.split(z, [M, 2 * M, M, 2 * M, 1], dim=-1)  # pis, sigmas, rhos, mus, es (raw values)

    # ------------------------------------------------------------------ Training
    def forward_teacher(self, x, onehot, mask, state: State | None = None):
        """Teacher forcing over [B,T,3]. Returns raw GMM parameters [B,T,121] and the final state."""
        B, T, _ = x.shape
        s = state or self.zero_state(B, onehot.shape[1], x.device)
        outs = []
        for t in range(T):
            s = self.step(x[:, t], s, onehot, mask)
            outs.append(s.h3)
        return self.gmm(torch.stack(outs, 1)), s

    def forward_fast(self, x, onehot, mask):
        """Like forward_teacher, but only LSTM1+attention run step by step; LSTM2/3 run in one pass (cuDNN/MIOpen)."""
        B, T, _ = x.shape
        s = self.zero_state(B, onehot.shape[1], x.device)
        h1s, ws = [], []
        u = torch.arange(onehot.shape[1], device=x.device, dtype=x.dtype).view(1, 1, -1)
        w, h1, c1, kappa = s.w, s.h1, s.c1, s.kappa
        for t in range(T):
            xt = x[:, t]
            h1, c1 = self.lstm1(torch.cat([w, xt], 1), (h1, c1))
            a = F.softplus(self.attention(torch.cat([w, xt, h1], 1)))
            alpha, beta, kap = a.chunk(3, 1)
            kappa = kappa + kap / 25.0
            beta = beta.clamp(min=0.01)
            phi = (alpha.unsqueeze(2) * torch.exp(-(kappa.unsqueeze(2) - u) ** 2 / beta.unsqueeze(2))).sum(1)
            w = torch.bmm((phi * mask).unsqueeze(1), onehot).squeeze(1)
            h1s.append(h1); ws.append(w)
        H1, W = torch.stack(h1s, 1), torch.stack(ws, 1)
        zeros = torch.zeros(1, B, self.lstm_size, device=x.device)

        def run(cell, inp):
            out, _, _ = torch._VF.lstm(inp, (zeros, zeros), [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh],
                                       True, 1, 0.0, self.training, False, True)
            return out
        H2 = run(self.lstm2, torch.cat([x, H1, W], 2))
        H3 = run(self.lstm3, torch.cat([x, H2, W], 2))
        return self.gmm(H3)

    def nll(self, z, y, lengths, eps=1e-8):
        """Negative log-likelihood as in the original (mean over valid time steps)."""
        pis, sig, rho, mu, es = self.split_params(z)
        pis = F.log_softmax(pis, -1)
        s1, s2 = torch.exp(sig).clamp(min=1e-4).chunk(2, -1)
        m1, m2 = mu.chunk(2, -1)
        rho = torch.tanh(rho).clamp(-1 + eps, 1 - eps)
        y1, y2, y3 = y[..., 0:1], y[..., 1:2], y[..., 2:3]
        d1, d2 = (y1 - m1) / s1, (y2 - m2) / s2
        Z = d1 ** 2 + d2 ** 2 - 2 * rho * d1 * d2
        one_m_r2 = 1 - rho ** 2
        log_g = -Z / (2 * one_m_r2) - torch.log(2 * np.pi * s1 * s2 * torch.sqrt(one_m_r2))
        log_gmm = torch.logsumexp(pis + log_g, -1).clamp(min=np.log(eps))
        log_bern = -F.binary_cross_entropy_with_logits(es.squeeze(-1), y3.squeeze(-1), reduction="none")
        nll = -(log_gmm + log_bern)
        T = y.shape[1]
        m = (torch.arange(T, device=y.device)[None] < lengths[:, None]).float()
        m = m * torch.isfinite(nll).float()
        nll = torch.where(m > 0, nll, torch.zeros_like(nll))
        return nll.sum() / m.sum().clamp(min=1)

    # ------------------------------------------------------------------ Sampling
    @torch.no_grad()
    def sample_output(self, h3, bias):
        """Samples (dx, dy, eos) from the GMM output; bias [B] makes the handwriting neater."""
        pis, sig, rho, mu, es = self.split_params(self.gmm(h3))
        b = bias[:, None]
        pis = torch.softmax(pis * (1 + b), -1)
        pis = torch.where(pis < 0.01, torch.zeros_like(pis), pis)
        s1, s2 = torch.exp(sig - b).clamp(min=1e-4).chunk(2, -1)
        m1, m2 = mu.chunk(2, -1)
        rho = torch.tanh(rho).clamp(-1 + 1e-8, 1 - 1e-8)
        es = torch.sigmoid(es).clamp(1e-8, 1 - 1e-8)
        es = torch.where(es < 0.01, torch.zeros_like(es), es)
        idx = torch.multinomial(pis, 1)  # [B,1]
        g = lambda t: t.gather(1, idx).squeeze(1)
        m1, m2, s1, s2, rho = g(m1), g(m2), g(s1), g(s2), g(rho)
        n1, n2 = torch.randn_like(m1), torch.randn_like(m1)
        x1 = m1 + s1 * n1
        x2 = m2 + s2 * (rho * n1 + torch.sqrt(1 - rho ** 2) * n2)
        e = torch.bernoulli(es.squeeze(1))
        return torch.stack([x1, x2, e], 1)

    @torch.no_grad()
    def generate(self, char_ids: list[np.ndarray], bias: list[float],
                 primes: list[np.ndarray | None] | None = None, max_steps: list[int] | None = None,
                 device="cpu") -> list[np.ndarray]:
        """Generates stroke sequences (offsets) for several lines in parallel.

        char_ids: encoded characters per line (incl. prime text + end token 0).
        primes: optional prime strokes [T,3] per line (style reference).
        """
        B = len(char_ids)
        U = max(len(c) for c in char_ids)
        ids = torch.zeros(B, U, dtype=torch.long)
        mask = torch.zeros(B, U)
        lens = torch.tensor([len(c) for c in char_ids])
        for i, c in enumerate(char_ids):
            ids[i, :len(c)] = torch.as_tensor(c)
            mask[i, :len(c)] = 1
        onehot = F.one_hot(ids, self.n_chars).float().to(device)
        mask, lens = mask.to(device), lens.to(device)
        biast = torch.tensor(bias, dtype=torch.float32, device=device)
        s = self.zero_state(B, U, device)

        primes = primes or [None] * B
        if any(p is not None for p in primes):
            # feed prime strokes with teacher forcing; lines with a shorter prime keep their state
            P = max(len(p) for p in primes if p is not None)
            plen = torch.tensor([0 if p is None else len(p) for p in primes], device=device)
            xp = torch.zeros(B, P, 3, device=device)
            for i, p in enumerate(primes):
                if p is not None:
                    xp[i, :len(p)] = torch.as_tensor(p, dtype=torch.float32)
            for t in range(P):
                ns = self.step(xp[:, t], s, onehot, mask)
                keep = (t < plen).float()[:, None]
                s = State(*[keep * a + (1 - keep) * b for a, b in zip(vars(ns).values(), vars(s).values())])
            x = self.sample_output(s.h3, biast)
            # lines without a prime start with "pen up"
            noprime = (plen == 0)
            x[noprime] = torch.tensor([0.0, 0.0, 1.0], device=device)
        else:
            x = torch.zeros(B, 3, device=device)
            x[:, 2] = 1

        limit = max(max_steps) if max_steps else 40 * U
        mlim = torch.tensor(max_steps or [limit] * B, device=device)
        out = torch.zeros(limit, B, 3, device=device)
        done = torch.zeros(B, dtype=torch.bool, device=device)
        clean = torch.zeros(B, dtype=torch.bool, device=device)  # reached the end of the text cleanly
        n_out = torch.zeros(B, dtype=torch.long, device=device)
        align = torch.zeros(limit, B, dtype=torch.long, device=device)  # character index per output point
        for t in range(limit):
            s = self.step(x, s, onehot, mask)
            x = self.sample_output(s.h3, biast)
            out[t] = torch.where(done[:, None], torch.zeros_like(x), x)
            n_out += (~done).long()
            char_idx = s.phi.argmax(1)
            align[t] = char_idx
            ok = ((char_idx >= lens - 1) & (x[:, 2] == 1)) | (char_idx >= lens)
            clean = clean | (ok & ~done)
            done = done | ok | (t + 1 >= mlim)
            if t % 16 == 0 and bool(done.all()):
                break
        out = out.permute(1, 0, 2).cpu().numpy()
        self.last_clean = clean.cpu().numpy().tolist()
        al = align.permute(1, 0).cpu().numpy()
        self.last_align = [al[i, :int(n_out[i])] for i in range(B)]
        return [out[i, :int(n_out[i])] for i in range(B)]


def load_sjvasquez(npz_path: str) -> HandwritingRNN:
    """Loads the converted TF weights (alphabet: Alphabet.sjvasquez())."""
    d = np.load(npz_path)
    alpha = Alphabet.sjvasquez()
    m = HandwritingRNN(len(alpha))

    def lstm(cell: nn.LSTMCell, k, b, n_in):
        k, b = torch.as_tensor(d[k]), torch.as_tensor(d[b])
        # TF: [in+h, 4H], Gates i, j, f, o  ->  torch: [4H, in] Gates i, f, g(=j), o
        i, j, f, o = k.chunk(4, 1)
        bi, bj, bf, bo = b.chunk(4)
        k = torch.cat([i, f, j, o], 1)
        b = torch.cat([bi, bf + 1.0, bj, bo])  # forget_bias=1.0 is added at runtime in TF
        cell.weight_ih.data.copy_(k[:n_in].T)
        cell.weight_hh.data.copy_(k[n_in:].T)
        cell.bias_ih.data.copy_(b)
        cell.bias_hh.data.zero_()

    V = len(alpha)
    lstm(m.lstm1, "lstm_cell.kernel", "lstm_cell.bias", V + 3)
    lstm(m.lstm2, "lstm_cell_1.kernel", "lstm_cell_1.bias", 3 + 400 + V)
    lstm(m.lstm3, "lstm_cell_2.kernel", "lstm_cell_2.bias", 3 + 400 + V)
    m.attention.weight.data.copy_(torch.as_tensor(d["attention.weights"]).T)
    m.attention.bias.data.copy_(torch.as_tensor(d["attention.biases"]))
    m.gmm.weight.data.copy_(torch.as_tensor(d["gmm.weights"]).T)
    m.gmm.bias.data.copy_(torch.as_tensor(d["gmm.biases"]))
    return m
