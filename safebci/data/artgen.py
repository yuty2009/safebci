"""Generic artifact generators for safety-monitor training and optional decoder augmentation.

The procedural generator avoids the evaluation suite's specific structures (perturb.py): no recorded EOG/EMG waveforms,
no EOG propagation matrix, no periodic (square/NPP/mains) interference, no step (electrode pop), no flat channels.
Instead it samples from a broad family of random sources:
  noise     : colored noise, PSD ~ 1/f^alpha (alpha ~ U[0, 2]) restricted to a random band, random envelope
  transient : 1-6 Gaussian / biphasic bumps of random width (15-400 ms)
  gain      : multiplicative per-channel gain drift (lognormal), i.e. impedance / contact changes
and mixes additive sources through a random spatial map (focal: 1-3 channels, or diffuse: all channels with
random smooth weights). Additive severity is drawn as SNR ~ U[snr_lo, snr_hi] dB w.r.t. the trial RMS.
All additive parts go through the same band-pass as the data.
"""
import numpy as np

from safebci import config
from safebci.data.perturb import bandpass


def _colored(rng, T, fs, alpha, f_lo, f_hi):
    f = np.fft.rfftfreq(T, 1 / fs)
    amp = np.zeros_like(f)
    m = (f >= f_lo) & (f <= f_hi) & (f > 0)
    amp[m] = f[m] ** (-alpha / 2)
    spec = amp * np.exp(2j * np.pi * rng.random(len(f)))
    x = np.fft.irfft(spec, n=T)
    return x / (x.std() + 1e-12)


def _envelope(rng, T):
    if rng.random() < 0.5:
        return np.ones(T)
    L = int(T * rng.uniform(0.1, 0.8))
    s = rng.integers(0, T - L + 1)
    e = np.zeros(T)
    e[s:s + L] = np.hanning(L)
    return e


def _transient(rng, T, fs):
    t = np.arange(T)
    x = np.zeros(T)
    for _ in range(rng.integers(1, 7)):
        c, w = rng.uniform(0, T), rng.uniform(0.015, 0.4) * fs
        g = np.exp(-0.5 * ((t - c) / w) ** 2)
        if rng.random() < 0.5:
            g = -(t - c) / w * g  # biphasic
        x += rng.choice([-1, 1]) * rng.uniform(0.3, 1) * g
    return x / (np.abs(x).max() + 1e-12)


def _spatial(rng, C):
    if C <= 3 or rng.random() < 0.5:  # focal
        w = np.zeros(C)
        k = rng.integers(1, min(3, C) + 1)
        w[rng.choice(C, k, replace=False)] = rng.uniform(0.5, 1, k) * rng.choice([-1, 1], k)
        return w
    base = rng.uniform(0.2, 1, C)  # diffuse, smooth along the channel montage order
    base = np.convolve(base, np.ones(5) / 5, mode="same")
    return base * (1 if rng.random() < 0.8 else rng.choice([-1, 1], C))


def procedural(X, rng, band, snr_lo=-12.0, snr_hi=18.0, fs=config.SFREQ, p_gain=0.2):
    """Return (X_perturbed, kind, snr_db) for a batch X (N, C, T)."""
    N, C, T = X.shape
    art = np.zeros_like(X, dtype=np.float64)
    Xp = X.astype(np.float64).copy()
    kinds = np.empty(N, dtype=object)
    snrs = rng.uniform(snr_lo, snr_hi, N)
    for i in range(N):
        if rng.random() < p_gain:
            g = np.exp(rng.normal(0, rng.uniform(0.1, 0.6), C))
            m = rng.random(C) < rng.uniform(0.1, 1)
            Xp[i] *= np.where(m, g, 1.0)[:, None]
            kinds[i], snrs[i] = "gain", np.nan
            continue
        for _ in range(rng.integers(1, 4)):
            if rng.random() < 0.6:
                a = rng.uniform(0, 2)
                lo = rng.uniform(0.5, 30)
                src = _colored(rng, T, fs, a, lo, rng.uniform(lo + 2, fs / 2)) * _envelope(rng, T)
                kinds[i] = "noise"
            else:
                src = _transient(rng, T, fs)
                kinds[i] = "transient"
            art[i] += _spatial(rng, C)[:, None] * src[None]
    return _mix(X, Xp, art, band, fs, kinds, snrs)


def _mix(X, Xp, art, band, fs, kinds, snrs):
    add = bandpass(art.astype(np.float32), band=band, fs=fs)
    rms_x = np.sqrt((X ** 2).mean((1, 2)))
    rms_a = np.sqrt((add ** 2).mean((1, 2))) + 1e-12
    lam = np.where(np.isnan(snrs), 0.0, rms_x / (rms_a * 10 ** (np.nan_to_num(snrs) / 10)))
    return (Xp + lam[:, None, None] * add).astype(np.float32), kinds, snrs


def gaussian(X, rng, band, snr_lo=-12.0, snr_hi=18.0, fs=config.SFREQ, p_gain=0.2):
    """Control generator: white Gaussian noise, i.i.d. over channels and time, at the same SNR range, or a
    global amplitude scaling of all channels (lognormal) with probability p_gain. Same output as procedural()."""
    N, C, T = X.shape
    Xp = X.astype(np.float64).copy()
    kinds = np.full(N, "gauss", dtype=object)
    snrs = rng.uniform(snr_lo, snr_hi, N)
    art = rng.standard_normal((N, C, T))
    for i in range(N):
        if rng.random() < p_gain:
            Xp[i] *= np.exp(rng.normal(0, rng.uniform(0.1, 0.6)))
            kinds[i], snrs[i] = "scale", np.nan
    return _mix(X, Xp, art, band, fs, kinds, snrs)


GENERATORS = {"procedural": procedural, "gauss": gaussian}
