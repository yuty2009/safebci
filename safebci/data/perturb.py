"""Physically meaningful (non-gradient) perturbations, all in microvolts on band-passed EEG of shape (N, C, T).

Every interference that would enter *before* the amplifier's/pipeline's band-pass is passed through the same
band-pass as the data (linear filter: filt(x + p) = filt(x) + filt(p)), so e.g. 50 Hz mains is not over-counted.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from safebci import config


BAND = (4, 40)  # set by the experiment runner to the dataset's pre-processing band


def bandpass(p, band=None, fs=config.SFREQ):
    band = band or BAND
    sos = butter(3, band, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, p, axis=-1).astype(np.float32)


def _rms(a, axis=None):
    return np.sqrt(np.mean(a ** 2, axis=axis))


def _scale_to_snr(x, art, snr_db):
    """EEGdenoiseNet convention: SNR = 10*log10(RMS(x) / RMS(lambda * art)), per trial."""
    lam = _rms(x, axis=(1, 2)) / (_rms(art, axis=(1, 2)) * 10 ** (snr_db / 10) + 1e-12)
    return art * lam[:, None, None]


def eog_propagation(X_eeg, X_eog):
    """Least-squares EOG->EEG propagation (Schloegl et al. 2007), returns (C_eeg, C_eog)."""
    E = X_eog.transpose(1, 0, 2).reshape(X_eog.shape[1], -1)
    Y = X_eeg.transpose(1, 0, 2).reshape(X_eeg.shape[1], -1)
    B, *_ = np.linalg.lstsq(E.T, Y.T, rcond=None)
    return B.T.astype(np.float32)


def _draw(bank, n, T, rng):
    """n artifact segments of length T (concatenating random 2-s epochs when T is longer)."""
    reps = -(-T // bank.shape[1])
    return np.concatenate([bank[rng.integers(0, len(bank), n)] for _ in range(reps)], axis=-1)[..., :T]


def add_eog(X, eog_bank, B, snr_db, rng):
    """Inject EEGdenoiseNet ocular waveforms through the subject's own EOG propagation matrix.
    A single waveform is shared across the 3 EOG derivations (dominant blink/vertical component)."""
    w = _draw(eog_bank, len(X), X.shape[2], rng)                   # (N, T)
    gain = B.sum(1)                                                  # (C,)
    art = bandpass(gain[None, :, None] * w[:, None, :])
    return X + _scale_to_snr(X, art, snr_db)


def add_emg(X, emg_bank, snr_db, rng, n_ch=4):
    """Inject independent EMG segments on n_ch randomly chosen channels (muscle artifacts are local)."""
    N, C, T = X.shape
    art = np.zeros_like(X)
    for i in range(N):
        chs = rng.choice(C, n_ch, replace=False)
        art[i, chs] = _draw(emg_bank, n_ch, T, rng)
    art = bandpass(art)
    return X + _scale_to_snr(X, art, snr_db)


def _common_mode(X, wave):
    return X + bandpass(np.broadcast_to(wave[:, None, :], X.shape).copy())


def add_square(X, amp_uv, freq, rng, fs=config.SFREQ):
    """Common-mode square wave, random phase (not synchronised with trials), cf. Meng et al."""
    N, C, T = X.shape
    t = np.arange(T) / fs
    ph = rng.uniform(0, 1 / freq, N)
    wave = amp_uv * np.sign(np.sin(2 * np.pi * freq * (t[None] + ph[:, None])))
    return _common_mode(X, wave.astype(np.float32))


def add_npp(X, amp_uv, period_s, rng, width_s=0.01, fs=config.SFREQ):
    """Narrow-period pulses (NPP), common-mode, random phase."""
    N, C, T = X.shape
    P, W = int(round(period_s * fs)), max(1, int(round(width_s * fs)))
    wave = np.zeros((N, T), np.float32)
    for i, off in enumerate(rng.integers(0, P, N)):
        for s in range(off, T, P):
            wave[i, s: s + W] = amp_uv
    return _common_mode(X, wave)


def add_mains(X, amp_uv, rng, f=50.0, fs=config.SFREQ):
    """Mains interference (removed by the 4-40 Hz band-pass; kept as a sanity check)."""
    N, C, T = X.shape
    t = np.arange(T) / fs
    wave = amp_uv * np.sin(2 * np.pi * f * t[None] + rng.uniform(0, 2 * np.pi, (N, 1)))
    return _common_mode(X, wave.astype(np.float32))


def add_pop(X, amp_uv, rng, fs=config.SFREQ):
    """Electrode pop: step of amp_uv on one random channel at a random time, then band-passed."""
    N, C, T = X.shape
    art = np.zeros_like(X)
    for i in range(N):
        c, s = rng.integers(0, C), rng.integers(T // 8, 7 * T // 8)
        art[i, c, s:] = amp_uv * rng.choice([-1, 1])
    return X + bandpass(art)


def drop_channels(X, k, rng, mean=None):
    """Lose k random channels (flat line at the training mean, i.e. 0 after band-pass)."""
    Xp = X.copy()
    for i in range(len(X)):
        Xp[i, rng.choice(X.shape[1], k, replace=False)] = 0.0 if mean is None else mean
    return Xp


def condition_suite():
    """(name, family, level) list used by the MVP; levels chosen around the ~5-10 uV RMS of 4-40 Hz MI EEG."""
    s = [("clean", None, None)]
    s += [(f"eog_{d}dB", "eog", d) for d in (6, 0, -6)]
    s += [(f"emg_{d}dB", "emg", d) for d in (6, 0, -6)]
    s += [(f"square_{a}uV", "square", a) for a in (2, 5, 10)]
    s += [(f"npp_{a}uV", "npp", a) for a in (20, 50, 100)]
    s += [("mains_50uV", "mains", 50)]
    s += [(f"pop_{a}uV", "pop", a) for a in (50, 200)]
    s += [(f"drop_{k}ch", "drop", k) for k in (2, 5)]
    return s


def apply(X, family, level, rng, ctx):
    if family is None:
        return X
    if family == "eog":
        return add_eog(X, ctx["eog_bank"], ctx["B_eog"], level, rng)
    if family == "emg":
        return add_emg(X, ctx["emg_bank"], level, rng, n_ch=min(4, X.shape[1] - 1))
    if family == "square":
        return add_square(X, level, freq=5.0, rng=rng)
    if family == "npp":
        return add_npp(X, level, period_s=0.2, rng=rng)
    if family == "mains":
        return add_mains(X, level, rng)
    if family == "pop":
        return add_pop(X, level, rng)
    if family == "drop":
        return drop_channels(X, min(level, X.shape[1] - 1), rng)  # 3-channel montages: 2 -> 2, 5 -> 2
    raise ValueError(family)
