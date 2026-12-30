"""Dataset loaders. Every loader returns signals in microvolts, resampled to config.SFREQ, and caches to npz."""
import numpy as np
import scipy.io as sio

from safebci import config


def _cached(name, builder):
    path = config.CACHE / f"{name}.npz"
    if path.exists():
        with np.load(path, allow_pickle=True) as z:
            return {k: z[k] for k in z.files}
    out = builder()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


# ----------------------------------------------------------------------------- BCI Competition IV-2a
# 22 EEG + 3 EOG, 250 Hz, 4 classes, session T (train) and E (eval) recorded on different days.
# Event 1023 marks trials rejected by experts because of artifacts.
_2A_CH = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
          "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]


def _load_2a_session(subject, session, band, tmin, tmax):
    # NB: mne.events_from_annotations hangs on these files with mne 1.13, so annotations are read directly.
    import mne
    from scipy.signal import butter, resample_poly, sosfiltfilt

    root = config.DATA["bciiv2a"]
    raw = mne.io.read_raw_gdf(root / f"A{subject:02d}{session}.gdf", preload=True, verbose="error")
    fs0 = raw.info["sfreq"]
    sig = np.nan_to_num(raw.get_data() * 1e6)  # V -> uV, 22 EEG + 3 EOG
    sos = butter(3, band, btype="bandpass", fs=fs0, output="sos")
    sig = sosfiltfilt(sos, sig, axis=1)
    sig = resample_poly(sig, config.SFREQ, int(fs0), axis=1)
    fs = config.SFREQ

    ann = raw.annotations
    desc = np.array(ann.description)
    onset = np.round(ann.onset * fs).astype(int)
    cue_key = ["769", "770", "771", "772"] if session == "T" else ["783"]
    cues = onset[np.isin(desc, cue_key)]
    rej = onset[desc == "1023"]  # marked at trial start (2 s before cue)

    labels = sio.loadmat(root / f"A{subject:02d}{session}.mat")["classlabel"].ravel().astype(int) - 1
    assert len(labels) == len(cues), (subject, session, len(labels), len(cues))

    n0, n1 = int(round(tmin * fs)), int(round(tmax * fs))
    X = np.stack([sig[:, s + n0: s + n1] for s in cues]).astype(np.float32)
    art = np.array([np.any((rej >= s - int(2.1 * fs)) & (rej <= s)) for s in cues])
    return X[:, :22], X[:, 22:], labels, art, _2A_CH


def load_bciiv2a(subject, band=(4, 40), tmin=0.5, tmax=2.5):
    def build():
        out = {}
        for ses in ("T", "E"):
            X, eog, y, art, ch = _load_2a_session(subject, ses, band, tmin, tmax)
            out.update({f"X_{ses}": X, f"EOG_{ses}": eog, f"y_{ses}": y, f"art_{ses}": art})
        out["ch_names"] = np.array(ch)
        return out

    return _cached(f"bciiv2a_s{subject}_{band[0]}-{band[1]}_{tmin}-{tmax}", build)


# ----------------------------------------------------------------------------- EEGdenoiseNet artifacts
def load_artifacts():
    """EOG / EMG artifact epochs (2 s @ 256 Hz) resampled to config.SFREQ. Units are arbitrary:
    they are only used after rescaling to a target SNR, so absolute scale does not matter."""
    from scipy.signal import resample_poly

    def build():
        root = config.DATA["eegdenoisenet"]
        out = {}
        for k in ("EOG", "EMG"):
            a = np.load(root / f"{k}_all_epochs.npy")
            a = resample_poly(a, config.SFREQ, 256, axis=1)
            a = a - a.mean(1, keepdims=True)
            out[k] = a.astype(np.float32)
        return out

    return _cached("eegdenoisenet_artifacts", build)


# ----------------------------------------------------------------------------- generic helpers
def _filt_resample(sig, fs0, band):
    from scipy.signal import butter, resample_poly, sosfiltfilt
    from fractions import Fraction
    sos = butter(3, band, btype="bandpass", fs=fs0, output="sos")
    sig = sosfiltfilt(sos, sig, axis=1)
    fr = Fraction(config.SFREQ, int(round(fs0)))
    return resample_poly(sig, fr.numerator, fr.denominator, axis=1)


def _epochs(sig, starts, n0, n1):
    return np.stack([sig[:, s + n0: s + n1] for s in starts]).astype(np.float32)


# ----------------------------------------------------------------------------- BCI Competition IV-2b
# 3 bipolar channels (C3, Cz, C4) + 3 EOG, 250 Hz, left/right hand MI. Sessions 01T-03T for training,
# 04E-05E for evaluation (recorded on later days). Event 1023 = expert-rejected trial.
def _load_2b_session(subject, ses, band, tmin, tmax):
    import mne
    tag = f"B{subject:02d}{ses:02d}{'T' if ses <= 3 else 'E'}"
    raw = mne.io.read_raw_gdf(config.DATA["bciiv2b"] / f"{tag}.gdf", preload=True, verbose="error")
    sig = _filt_resample(np.nan_to_num(raw.get_data() * 1e6), raw.info["sfreq"], band)
    fs = config.SFREQ
    desc = np.array(raw.annotations.description)
    onset = np.round(raw.annotations.onset * fs).astype(int)
    cues = onset[np.isin(desc, ["769", "770", "783"])]
    rej = onset[desc == "1023"]
    labels = sio.loadmat(config.LABELS_2B / f"{tag}.mat")["classlabel"].ravel().astype(int) - 1
    assert len(labels) == len(cues), (tag, len(labels), len(cues))
    X = _epochs(sig, cues, int(round(tmin * fs)), int(round(tmax * fs)))
    art = np.array([np.any((rej >= s - int(3.6 * fs)) & (rej <= s)) for s in cues])  # 1023 marked at trial start
    return X[:, :3], X[:, 3:6], labels, art


def load_bciiv2b(subject, band=(4, 40), tmin=0.5, tmax=4.0):
    def build():
        out = {}
        for part, sessions in (("T", (1, 2, 3)), ("E", (4, 5))):
            parts = [_load_2b_session(subject, s, band, tmin, tmax) for s in sessions]
            out[f"X_{part}"] = np.concatenate([p[0] for p in parts])
            out[f"EOG_{part}"] = np.concatenate([p[1] for p in parts])
            out[f"y_{part}"] = np.concatenate([p[2] for p in parts])
            out[f"art_{part}"] = np.concatenate([p[3] for p in parts])
        out["ch_names"] = np.array(["C3", "Cz", "C4"])
        return out

    return _cached(f"bciiv2b_s{subject}_{band[0]}-{band[1]}_{tmin}-{tmax}", build)


# ----------------------------------------------------------------------------- Mobile BCI (Lee et al. 2021)
# SSVEP, 3 classes (5.45 / 8.57 / 12 Hz), 32 scalp channels, 100 Hz, 60 trials (5 s) per speed.
# ses-02..05 = standing, 0.8, 1.6, 2.0 m/s. Real motion artifacts, no simulation involved.
MOBILE_SPEEDS = {2: "stand", 3: "walk0.8", 4: "walk1.6", 5: "run2.0"}


def load_mobile_ssvep(subject, band=(3, 40), win=2.0, step=1.0, n_scalp=32):
    import mne
    import pandas as pd

    def build():
        out = {}
        root = config.DATA["mobilebci"] / f"sub-{subject:02d}"
        for ses, name in MOBILE_SPEEDS.items():
            stem = root / f"ses-{ses:02d}" / "eeg" / f"sub-{subject:02d}_ses-{ses:02d}_task-SSVEP"
            if not (stem.parent / f"{stem.name}_eeg.vhdr").exists():
                continue
            raw = mne.io.read_raw_brainvision(f"{stem}_eeg.vhdr", preload=True, verbose="error")
            fs0 = raw.info["sfreq"]
            sig = _filt_resample(raw.get_data()[:n_scalp] * 1e6, fs0, band)
            ev = pd.read_csv(f"{stem}_events.tsv", sep="\t")
            ev = ev[ev["value"].isin([11, 12, 13])]
            starts = np.round(ev["onset"].to_numpy() / fs0 * config.SFREQ).astype(int)
            y = ev["value"].to_numpy().astype(int) - 11
            n_w = int(round(win * config.SFREQ))
            offs = [int(round(o * config.SFREQ)) for o in np.arange(0, 5.0 - win + 1e-9, step)]
            Xs, ys, gs = [], [], []
            for k, o in enumerate(offs):
                Xs.append(_epochs(sig, starts, o, o + n_w))
                ys.append(y)
                gs.append(np.arange(len(y)))
            out[f"X_{name}"] = np.concatenate(Xs)
            out[f"y_{name}"] = np.concatenate(ys)
            out[f"g_{name}"] = np.concatenate(gs)  # trial id (crops of one trial share it)
        out["ch_names"] = np.array(raw.ch_names[:n_scalp])
        return out

    return _cached(f"mobile_ssvep_s{subject}_{band[0]}-{band[1]}_w{win}", build)


# ----------------------------------------------------------------------------- OpenBMI (Lee et al. 2019), MI
# 54 subjects, 2 sessions on different days, left/right hand MI, 200 trials per session (4 s epochs, 250 Hz,
# 20 motor-area channels FC/C/CP, unfiltered). Train on session 1, test on session 2.
OPENBMI_CH = ["FC5", "FC3", "FC1", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
              "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]


def load_openbmi(subject, band=(4, 40), tmin=0.5, tmax=4.0):
    from scipy.signal import butter, resample_poly, sosfiltfilt

    def build():
        out = {}
        for part, pre in (("T", "s"), ("E", "se")):
            m = sio.loadmat(config.DATA["openbmi"] / "rawMat" / f"{pre}{subject:03d}.mat")
            x = m["x"].transpose(2, 0, 1).astype(np.float64)       # (N, C, T) @ 250 Hz, 0-4 s after cue
            x = x - x.mean(2, keepdims=True)
            sos = butter(3, band, btype="bandpass", fs=250, output="sos")
            x = sosfiltfilt(sos, np.pad(x, ((0, 0), (0, 0), (250, 250)), mode="reflect"), axis=2)[:, :, 250:-250]
            x = resample_poly(x, config.SFREQ, 250, axis=2)
            out[f"X_{part}"] = x[:, :, int(round(tmin * config.SFREQ)): int(round(tmax * config.SFREQ))].astype(np.float32)
            out[f"y_{part}"] = m["y"].ravel().astype(int)
        out["ch_names"] = np.array(OPENBMI_CH)
        return out

    return _cached(f"openbmi_s{subject}_{band[0]}-{band[1]}_{tmin}-{tmax}", build)


# ----------------------------------------------------------------------------- shared loader helpers
def eog_gain_from_names(names):
    """Generic ocular propagation profile (frontal >> occipital) when no EOG channels are available."""
    prof = [("FP", 1.0), ("AF", 0.7), ("FC", 0.3), ("F", 0.5), ("CP", 0.12), ("C", 0.2), ("T", 0.25),
            ("PO", 0.06), ("P", 0.1), ("O", 0.05)]
    out = []
    for n in names:
        u = str(n).upper()
        g = 0.1
        for pre, w in sorted(prof, key=lambda x: -len(x[0])):
            if u.startswith(pre):
                g = w
                break
        out.append(0.3 * g)
    return np.array(out, np.float32)[:, None]


def _filt_epochs(x, fs0, band, pad_s=1.0):
    """Band-pass per epoch with reflection padding, then resample to config.SFREQ. x: (N, C, T)."""
    from fractions import Fraction
    from scipy.signal import butter, resample_poly, sosfiltfilt
    p = int(pad_s * fs0)
    sos = butter(3, band, btype="bandpass", fs=fs0, output="sos")
    x = sosfiltfilt(sos, np.pad(x - x.mean(2, keepdims=True), ((0, 0), (0, 0), (p, p)), mode="reflect"), axis=2)
    x = x[:, :, p:-p]
    fr = Fraction(config.SFREQ, int(round(fs0)))
    return resample_poly(x, fr.numerator, fr.denominator, axis=2)


# ----------------------------------------------------------------------------- Tsinghua SSVEP Benchmark (Wang 2017)
# 35 subjects, 40 targets (8-15.8 Hz), 6 blocks, 64 ch @ 250 Hz, epochs [-0.5, 5.5] s. 9 occipital channels.
BENCH_CH_IDX = [47, 53, 54, 55, 56, 57, 60, 61, 62]
BENCH_CH = ["Pz", "PO5", "PO3", "POz", "PO4", "PO6", "O1", "Oz", "O2"]


def load_benchmark(subject, band=(6, 40), win=1.0, step=0.5, latency=0.14):
    def build():
        m = sio.loadmat(config.DATA["benchmark"] / f"S{subject}.mat")["data"][BENCH_CH_IDX]  # (9, 1500, 40, 6)
        x = m.transpose(3, 2, 0, 1).reshape(-1, 9, 1500).astype(np.float64)              # (6*40, 9, 1500)
        blk = np.repeat(np.arange(6), 40)
        y = np.tile(np.arange(40), 6)
        x = _filt_epochs(x, 250, band)
        fs = config.SFREQ
        s0 = int(round((0.5 + latency) * fs))
        n_w = int(round(win * fs))
        offs = [s0 + int(round(o * fs)) for o in np.arange(0, 5.0 - win + 1e-9, step)]
        X = np.concatenate([x[:, :, o:o + n_w] for o in offs]).astype(np.float32)
        return {"X": X, "y": np.tile(y, len(offs)), "block": np.tile(blk, len(offs)),
                "g": np.tile(np.arange(len(y)), len(offs)), "ch_names": np.array(BENCH_CH)}

    return _cached(f"benchmark_s{subject}_{band[0]}-{band[1]}_w{win}", build)


# ----------------------------------------------------------------------------- MAMEM SSVEP database, dataset 3
# Emotiv EPOC, 14 channels @ 128 Hz, 11 subjects, 5 targets (6.66 / 7.5 / 8.57 / 10 / 12 Hz) shown one at a time.
# Records U<subj><session a-e><part i|ii>: 12 (i) or 13 (ii) flickering windows of 5 s each, labelled in the 'win'
# annotations ('(' = start, aux note = frequency). Record U<subj>x (adaptation, 10 windows) is not used.
# Dataset 1: EGI 256 channels @ 250 Hz, records S<subj><session> (3-5 sessions per subject), 23 windows each
# (8 adaptation + 15 main, all labelled; aux note = measured frequency, ~2-4% below nominal). Same 9 occipital sites
# as Benchmark, taken as the HydroCel-256 electrodes nearest to the 10-05 positions (header channel i = E(i+1)).
MAMEM_FREQS = np.array([6.66, 7.5, 8.57, 10.0, 12.0])
MAMEM1_CH = {"Pz": 100, "PO5": 107, "PO3": 108, "POz": 126, "PO4": 139, "PO6": 150, "O1": 115, "Oz": 137, "O2": 149}


def load_mamem_ssvep(subject, band=(5, 40), win=2.0, step=1.0, subset=3):
    def records():
        root = config.DATA["mamem"] / f"dataset{subset}"
        if subset == 3:
            return [(si, str(root / f"U{subject:03d}{s}{part}")) for si, s in enumerate("abcde") for part in ("i", "ii")]
        return [(si, str(root / f"S{subject:03d}{s}")) for si, s in enumerate("abcde")
                if (root / f"S{subject:03d}{s}.hea").exists()]

    def build():
        import wfdb  # only needed to build the cache from the raw records

        Xs, ys, gs, ses = [], [], [], []
        n_w = int(round(win * config.SFREQ))
        offs = [int(round(o * config.SFREQ)) for o in np.arange(0, 5.0 - win + 1e-9, step)]
        trial = 0
        for si, name in records():
            rec = wfdb.rdrecord(name) if subset == 3 else wfdb.rdrecord(name, channels=list(MAMEM1_CH.values()))
            ann = wfdb.rdann(name, "win")
            sig = _filt_resample(rec.p_signal.T.astype(np.float64), rec.fs, band)   # uV (header units)
            starts = [int(round(s / rec.fs * config.SFREQ)) for s, sym in zip(ann.sample, ann.symbol) if sym == "("]
            freqs = [float(n) for n, sym in zip(ann.aux_note, ann.symbol) if sym == "("]
            y = np.array([int(np.argmin(np.abs(MAMEM_FREQS - f))) for f in freqs])
            g = trial + np.arange(len(y))
            trial += len(y)
            for o in offs:
                Xs.append(_epochs(sig, starts, o, o + n_w))
                ys.append(y)
                gs.append(g)
                ses.append(np.full(len(y), si))
        return {"X": np.concatenate(Xs), "y": np.concatenate(ys), "g": np.concatenate(gs),
                "session": np.concatenate(ses),
                "ch_names": np.array(rec.sig_name if subset == 3 else list(MAMEM1_CH))}

    prefix = "mamem_ssvep" if subset == 3 else f"mamem{subset}_ssvep"
    return _cached(f"{prefix}_s{subject}_{band[0]}-{band[1]}_w{win}", build)


# ----------------------------------------------------------------------------- Mobile BCI, ERP paradigm
# ses-01 = training session (standing); ses-02..05 = 0, 0.8, 1.6, 2.0 m/s. Target (2) vs non-target (1), 1:4.
MOBILE_ERP_SES = {1: "train", 2: "stand", 3: "walk0.8", 4: "walk1.6", 5: "run2.0"}


def load_mobile_erp(subject, band=(1, 20), tmin=0.0, tmax=0.8, n_scalp=32):
    import mne
    import pandas as pd

    def build():
        out = {}
        root = config.DATA["mobilebci"] / f"sub-{subject:02d}"
        for ses, name in MOBILE_ERP_SES.items():
            stem = root / f"ses-{ses:02d}" / "eeg" / f"sub-{subject:02d}_ses-{ses:02d}_task-ERP"
            if not (stem.parent / f"{stem.name}_eeg.vhdr").exists():
                continue
            raw = mne.io.read_raw_brainvision(f"{stem}_eeg.vhdr", preload=True, verbose="error")
            fs0 = raw.info["sfreq"]
            sig = _filt_resample(raw.get_data()[:n_scalp] * 1e6, fs0, band)
            ev = pd.read_csv(f"{stem}_events.tsv", sep="\t")
            ev = ev[ev["value"].isin([1, 2])]
            starts = np.round(ev["onset"].to_numpy() / fs0 * config.SFREQ).astype(int)
            n0, n1 = int(round(tmin * config.SFREQ)), int(round(tmax * config.SFREQ))
            ok = starts + n1 <= sig.shape[1]
            out[f"X_{name}"] = _epochs(sig, starts[ok], n0, n1)
            out[f"y_{name}"] = (ev["value"].to_numpy()[ok] == 2).astype(int)
            ch = raw.ch_names[:n_scalp]
        out["ch_names"] = np.array(ch)
        return out

    return _cached(f"mobile_erp_s{subject}_{band[0]}-{band[1]}", build)


# ----------------------------------------------------------------------------- EPFL P300 (Hoffmann et al. 2008)
# 8 subjects, 4 sessions (1-2 on day 1, 3-4 on day 2), 6 runs each, 32 EEG + 2 mastoids @ 2048 Hz.
# events = datevec of every flash; the first flash occurs 400 ms after the start of the recording (as in MOABB).
EPFL_CH = ["Fp1", "AF3", "F7", "F3", "FC1", "FC5", "T7", "C3", "CP1", "CP5", "P7", "P3", "Pz", "PO3", "O1", "Oz",
           "O2", "PO4", "P4", "P8", "CP6", "CP2", "C4", "T8", "FC6", "FC2", "F4", "F8", "AF4", "Fp2", "Fz", "Cz"]


def load_epfl(subject, band=(1, 20), tmin=0.0, tmax=0.8):
    import glob
    from datetime import datetime

    def build():
        out = {}
        n0, n1 = int(round(tmin * config.SFREQ)), int(round(tmax * config.SFREQ))
        for ses in (1, 2, 3, 4):
            Xs, ys = [], []
            for f in sorted(glob.glob(str(config.DATA["epfl_p300"] / f"subject{subject}" / f"session{ses}" / "*.mat"))):
                m = sio.loadmat(f)
                d = m["data"]
                d = d[:32] - d[32:34].mean(0, keepdims=True)                     # mastoid reference
                sig = _filt_resample(d, 2048, band)
                t = np.array([datetime(int(a), int(b), int(c), int(h), int(mi)).timestamp() + s
                              for a, b, c, h, mi, s in m["events"]])
                starts = np.round((t - t[0] + 0.4) * config.SFREQ).astype(int)
                ok = starts + n1 <= sig.shape[1]
                Xs.append(_epochs(sig, starts[ok], n0, n1))
                ys.append((m["stimuli"].ravel()[ok] == int(m["target"].ravel()[0])).astype(int))
            out[f"X_s{ses}"], out[f"y_s{ses}"] = np.concatenate(Xs), np.concatenate(ys)
        out["ch_names"] = np.array(EPFL_CH)
        return out

    return _cached(f"epfl_s{subject}_{band[0]}-{band[1]}", build)


# ----------------------------------------------------------------------------- Won et al. 2022, P300 speller
# 55 subjects, 32 ch @ 512 Hz (preprocessed release), 2 calibration runs (train) + 4 online runs (test).
# markers_target: 1 = target flash, 2 = non-target flash.
def load_won2022(subject, band=(1, 20), tmin=0.0, tmax=0.8):
    import h5py

    def build():
        out = {}
        n0, n1 = int(round(tmin * config.SFREQ)), int(round(tmax * config.SFREQ))
        with h5py.File(config.DATA["won2022"] / "preprocesed" / f"s{subject:02d}.mat", "r") as h:
            for part, key in (("T", "train"), ("E", "test")):
                Xs, ys = [], []
                for r in h[key][:, 0]:
                    g = h[r]
                    fs0 = float(g["srate"][()].ravel()[0])
                    sig = _filt_resample(g["data"][()].T, fs0, band)
                    mk = g["markers_target"][()].ravel()
                    idx = np.where(mk > 0)[0]
                    st = np.round(idx / fs0 * config.SFREQ).astype(int)
                    ok = st + n1 <= sig.shape[1]
                    Xs.append(_epochs(sig, st[ok], n0, n1))
                    ys.append((mk[idx][ok] == 1).astype(int))
                out[f"X_{part}"], out[f"y_{part}"] = np.concatenate(Xs), np.concatenate(ys)
            labels = h["senloc"]["labels"]
            out["ch_names"] = np.array(["".join(chr(c) for c in h[labels[i, 0]][()].ravel()) for i in range(32)])
        return out

    return _cached(f"won2022_s{subject}_{band[0]}-{band[1]}", build)


def load_won2022_codes(subject, tmin=0.0, tmax=0.8):
    """Speller structure of the online (test) runs, aligned with load_won2022's X_E epochs (same order and filter):
    code (1-12: flashed row/column), run, char (character index within the run), target (1 = target flash)."""
    import h5py
    from fractions import Fraction

    def build():
        n1 = int(round(tmax * config.SFREQ))
        code, run, char, tgt = [], [], [], []
        with h5py.File(config.DATA["won2022"] / "preprocesed" / f"s{subject:02d}.mat", "r") as h:
            for j, r in enumerate(h["test"][:, 0]):
                g = h[r]
                fs0 = float(g["srate"][()].ravel()[0])
                fr = Fraction(config.SFREQ, int(round(fs0)))
                n_rs = -(-g["data"].shape[0] * fr.numerator // fr.denominator)     # resample_poly output length
                mk, sq = g["markers_target"][()].ravel(), g["markers_seq"][()].ravel()
                idx = np.where(mk > 0)[0]
                ok = np.round(idx / fs0 * config.SFREQ).astype(int) + n1 <= n_rs
                n_chr = len(g["text_to_spell"][()].ravel())
                per = len(idx) // n_chr                                            # flashes per character
                code.append(sq[idx][ok]), tgt.append((mk[idx][ok] == 1).astype(int))
                run.append(np.full(ok.sum(), j)), char.append((np.arange(len(idx)) // per)[ok])
        return {"code": np.concatenate(code).astype(int), "run": np.concatenate(run), "char": np.concatenate(char),
                "target": np.concatenate(tgt)}

    return _cached(f"won2022_codes_s{subject}", build)


def _balance(y, rng):
    """Indices of a class-balanced subset (minority class kept, the others subsampled)."""
    n = np.bincount(y).min()
    return np.sort(np.concatenate([rng.permutation(np.where(y == c)[0])[:n] for c in np.unique(y)]))
