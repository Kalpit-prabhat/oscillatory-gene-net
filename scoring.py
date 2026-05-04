import numpy as np
from scipy.signal import find_peaks, welch

def trajectory_oscillation_score(result, target="A", omega=1.0, drop_fraction=0.1):
    """
    Three-way scorer: cycle regularity × PSD sharpness × ACF consistency.
    The scorer is tuned for quasi-periodic pulse trains rather than perfectly
    stationary sinusoids.
    """
    time   = np.asarray(result["time"],  dtype=float)
    signal = np.asarray(result[target],  dtype=float) / omega

    start  = int(len(time) * drop_fraction)
    time   = time[start:]
    signal = signal[start:]

    if len(time) < 50:
        return False, np.nan, 0.0

    dt = float(np.mean(np.diff(time)))
    if dt <= 0:
        return False, np.nan, 0.0

    # ── 1. PSD SHARPNESS ─────────────────────────────────────────
    # Random walk: broad, red-shifted PSD (power concentrated at low f)
    # Real oscillation: sharp peak well above noise floor
    psd_score, dominant_freq = _psd_sharpness_score(signal, dt)

    # ── 2. CYCLE COUNT ────────────────────────────────────────────
    # Random walk: irregular peaks, inconsistent intervals
    # Real oscillation: regular peaks with consistent spacing
    cyc_score, cyc_freq = _cycle_count_score(time, signal)

    # ── 3. SPLIT-ACF CONSISTENCY ──────────────────────────────────
    # Transient: first half scores high, second half scores low
    # Real oscillation: both halves score similarly
    acf_score, acf_freq = _split_acf_score(time, signal, dt)

    # ── COMBINATION ───────────────────────────────────────────────
    # Linear blend is more stable for HAL-like pulse trains than a geometric mean.
    combined = float(
        0.4 * psd_score +
        0.4 * cyc_score +
        0.2 * acf_score
    )

    # Frequency: prefer cycle count (most direct), fall back to PSD
    if cyc_freq and np.isfinite(cyc_freq) and cyc_freq > 0:
        freq = cyc_freq
    elif dominant_freq and np.isfinite(dominant_freq):
        freq = dominant_freq
    else:
        freq = acf_freq if np.isfinite(acf_freq) else 0.0

    is_osc = (
        combined   > 0.15
        and psd_score  > 0.2   # must still have a visible spectral peak
        and acf_score  > 0.02  # allow mild drift / quasi-periodicity
    )

    return is_osc, float(freq) if freq else 0.0, combined


# ── COMPONENT 1: PSD Sharpness ────────────────────────────────────────────────

def _psd_sharpness_score(signal, dt):
    """
    Ratio of peak PSD power to background, excluding harmonics.
    Random walk: score ~ 1-3 (broad spectrum)
    Real oscillation: score >> 10 (sharp peak)
    Returns score normalised to [0, 1] via tanh.
    """
    fs = 1.0 / dt
    nperseg = min(len(signal) // 4, 1024)
    if nperseg < 8:
        return 0.0, np.nan

    freqs, psd = welch(signal - signal.mean(), fs=fs, nperseg=nperseg)

    # Skip DC
    freqs, psd = freqs[1:], psd[1:]
    if len(psd) == 0:
        return 0.0, np.nan

    peak_idx   = np.argmax(psd)
    peak_freq  = freqs[peak_idx]
    peak_power = psd[peak_idx]

    # Exclude peak and harmonics from noise estimate
    excl = np.zeros(len(freqs), dtype=bool)
    for h in [1, 2, 3]:
        excl |= np.abs(freqs - h * peak_freq) < 0.4 * peak_freq

    noise = psd[~excl]
    if len(noise) == 0:
        return 0.0, peak_freq

    noise_floor = np.median(noise)
    raw_score   = peak_power / (noise_floor + 1e-12)

    # tanh normalisation: score of 10 → ~0.76, score of 50 → ~1.0
    # random walk typically gives raw_score of 2-5 → tanh → 0.1-0.3
    normalised  = float(np.tanh((raw_score - 3) / 15))
    normalised  = max(normalised, 0.0)

    return normalised, float(peak_freq)


# ── COMPONENT 2: Cycle Count ──────────────────────────────────────────────────

def _cycle_count_score(time, signal, min_cycles=4):
    """
    Detects peaks, checks regularity of intervals and amplitudes.
    Returns (score ∈ [0,1], frequency).
    """
    sig_range = signal.max() - signal.min()
    if sig_range < 1e-12:
        return 0.0, np.nan

    sig_norm = (signal - signal.min()) / sig_range
    peaks, _ = find_peaks(sig_norm, prominence=0.1, distance=5)
    n_cycles  = len(peaks)

    if n_cycles < min_cycles:
        return float(n_cycles / min_cycles * 0.3), np.nan

    intervals    = np.diff(time[peaks])
    period       = float(np.median(intervals))
    freq         = 1.0 / period if period > 0 else np.nan

    interval_cv  = intervals.std() / (period + 1e-12)

    regularity = float(np.exp(-3 * interval_cv))
    score = float(regularity * min(1.0, n_cycles / 5.0))

    return score, freq


# ── COMPONENT 3: Split-ACF Consistency ───────────────────────────────────────

def _split_acf_score(time, signal, dt):
    """
    Scores each half of trajectory independently via ACF.
    Geometric mean: both halves must show oscillation.
    """
    mid    = len(signal) // 2
    _, p1, s1 = _acf_score_full(signal[:mid],  dt)
    _, p2, s2 = _acf_score_full(signal[mid:],  dt)

    combined = float(np.sqrt(max(s1, 0) * max(s2, 0)))
    period   = p2 if np.isfinite(p2) else p1
    freq     = (1.0 / period) if (np.isfinite(period) and period > 0) else np.nan

    return combined, freq


def _acf_score_full(signal, dt):
    x = signal - signal.mean()
    n = len(x)
    if n < 10:
        return False, np.nan, 0.0

    f_fft = np.fft.rfft(x, n=2 * n)
    acf   = np.fft.irfft(f_fft * np.conj(f_fft))[:n]
    acf   = acf / (acf[0] + 1e-12)
    lags  = np.arange(n) * dt

    trough_idx = None
    for i in range(1, n // 2):
        if acf[i] < acf[i-1] and acf[i] < acf[i+1] and acf[i] < 0:
            trough_idx = i
            break

    if trough_idx is None:
        return False, np.nan, 0.0

    peak_idx = None
    for i in range(trough_idx + 1, n // 2):
        if acf[i] > acf[i-1] and acf[i] > acf[i+1] and acf[i] > 0:
            peak_idx = i
            break

    if peak_idx is None:
        return False, np.nan, 0.0

    score  = float(np.sqrt(-acf[trough_idx] * acf[peak_idx]))
    period = float(2 * lags[trough_idx])

    return score > 0.1, period, score
