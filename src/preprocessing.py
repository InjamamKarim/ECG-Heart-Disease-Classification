"""Signal processing utilities for 12-lead ECG recordings."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


def bandpass_filter(
    signal: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    fs: float = 100.0,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter along the time axis.

    Args:
        signal: ECG array of shape (num_samples, num_leads).
        lowcut: Low cutoff frequency in Hz (removes baseline wander).
        highcut: High cutoff frequency in Hz (removes high-frequency noise).
        fs: Sampling rate in Hz.
        order: Butterworth filter order.

    Returns:
        Filtered ECG array of the same shape as input.
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = min(highcut / nyquist, 0.99)
    sos = butter(order, [low, high], btype="band", output="sos")
    return sosfiltfilt(sos, signal, axis=0).astype(np.float32)


def zscore_normalize(signal: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Apply per-channel (per-lead) Z-score normalization.

    Args:
        signal: ECG array of shape (num_samples, num_leads).
        eps: Small constant to prevent division by zero on flat leads.

    Returns:
        Normalized ECG array of shape (num_samples, num_leads).
    """
    mean = np.mean(signal, axis=0, keepdims=True)
    std = np.std(signal, axis=0, keepdims=True)
    return ((signal - mean) / (std + eps)).astype(np.float32)


def downsample_signal(
    signal: np.ndarray,
    orig_fs: int,
    target_fs: int = 100,
) -> np.ndarray:
    """Resample ECG signal from orig_fs to target_fs using polyphase filtering."""
    if orig_fs == target_fs:
        return signal.astype(np.float32)
    from math import gcd

    divisor = gcd(int(orig_fs), int(target_fs))
    up = int(target_fs) // divisor
    down = int(orig_fs) // divisor
    return resample_poly(signal, up, down, axis=0).astype(np.float32)


def preprocess_ecg(
    signal: np.ndarray,
    orig_fs: int = 100,
    target_fs: int = 100,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
    normalize: bool = True,
) -> np.ndarray:
    """Full preprocessing pipeline: optional resampling -> bandpass filter -> Z-score.

    Args:
        signal: Raw ECG waveform of shape (num_samples, num_leads).
        orig_fs: Original sampling rate in Hz.
        target_fs: Target sampling rate in Hz.
        lowcut: Bandpass low cutoff in Hz.
        highcut: Bandpass high cutoff in Hz.
        order: Butterworth filter order.
        normalize: Whether to apply per-lead Z-score normalization.

    Returns:
        Preprocessed ECG of shape (target_samples, num_leads).
    """
    sig = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if orig_fs != target_fs:
        sig = downsample_signal(sig, orig_fs=orig_fs, target_fs=target_fs)
    sig = bandpass_filter(sig, lowcut=lowcut, highcut=highcut, fs=float(target_fs), order=order)
    if normalize:
        sig = zscore_normalize(sig)
    return sig
