"""Explainable AI (XAI) utilities: 1D Grad-CAM and SHAP lead/feature importance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis, skew
import shap
from sklearn.ensemble import RandomForestRegressor
import torch
import torch.nn as nn
import torch.nn.functional as F

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


class GradCAM1D:
    """1D Grad-CAM for temporal localization on 1D CNN / ResNet models."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.layer4
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        self.activations = out.detach()

    def _save_gradient(
        self,
        _module: nn.Module,
        _grad_in: tuple[torch.Tensor | None, ...],
        grad_out: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_out[0] is not None:
            self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, x: torch.Tensor, target_class: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute 1D Grad-CAM heatmap over time for a single ECG sample.

        Args:
            x: Input tensor of shape (1, 12, T) or (12, T).
            target_class: Superclass index (0..4).

        Returns:
            heatmap: 1D numpy array of shape (T,) normalized to [0, 1].
            probs: 1D numpy array of class probabilities of shape (num_classes,).
        """
        if x.ndim == 2:
            x = x.unsqueeze(0)

        self.model.eval()
        self.model.zero_grad()

        x = x.clone().detach().requires_grad_(True)
        logits = self.model(x)
        probs = torch.sigmoid(logits).detach().cpu().numpy()[0]

        score = logits[0, target_class]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        # Global average pooling of gradients over temporal dimension -> (C,)
        weights = self.gradients.mean(dim=-1, keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Upsample to original input time length T
        cam_upsampled = F.interpolate(
            cam,
            size=x.shape[-1],
            mode="linear",
            align_corners=False,
        ).squeeze().cpu().numpy()

        cam_min, cam_max = cam_upsampled.min(), cam_upsampled.max()
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam_upsampled - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_upsampled)

        return cam_norm.astype(np.float32), probs.astype(np.float32)


def compute_lead_shap(
    model: nn.Module,
    background: torch.Tensor,
    sample: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """Compute per-lead SHAP importance for a specific sample and target class.

    Uses shap.GradientExplainer over the 12-lead time series and aggregates
    absolute SHAP values across time for each of the 12 leads.
    """
    model.eval()
    if sample.ndim == 2:
        sample = sample.unsqueeze(0)

    class SingleClassWrapper(nn.Module):
        def __init__(self, base: nn.Module, cls_idx: int) -> None:
            super().__init__()
            self.base = base
            self.cls_idx = cls_idx

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.base(inp))[:, self.cls_idx : self.cls_idx + 1]

    wrapped = SingleClassWrapper(model, target_class)
    explainer = shap.GradientExplainer(wrapped, background)
    shap_vals = explainer.shap_values(sample)

    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[0])
    else:
        arr = np.asarray(shap_vals)

    # arr shape may be (1, 12, T) or (1, 12, T, 1)
    arr = np.squeeze(arr)
    if arr.ndim != 2 or arr.shape[0] != 12:
        arr = arr.reshape(12, -1)

    lead_importance = np.mean(np.abs(arr), axis=1)
    total = lead_importance.sum()
    if total > 1e-12:
        lead_importance = lead_importance / total
    return lead_importance.astype(np.float32)


def extract_morphological_features(signals: np.ndarray, fs: float = 100.0) -> pd.DataFrame:
    """Extract interpretable morphological/spectral ECG features for global feature SHAP.

    Args:
        signals: Array of shape (N, 1000, 12).
        fs: Sampling rate in Hz.

    Returns:
        DataFrame of shape (N, num_features).
    """
    sos_qrs = butter(3, [5.0 / (0.5 * fs), 18.0 / (0.5 * fs)], btype="band", output="sos")
    sos_st = butter(3, [0.5 / (0.5 * fs), 5.0 / (0.5 * fs)], btype="band", output="sos")

    rows = []
    for sig in signals:
        qrs_sig = sosfiltfilt(sos_qrs, sig, axis=0)
        st_sig = sosfiltfilt(sos_st, sig, axis=0)

        feat: dict[str, float] = {}
        for idx, lead in enumerate(LEAD_NAMES):
            x = sig[:, idx]
            feat[f"{lead}_ptp_amp"] = float(np.ptp(x))
            feat[f"{lead}_qrs_energy"] = float(np.mean(qrs_sig[:, idx] ** 2))
            feat[f"{lead}_st_energy"] = float(np.mean(st_sig[:, idx] ** 2))
            feat[f"{lead}_skew"] = float(skew(x))
            feat[f"{lead}_kurtosis"] = float(kurtosis(x))
        rows.append(feat)

    return pd.DataFrame(rows)


def compute_feature_shap(
    signals: np.ndarray,
    model_probs: np.ndarray,
    target_class: int,
    fs: float = 100.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, shap.TreeExplainer]:
    """Fit a surrogate RandomForest on morphological ECG features and compute TreeSHAP."""
    features_df = extract_morphological_features(signals, fs=fs)
    surrogate = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=seed, n_jobs=-1)
    surrogate.fit(features_df, model_probs[:, target_class])

    explainer = shap.TreeExplainer(surrogate)
    shap_values = explainer.shap_values(features_df)
    return features_df, np.asarray(shap_values), explainer
