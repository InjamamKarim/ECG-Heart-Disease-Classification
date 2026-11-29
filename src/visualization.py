"""Clinical pmecg and interactive Plotly visualizations for ECG XAI & stakeholders."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pmecg
from sklearn.metrics import auc, precision_recall_curve, roc_curve

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def plot_pmecg_with_attention(
    ecg_signal: np.ndarray,
    gradcam_heatmap: np.ndarray,
    output_path: str | Path,
    sampling_rate: float = 100.0,
    lead_weights: np.ndarray | None = None,
    patient_info: dict[str, object] | None = None,
    title_note: str | None = None,
) -> Path:
    """Plot a clinical paper-like 12-lead ECG with overlaid Grad-CAM attention using pmecg.

    Args:
        ecg_signal: Raw or filtered ECG waveform of shape (T, 12) in mV.
        gradcam_heatmap: 1D Grad-CAM temporal heatmap of shape (T,) in [0, 1].
        output_path: Destination PNG/PDF path.
        sampling_rate: Sampling frequency in Hz (default 100.0).
        lead_weights: Optional (12,) lead importance weights to modulate attention per lead.
        patient_info: Optional dict with keys like patient_name, age, sex, date.
        title_note: Optional diagnostic narrative subtitle added to the figure.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ecg_df = pd.DataFrame(ecg_signal, columns=LEAD_NAMES)

    if lead_weights is not None:
        w = np.asarray(lead_weights, dtype=np.float32)
        w = w / (w.max() + 1e-8)
        att_2d = gradcam_heatmap[:, None] * (0.35 + 0.65 * w[None, :])
    else:
        att_2d = np.repeat(gradcam_heatmap[:, None], len(LEAD_NAMES), axis=1)

    att_df = pd.DataFrame(att_2d, columns=LEAD_NAMES)

    info_obj = None
    if patient_info:
        info_obj = pmecg.ECGInformation(
            hospital=str(patient_info.get("hospital", "PTB-XL Clinical Benchmark")),
            patient_name=str(patient_info.get("patient_name", "Anonymous")),
            age=int(patient_info["age"]) if patient_info.get("age") is not None else None,
            sex=str(patient_info.get("sex", "")) or None,
            date=str(patient_info.get("date", "")) or None,
            machine_model="1D ResNet-18 + Grad-CAM",
            filter="0.5-40 Hz Bandpass",
        )

    plotter = pmecg.ECGPlotter(
        grid_mode="cm",
        speed=25.0,
        voltage=10.0,
        print_information=info_obj is not None,
        show_time_axis=True,
        show_calibration=True,
        show_leads_labels=True,
        show_dpi=300,
    )

    attn_map = pmecg.BackgroundAttentionMap(
        data=att_df,
        polarity="positive",
        show_colormap=True,
    )

    fig = plotter.plot(
        ecg_data=ecg_df,
        sampling_frequency=sampling_rate,
        show=False,
        information=info_obj,
        attention_map=attn_map,
    )
    if title_note:
        fig.suptitle(title_note, fontsize=11, fontweight="bold", y=0.995)

    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_interactive_plotly_ecg(
    ecg_signal: np.ndarray,
    gradcam_heatmap: np.ndarray,
    probs: np.ndarray,
    output_html: str | Path,
    sampling_rate: float = 100.0,
    target_class_name: str = "MI",
    lead_shap: np.ndarray | None = None,
    title: str = "Interactive 12-Lead ECG Diagnostic Narrative",
) -> Path:
    """Create an interactive Plotly dashboard with 12-lead ECG, Grad-CAM attention, and predictions."""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)

    t = np.arange(ecg_signal.shape[0]) / sampling_rate

    fig = make_subplots(
        rows=13,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.012,
        row_heights=[0.12] + [0.073] * 12,
        subplot_titles=[f"Grad-CAM Temporal Attention ({target_class_name})"] + [f"Lead {l}" for l in LEAD_NAMES],
    )

    # Row 1: Temporal Grad-CAM Attention Weight
    fig.add_trace(
        go.Scatter(
            x=t,
            y=gradcam_heatmap,
            mode="lines",
            fill="tozeroy",
            name="Grad-CAM Attention",
            line=dict(color="crimson", width=2),
            fillcolor="rgba(220, 20, 60, 0.25)",
            hovertemplate="Time: %{x:.2f}s<br>Attention: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Rows 2..13: 12 ECG Leads
    for i, lead in enumerate(LEAD_NAMES):
        row_idx = i + 2
        lead_weight_str = f" (SHAP={lead_shap[i]:.3f})" if lead_shap is not None else ""
        fig.add_trace(
            go.Scatter(
                x=t,
                y=ecg_signal[:, i],
                mode="lines",
                name=f"{lead}{lead_weight_str}",
                line=dict(color="#1f3b4d", width=1.2),
                customdata=gradcam_heatmap,
                hovertemplate=(
                    f"Lead {lead}<br>Time: %{{x:.2f}}s<br>"
                    "Amplitude: %{y:.3f}<br>Attention: %{customdata:.3f}<extra></extra>"
                ),
            ),
            row=row_idx,
            col=1,
        )

        # Highlight high-attention windows (> 0.6)
        high_mask = gradcam_heatmap >= 0.6
        if np.any(high_mask):
            in_region = False
            start_t = 0.0
            for idx_t, flag in enumerate(high_mask):
                if flag and not in_region:
                    in_region = True
                    start_t = float(t[idx_t])
                elif not flag and in_region:
                    in_region = False
                    fig.add_vrect(
                        x0=start_t,
                        x1=float(t[idx_t]),
                        fillcolor="rgba(255, 65, 54, 0.18)",
                        line_width=0,
                        row=row_idx,
                        col=1,
                    )
            if in_region:
                fig.add_vrect(
                    x0=start_t,
                    x1=float(t[-1]),
                    fillcolor="rgba(255, 65, 54, 0.18)",
                    line_width=0,
                    row=row_idx,
                    col=1,
                )

    pred_summary = " | ".join(f"{cls}: {p:.1%}" for cls, p in zip(SUPERCLASSES, probs))
    fig.update_layout(
        height=1650,
        title=dict(text=f"{title}<br><sup>Model Predictions — {pred_summary}</sup>", x=0.5),
        showlegend=False,
        template="plotly_white",
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="Time (seconds)", row=13, col=1)
    fig.write_html(str(out))
    return out


def plot_lead_shap_bar(
    lead_importance: np.ndarray,
    output_html: str | Path,
    title: str = "SHAP Lead Importance",
) -> Path:
    """Plot horizontal bar chart of 12-lead SHAP importance."""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)

    order = np.argsort(lead_importance)
    leads_sorted = [LEAD_NAMES[i] for i in order]
    vals_sorted = lead_importance[order]

    fig = go.Figure(
        go.Bar(
            x=vals_sorted,
            y=leads_sorted,
            orientation="h",
            marker=dict(color=vals_sorted, colorscale="Reds"),
            hovertemplate="Lead %{y}: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Normalized Mean |SHAP Value|",
        yaxis_title="ECG Lead",
        template="plotly_white",
        height=450,
    )
    fig.write_html(str(out))
    return out


def plot_evaluation_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    history: list[dict[str, float]],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save training history curves and test-set ROC/PR curves."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training history
    hist_df = pd.DataFrame(history)
    fig_hist, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], marker="o", label="Train Loss")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(hist_df["epoch"], hist_df["val_macro_auroc"], marker="o", label="Val Macro AUROC")
    axes[1].plot(hist_df["epoch"], hist_df["val_macro_auprc"], marker="s", label="Val Macro AUPRC")
    axes[1].plot(hist_df["epoch"], hist_df["val_macro_f1"], marker="^", label="Val Macro F1")
    axes[1].set_title("Validation Benchmark Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig_hist.tight_layout()
    hist_path = out_dir / "training_curves.png"
    fig_hist.savefig(hist_path, dpi=200)
    plt.close(fig_hist)

    # 2. ROC & PR curves
    fig_roc, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, cls in enumerate(SUPERCLASSES):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, label=f"{cls} (AUROC = {roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true[:, i], y_prob[:, i])
        pr_auc = auc(rec, prec)
        axes[1].plot(rec, prec, label=f"{cls} (AUPRC = {pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("Test Set ROC Curves (Fold 10)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Test Set Precision-Recall Curves (Fold 10)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)

    fig_roc.tight_layout()
    roc_path = out_dir / "roc_pr_curves.png"
    fig_roc.savefig(roc_path, dpi=200)
    plt.close(fig_roc)

    return hist_path, roc_path
