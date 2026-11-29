"""Generate evaluation plots, XAI (Grad-CAM + Lead/Feature SHAP), and stakeholder visuals."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from torch.utils.data import DataLoader
import wfdb
import yaml

from src.dataset import PTBXLDataset, SUPERCLASSES
from src.model import build_resnet1d18
from src.preprocessing import preprocess_ecg
from src.train import get_device, predict_dataset
from src.visualization import (
    LEAD_NAMES,
    plot_evaluation_curves,
    plot_interactive_plotly_ecg,
    plot_lead_shap_bar,
    plot_pmecg_with_attention,
)
from src.xai import GradCAM1D, compute_feature_shap, compute_lead_shap


def main() -> None:
    with open("configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    reports_dir = Path(cfg["evaluation"]["results_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(cfg["training"]["checkpoint_path"], map_location=device, weights_only=False)
    model_cfg = cfg["model"]
    model = build_resnet1d18(
        in_channels=int(model_cfg["in_channels"]),
        num_classes=int(model_cfg["num_classes"]),
        base_filters=int(model_cfg["base_filters"]),
        kernel_size=int(model_cfg["kernel_size"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    proc_dir = Path(cfg["data"]["processed_dir"])
    test_ds = PTBXLDataset(proc_dir / "X_test.npy", proc_dir / "y_test.npy")
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    meta_test = pd.read_csv(proc_dir / "meta_test.csv", index_col="ecg_id")

    y_true, y_prob = predict_dataset(model, test_loader, device)
    with open(reports_dir / "training_history.json", "r") as f:
        history = json.load(f)

    hist_path, roc_path = plot_evaluation_curves(y_true, y_prob, history, reports_dir)
    print(f"Saved training curves: {hist_path}")
    print(f"Saved ROC/PR curves:   {roc_path}")

    # Select a confirmed MI case in test set with high predicted MI confidence
    mi_idx = SUPERCLASSES.index("MI")
    mi_mask = y_true[:, mi_idx] == 1
    mi_candidates = np.where(mi_mask)[0]
    best_local = mi_candidates[np.argmax(y_prob[mi_candidates, mi_idx])]
    best_ecg_id = meta_test.index[best_local]
    best_row = meta_test.loc[best_ecg_id]
    print(f"Selected Diagnostic Narrative MI case: ecg_id={best_ecg_id}, p(MI)={y_prob[best_local, mi_idx]:.4f}")

    # Load raw signal in mV (filtered but un-normalized) for clinical pmecg plotting
    data_dir = Path(cfg["data"]["data_dir"])
    prep_cfg = cfg["preprocessing"]
    raw_sig, meta = wfdb.rdsamp(str(data_dir / best_row["filename_lr"]))
    raw_filtered_mv = preprocess_ecg(
        raw_sig,
        orig_fs=int(meta["fs"]),
        target_fs=int(cfg["data"]["sampling_rate"]),
        lowcut=float(prep_cfg["bandpass_low_hz"]),
        highcut=float(prep_cfg["bandpass_high_hz"]),
        order=int(prep_cfg["filter_order"]),
        normalize=False,
    )

    x_sample, _ = test_ds[best_local]
    x_sample = x_sample.unsqueeze(0).to(device)

    # 1. 1D Grad-CAM
    gradcam = GradCAM1D(model)
    heatmap, probs = gradcam.generate(x_sample, target_class=mi_idx)
    gradcam.remove_hooks()
    np.save(reports_dir / "stakeholder_mi_gradcam.npy", heatmap)

    # 2. Lead-level SHAP
    bg_indices = np.linspace(0, len(test_ds) - 1, 32, dtype=int)
    bg_batch = torch.stack([test_ds[i][0] for i in bg_indices]).to(device)
    lead_shap = compute_lead_shap(model, bg_batch, x_sample, target_class=mi_idx)
    lead_shap_dict = dict(zip(LEAD_NAMES, np.round(lead_shap, 4).tolist()))
    print("Lead SHAP importance for MI case:", lead_shap_dict)

    # 3. pmecg clinical plot with Grad-CAM + Lead SHAP weighting
    patient_info = {
        "hospital": "PTB-XL Test Fold 10",
        "patient_name": f"ECG-{best_ecg_id}",
        "age": int(best_row["age"]) if pd.notna(best_row["age"]) else None,
        "sex": "M" if best_row["sex"] == 0 else ("F" if best_row["sex"] == 1 else None),
    }
    pmecg_path = plot_pmecg_with_attention(
        ecg_signal=raw_filtered_mv,
        gradcam_heatmap=heatmap,
        output_path=reports_dir / "stakeholder_mi_pmecg.png",
        sampling_rate=float(cfg["data"]["sampling_rate"]),
        lead_weights=lead_shap,
        patient_info=patient_info,
        title_note=(
            f"Diagnostic Narrative (ECG {best_ecg_id}) — Confirmed MI | "
            f"Model p(MI)={probs[mi_idx]:.1%}, p(NORM)={probs[0]:.1%}"
        ),
    )
    print(f"Saved pmecg stakeholder plot: {pmecg_path}")

    # 4. Interactive Plotly dashboard + Lead SHAP bar chart
    plotly_path = plot_interactive_plotly_ecg(
        ecg_signal=raw_filtered_mv,
        gradcam_heatmap=heatmap,
        probs=probs,
        output_html=reports_dir / "stakeholder_mi_interactive.html",
        sampling_rate=float(cfg["data"]["sampling_rate"]),
        target_class_name="MI",
        lead_shap=lead_shap,
        title=f"Diagnostic Narrative: Confirmed MI (ECG {best_ecg_id})",
    )
    lead_bar_path = plot_lead_shap_bar(
        lead_importance=lead_shap,
        output_html=reports_dir / "stakeholder_lead_shap.html",
        title=f"SHAP Lead Importance — Confirmed MI (ECG {best_ecg_id})",
    )
    print(f"Saved interactive Plotly ECG: {plotly_path}")
    print(f"Saved SHAP lead importance:   {lead_bar_path}")

    # 5. Global Feature-level SHAP (morphological features across 400 test ECGs)
    subset_n = min(400, len(test_ds))
    X_sub = np.array(test_ds.X[:subset_n], dtype=np.float32)
    probs_sub = y_prob[:subset_n]
    feat_df, feat_shap_vals, _ = compute_feature_shap(
        signals=X_sub,
        model_probs=probs_sub,
        target_class=mi_idx,
        fs=float(cfg["data"]["sampling_rate"]),
    )
    plt.figure(figsize=(10, 6))
    shap.summary_plot(feat_shap_vals, feat_df, max_display=15, show=False)
    plt.title("Global Feature-Level SHAP Importance for MI Prediction")
    plt.tight_layout()
    feat_shap_path = reports_dir / "shap_feature_summary.png"
    plt.savefig(feat_shap_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved Feature SHAP summary:   {feat_shap_path}")

    # Save narrative metadata JSON
    narrative_info = {
        "ecg_id": int(best_ecg_id),
        "age": float(best_row["age"]) if pd.notna(best_row["age"]) else None,
        "sex": int(best_row["sex"]) if pd.notna(best_row["sex"]) else None,
        "scp_codes": str(best_row["scp_codes"]),
        "predicted_probs": dict(zip(SUPERCLASSES, np.round(probs, 4).tolist())),
        "lead_shap_importance": lead_shap_dict,
    }
    with open(reports_dir / "stakeholder_narrative.json", "w") as f:
        json.dump(narrative_info, f, indent=2)


if __name__ == "__main__":
    main()
