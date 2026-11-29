"""Standalone CLI script to generate 1D Grad-CAM heatmaps for new ECG samples."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure project root is on sys.path when invoked as `python scripts/generate_gradcam.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import wfdb

from src.dataset import SUPERCLASSES
from src.model import build_resnet1d18
from src.preprocessing import preprocess_ecg
from src.visualization import plot_interactive_plotly_ecg, plot_pmecg_with_attention
from src.xai import GradCAM1D


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 1D Grad-CAM heatmap for an ECG WFDB record.")
    parser.add_argument("--record", type=str, required=True, help="Path to WFDB record (without .hea/.dat)")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/resnet1d18_best.pth")
    parser.add_argument("--target-class", type=str, default="MI", choices=SUPERCLASSES)
    parser.add_argument("--output-dir", type=str, default="reports/gradcam_samples")
    args = parser.parse_args()

    device = torch.device("cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model_cfg = cfg["model"]
    prep_cfg = cfg["preprocessing"]

    model = build_resnet1d18(
        in_channels=int(model_cfg["in_channels"]),
        num_classes=int(model_cfg["num_classes"]),
        base_filters=int(model_cfg["base_filters"]),
        kernel_size=int(model_cfg["kernel_size"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    raw_signal, meta = wfdb.rdsamp(args.record)
    orig_fs = int(meta["fs"])
    target_fs = int(cfg["data"]["sampling_rate"])

    proc_signal = preprocess_ecg(
        raw_signal,
        orig_fs=orig_fs,
        target_fs=target_fs,
        lowcut=float(prep_cfg["bandpass_low_hz"]),
        highcut=float(prep_cfg["bandpass_high_hz"]),
        order=int(prep_cfg["filter_order"]),
        normalize=bool(prep_cfg["normalize_per_lead"]),
    )

    # Keep filtered but un-normalized signal (in mV) for clinical pmecg plotting
    raw_filtered_mv = preprocess_ecg(
        raw_signal,
        orig_fs=orig_fs,
        target_fs=target_fs,
        lowcut=float(prep_cfg["bandpass_low_hz"]),
        highcut=float(prep_cfg["bandpass_high_hz"]),
        order=int(prep_cfg["filter_order"]),
        normalize=False,
    )

    x_tensor = torch.from_numpy(proc_signal.T).unsqueeze(0).to(device)
    target_idx = SUPERCLASSES.index(args.target_class)

    gradcam = GradCAM1D(model)
    heatmap, probs = gradcam.generate(x_tensor, target_class=target_idx)
    gradcam.remove_hooks()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.record).name

    npy_path = out_dir / f"{stem}_{args.target_class}_gradcam.npy"
    np.save(npy_path, heatmap)

    pmecg_path = plot_pmecg_with_attention(
        ecg_signal=raw_filtered_mv,
        gradcam_heatmap=heatmap,
        output_path=out_dir / f"{stem}_{args.target_class}_pmecg.png",
        sampling_rate=float(target_fs),
        title_note=(
            f"Record {stem} | Target: {args.target_class} "
            f"(p={probs[target_idx]:.1%}) | NORM={probs[0]:.1%}, MI={probs[1]:.1%}, "
            f"STTC={probs[2]:.1%}, CD={probs[3]:.1%}, HYP={probs[4]:.1%}"
        ),
    )

    html_path = plot_interactive_plotly_ecg(
        ecg_signal=raw_filtered_mv,
        gradcam_heatmap=heatmap,
        probs=probs,
        output_html=out_dir / f"{stem}_{args.target_class}_interactive.html",
        sampling_rate=float(target_fs),
        target_class_name=args.target_class,
        title=f"1D Grad-CAM Explanation — Record {stem}",
    )

    print(f"Predicted probabilities: {dict(zip(SUPERCLASSES, np.round(probs, 4).tolist()))}")
    print(f"Saved Grad-CAM array: {npy_path}")
    print(f"Saved pmecg plot:     {pmecg_path}")
    print(f"Saved Plotly HTML:    {html_path}")


if __name__ == "__main__":
    main()
