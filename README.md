# ECG Heart Disease Classification (PTB-XL 12-Lead 1D ResNet-18)

Multi-label deep learning pipeline for detecting cardiac abnormalities from 10-second, 12-lead ECG recordings on the **PTB-XL** clinical benchmark (`NORM`, `MI`, `STTC`, `CD`, `HYP`).

## Project Structure

```
├── configs/config.yaml              # Data, preprocessing, model, training & eval config
├── src/
│   ├── preprocessing.py             # 0.5–40 Hz Butterworth bandpass filter + per-lead Z-score
│   ├── dataset.py                   # PTB-XL metadata mapping & patient-wise 10-fold split
│   ├── model.py                     # 1D ResNet-18 architecture (Conv1d + BatchNorm1d)
│   ├── losses.py                    # Weighted BCE & Multi-Label Focal Loss
│   ├── metrics.py                   # Macro AUROC, Macro AUPRC, Macro F1 & threshold tuning
│   ├── train.py                     # Training loop with ReduceLROnPlateau & Early Stopping
│   ├── xai.py                       # 1D Grad-CAM, Lead-level SHAP & Morphological Feature SHAP
│   └── visualization.py             # pmecg paper-like ECG + attention maps & Plotly dashboards
├── scripts/
│   ├── generate_gradcam.py          # Standalone CLI to generate Grad-CAM for any WFDB record
│   └── run_xai_and_viz.py           # Generates evaluation curves, XAI & stakeholder visuals
├── notebooks/
│   └── ecg_classification_pipeline.ipynb  # End-to-end documented notebook
├── checkpoints/                     # Saved best model weights (.pth)
└── reports/                         # Metrics, training curves, pmecg & Plotly outputs
```

## Quickstart

1. **Activate virtual environment**:
   ```bash
   source .venv/bin/activate
   ```
2. **Train 1D ResNet-18** (preprocesses & caches PTB-XL folds 1–8 train, 9 val, 10 test):
   ```bash
   python -m src.train --config configs/config.yaml
   ```
3. **Run XAI & Stakeholder Visualizations**:
   ```bash
   python scripts/run_xai_and_viz.py
   ```
4. **Generate 1D Grad-CAM for a new ECG sample**:
   ```bash
   python scripts/generate_gradcam.py --record data/raw/ptb-xl/records100/00000/00001_lr --target-class MI
   ```
