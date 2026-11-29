"""Training and evaluation pipeline for 1D ResNet-18 on PTB-XL."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from src.dataset import PTBXLDataset, SUPERCLASSES, prepare_and_cache_splits
from src.losses import build_loss
from src.metrics import compute_multilabel_metrics, find_optimal_thresholds
from src.model import build_resnet1d18


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_dataset(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs, all_targets = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y.numpy())
    return np.vstack(all_targets), np.vstack(all_probs)


def train_pipeline(config_path: str | Path = "configs/config.yaml", max_epochs: int | None = None) -> None:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["training"]["seed"])
    set_seed(seed)
    device = get_device()
    print(f"Using device: {device}")

    data_cfg = cfg["data"]
    prep_cfg = cfg["preprocessing"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]

    paths = prepare_and_cache_splits(
        data_dir=data_cfg["data_dir"],
        processed_dir=data_cfg["processed_dir"],
        sampling_rate=int(data_cfg["sampling_rate"]),
        lowcut=float(prep_cfg["bandpass_low_hz"]),
        highcut=float(prep_cfg["bandpass_high_hz"]),
        filter_order=int(prep_cfg["filter_order"]),
        normalize_per_lead=bool(prep_cfg["normalize_per_lead"]),
        train_folds=list(data_cfg["train_folds"]),
        val_fold=int(data_cfg["val_fold"]),
        test_fold=int(data_cfg["test_fold"]),
    )

    train_ds = PTBXLDataset(paths["train"]["X"], paths["train"]["y"])
    val_ds = PTBXLDataset(paths["val"]["X"], paths["val"]["y"])
    test_ds = PTBXLDataset(paths["test"]["X"], paths["test"]["y"])

    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg.get("num_workers", 0))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # Class imbalance weights from training split
    y_train = train_ds.y
    pos_counts = y_train.sum(axis=0)
    neg_counts = len(y_train) - pos_counts
    pos_weight = torch.tensor(
        np.clip(neg_counts / np.maximum(pos_counts, 1.0), 1.0, 10.0),
        dtype=torch.float32,
        device=device,
    )
    print(f"Training samples: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    print("Class pos_weight:", dict(zip(SUPERCLASSES, pos_weight.cpu().numpy().round(2).tolist())))

    model = build_resnet1d18(
        in_channels=int(model_cfg["in_channels"]),
        num_classes=int(model_cfg["num_classes"]),
        base_filters=int(model_cfg["base_filters"]),
        kernel_size=int(model_cfg["kernel_size"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)

    criterion = build_loss(
        loss_type=str(train_cfg["loss_type"]),
        pos_weight=pos_weight,
        focal_gamma=float(train_cfg.get("focal_gamma", 2.0)),
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(train_cfg["lr_scheduler_factor"]),
        patience=int(train_cfg["lr_scheduler_patience"]),
    )

    epochs = int(max_epochs if max_epochs is not None else train_cfg["epochs"])
    early_patience = int(train_cfg["early_stopping_patience"])
    ckpt_path = Path(train_cfg["checkpoint_path"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(eval_cfg["results_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    best_val_auroc = -1.0
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)

        train_loss = running_loss / len(train_ds)
        val_true, val_prob = predict_dataset(model, val_loader, device)
        val_metrics = compute_multilabel_metrics(val_true, val_prob, thresholds=0.5)
        val_auroc = float(val_metrics["macro_auroc"])
        val_auprc = float(val_metrics["macro_auprc"])
        val_f1 = float(val_metrics["macro_f1"])
        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(val_auroc)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_auroc": val_auroc,
            "val_macro_auprc": val_auprc,
            "val_macro_f1": val_f1,
            "lr": current_lr,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | Loss: {train_loss:.4f} | "
            f"Val AUROC: {val_auroc:.4f} | Val AUPRC: {val_auprc:.4f} | "
            f"Val F1: {val_f1:.4f} | LR: {current_lr:.2e}"
        )

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            epochs_no_improve = 0
            val_thresholds = (
                find_optimal_thresholds(val_true, val_prob)
                if eval_cfg.get("optimize_thresholds_on_val", True)
                else np.full(len(SUPERCLASSES), 0.5, dtype=np.float32)
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "val_macro_auroc": best_val_auroc,
                    "val_thresholds": val_thresholds.tolist(),
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_patience:
                print(f"Early stopping triggered at epoch {epoch} (best Val AUROC: {best_val_auroc:.4f}).")
                break

    # Load best checkpoint and evaluate on held-out Test fold (fold 10)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    thresholds = np.array(ckpt["val_thresholds"], dtype=np.float32)

    test_true, test_prob = predict_dataset(model, test_loader, device)
    test_metrics = compute_multilabel_metrics(test_true, test_prob, thresholds=thresholds)
    test_metrics["best_epoch"] = int(ckpt["epoch"])
    test_metrics["val_macro_auroc"] = float(ckpt["val_macro_auroc"])

    with open(reports_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)
    with open(reports_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\n=== Held-Out Test Set (Fold 10) Results ===")
    print(f"Macro AUROC: {test_metrics['macro_auroc']:.4f}")
    print(f"Macro AUPRC: {test_metrics['macro_auprc']:.4f}")
    print(f"Macro F1:    {test_metrics['macro_f1']:.4f}")
    for cls_name, cls_stats in test_metrics["per_class"].items():
        print(
            f"  {cls_name:4s} | AUROC: {cls_stats['auroc']:.4f} | "
            f"AUPRC: {cls_stats['auprc']:.4f} | F1: {cls_stats['f1']:.4f} | "
            f"th: {cls_stats['threshold']:.2f} | n={cls_stats['support']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1D ResNet-18 on PTB-XL")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs")
    args = parser.parse_args()
    train_pipeline(config_path=args.config, max_epochs=args.epochs)


if __name__ == "__main__":
    main()
