"""PTB-XL dataset loading, patient-wise splitting, and PyTorch Dataset."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import wfdb

from src.preprocessing import preprocess_ecg

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def load_ptbxl_metadata(
    data_dir: str | Path,
    superclasses: list[str] | None = None,
) -> pd.DataFrame:
    """Load ptbxl_database.csv and map SCP codes to diagnostic superclasses."""
    if superclasses is None:
        superclasses = SUPERCLASSES

    data_path = Path(data_dir)
    df = pd.read_csv(data_path / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    agg_df = pd.read_csv(data_path / "scp_statements.csv", index_col=0)
    diag_df = agg_df[agg_df["diagnostic"] == 1]

    def aggregate_diagnostic(scp_dict: dict[str, float]) -> list[str]:
        classes: list[str] = []
        for code in scp_dict.keys():
            if code in diag_df.index:
                dc = diag_df.loc[code, "diagnostic_class"]
                if isinstance(dc, str) and dc not in classes:
                    classes.append(dc)
        return classes

    df["diagnostic_superclass"] = df["scp_codes"].apply(aggregate_diagnostic)

    for sc in superclasses:
        df[f"label_{sc}"] = df["diagnostic_superclass"].apply(lambda lst: int(sc in lst))

    return df


def prepare_and_cache_splits(
    data_dir: str | Path,
    processed_dir: str | Path,
    sampling_rate: int = 100,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    filter_order: int = 4,
    normalize_per_lead: bool = True,
    train_folds: list[int] | None = None,
    val_fold: int = 9,
    test_fold: int = 10,
    force: bool = False,
) -> dict[str, dict[str, Path]]:
    """Preprocess PTB-XL waveforms once and cache train/val/test .npy arrays."""
    if train_folds is None:
        train_folds = list(range(1, 9))

    data_path = Path(data_dir)
    out_path = Path(processed_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = load_ptbxl_metadata(data_path)
    label_cols = [f"label_{sc}" for sc in SUPERCLASSES]

    splits = {
        "train": df[df["strat_fold"].isin(train_folds)].copy(),
        "val": df[df["strat_fold"] == val_fold].copy(),
        "test": df[df["strat_fold"] == test_fold].copy(),
    }

    filename_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
    paths: dict[str, dict[str, Path]] = {}

    for split_name, split_df in splits.items():
        x_file = out_path / f"X_{split_name}.npy"
        y_file = out_path / f"y_{split_name}.npy"
        meta_file = out_path / f"meta_{split_name}.csv"

        paths[split_name] = {"X": x_file, "y": y_file, "meta": meta_file}

        if not force and x_file.exists() and y_file.exists() and meta_file.exists():
            continue

        n = len(split_df)
        target_samples = int(10 * sampling_rate)
        x_arr = np.zeros((n, target_samples, 12), dtype=np.float32)
        y_arr = split_df[label_cols].values.astype(np.float32)

        for idx, (_, row) in enumerate(
            tqdm(split_df.iterrows(), total=n, desc=f"Preprocessing {split_name}")
        ):
            record_path = str(data_path / row[filename_col])
            signal, meta = wfdb.rdsamp(record_path)
            orig_fs = int(meta["fs"])
            proc = preprocess_ecg(
                signal,
                orig_fs=orig_fs,
                target_fs=sampling_rate,
                lowcut=lowcut,
                highcut=highcut,
                order=filter_order,
                normalize=normalize_per_lead,
            )
            length = min(proc.shape[0], target_samples)
            x_arr[idx, :length, :] = proc[:length, :]

        np.save(x_file, x_arr)
        np.save(y_file, y_arr)
        split_df.to_csv(meta_file)

    return paths


class PTBXLDataset(Dataset):
    """PyTorch Dataset backed by memory-mapped preprocessed PTB-XL arrays."""

    def __init__(self, x_path: str | Path, y_path: str | Path) -> None:
        self.X = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Transpose from (1000, 12) to (12, 1000) for PyTorch Conv1d
        x = np.array(self.X[idx], dtype=np.float32).T
        y = np.array(self.y[idx], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)
