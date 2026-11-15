"""Run the existing study dataset, model, trainer and checkpoint evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from orthovision.data.tabular import LABELS, load_train
from orthovision.evaluation.evaluate import evaluate_checkpoint
from orthovision.models.attention_mil import AttentionMILConfig
from orthovision.models.baseline import BaselineConfig, DINOv2Baseline
from orthovision.models.dinov2_encoder import DINOv2Config
from orthovision.preprocessing.config import load_preprocess_config
from orthovision.preprocessing.dataset import KneeStudyDataset
from orthovision.preprocessing.discovery import ensure_header_cache
from orthovision.training.split import SplitConfig, create_study_split, get_training_labels
from orthovision.training.trainer import Trainer, TrainerConfig, collate_fn
from orthovision.utils.reproducibility import set_seed


def train(config_path: str | Path) -> dict:
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if cfg.get("base_config"):
        base_path = (config_path.parent / cfg["base_config"]).resolve()
        base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        def merge(dst, src):
            for key, value in src.items():
                dst[key] = merge(dst.get(key, {}), value) if isinstance(value, dict) else value
            return dst
        cfg = merge(base, {k: v for k, v in cfg.items() if k != "base_config"})
    root = config_path.parent.parent

    def path(value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else root / p

    raw = path(cfg.get("data", {}).get("root", "data/raw"))
    labels_path = path(cfg.get("data", {}).get("labels_csv", str(raw / "train.csv")))
    series_path = path(cfg.get("data", {}).get("series_csv", str(raw / "train_series.csv")))
    header_path = path(cfg.get("data", {}).get("headers_cache", "outputs/reports/dicom_headers.csv"))
    ensure_header_cache(raw, header_path, num_workers=int(cfg.get("data", {}).get("num_workers", 4)), force=not header_path.is_file())

    labels_df = load_train(labels_path)
    available = set(pd.read_csv(header_path, usecols=["StudyInstanceUID"])["StudyInstanceUID"].dropna().astype(str))
    labeled = labels_df.loc[labels_df[list(LABELS)].notna().any(axis=1), "StudyInstanceUID"].astype(str)
    study_ids = sorted(available.intersection(labeled))
    if len(study_ids) < 2:
        raise RuntimeError(
            f"Need at least two locally available studies with structured labels; found {len(study_ids)}. "
            "Obtain labeled studies' DICOM files before training."
        )

    tr, split_raw = cfg.get("training", {}), cfg.get("split", {})
    set_seed(int(tr.get("seed", 42)), bool(tr.get("deterministic", False)))
    split = create_study_split(study_ids, SplitConfig(
        train_ratio=float(split_raw.get("train_ratio", 0.8)),
        val_ratio=float(split_raw.get("val_ratio", 0.2)),
        seed=int(split_raw.get("seed", tr.get("seed", 42))),
        patient_aware=bool(split_raw.get("patient_aware", True)),
    ), labels_path, patient_ids_csv=header_path)
    if not split.train_study_ids or not split.val_study_ids:
        raise RuntimeError("Train/validation split produced an empty partition; adjust split.train_ratio or add labeled studies.")
    split_dir = path(split_raw.get("output_dir", "experiments/splits"))
    split.save(split_dir)

    prep_path = path(cfg.get("preprocessing", {}).get("config_path", "configs/preprocessing.yaml"))
    prep_overrides = {"cache_dir": path("outputs/cache/preprocessing")}
    if "planes" in cfg.get("preprocessing", {}):
        prep_overrides["planes"] = tuple(cfg["preprocessing"]["planes"])
    prep_cfg = load_preprocess_config(prep_path).with_overrides(**prep_overrides)
    dataset_args = dict(data_root=raw, series_csv=series_path, headers_cache=header_path,
                        labels_csv=labels_path, cfg=prep_cfg)
    train_ds = KneeStudyDataset(split.train_study_ids, mode="train", **dataset_args)
    val_ds = KneeStudyDataset(split.val_study_ids, mode="val", **dataset_args)
    dl = cfg.get("dataloader", {})
    workers = int(dl.get("num_workers", 0))
    loader_args = dict(batch_size=int(tr.get("batch_size", 4)), num_workers=workers,
                       pin_memory=bool(dl.get("pin_memory", False)),
                       persistent_workers=bool(dl.get("persistent_workers", False)) and workers > 0,
                       collate_fn=collate_fn)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)

    model_raw = cfg.get("model", {})
    attention = model_raw.get("attention_mil")
    model_config = BaselineConfig(
        dinov2=DINOv2Config(**model_raw.get("dinov2", {})),
        pooling_type=model_raw.get("pooling_type", "mean"),
        pooling_kwargs=model_raw.get("pooling_kwargs", {}),
        num_labels=int(model_raw.get("num_labels", len(LABELS))),
        classifier_dropout=float(model_raw.get("classifier_dropout", 0.0)),
        attention_mil=AttentionMILConfig(**attention) if attention else None,
        report_guidance=model_raw.get("report_guidance"),
    )
    model = DINOv2Baseline(model_config)
    checkpoint_dir = path(tr.get("checkpoint_dir", "experiments/checkpoints"))
    trainer_config = TrainerConfig(
        learning_rate=float(tr.get("learning_rate", 1e-4)), weight_decay=float(tr.get("weight_decay", 1e-4)),
        epochs=int(tr.get("epochs", 20)), batch_size=int(tr.get("batch_size", 4)),
        grad_accum_steps=int(tr.get("grad_accum_steps", 1)), use_amp=bool(tr.get("use_amp", True)),
        scheduler=str(tr.get("scheduler", "cosine")), warmup_epochs=int(tr.get("warmup_epochs", 2)),
        checkpoint_dir=str(checkpoint_dir), save_best=bool(tr.get("save_best", True)),
        save_last=bool(tr.get("save_last", True)), log_interval=int(tr.get("log_interval", 10)),
        eval_interval=int(tr.get("eval_interval", 1)),
        early_stopping_patience=int(tr.get("early_stopping_patience", 10)),
        early_stopping_min_delta=float(tr.get("early_stopping_min_delta", 1e-4)),
        deterministic=bool(tr.get("deterministic", False)), seed=int(tr.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = Trainer(model, trainer_config, train_loader, val_loader, device)
    trainer.run_metadata = {
        "experiment": cfg.get("experiment", {}),
        "configuration": cfg,
        "training": tr,
        "data": {"root": str(raw), "labels_csv": str(labels_path), "series_csv": str(series_path),
                 "headers_cache": str(header_path)},
        "split": split.to_dict(),
        "preprocessing": prep_cfg.to_dict(),
        "preprocessing_config_path": str(prep_path.resolve()),
        "preprocessing_version": "2.5D-cache-v2",
        "label_names": list(LABELS),
    }
    trainer.set_criterion(get_training_labels(split.train_study_ids, labels_path),
                          weight_method=str(cfg.get("loss", {}).get("weight_method", "balanced")),
                          min_weight=float(cfg.get("loss", {}).get("min_weight", 0.1)),
                          max_weight=float(cfg.get("loss", {}).get("max_weight", 10.0)))
    history = trainer.train()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    last_checkpoint = checkpoint_dir / "last_model.pt"
    trainer.save_checkpoint(last_checkpoint)
    best_checkpoint = checkpoint_dir / "best_model.pt"
    checkpoint = best_checkpoint if best_checkpoint.is_file() else last_checkpoint
    evaluation = evaluate_checkpoint(checkpoint.name, val_loader, device, checkpoint_base_dir=str(checkpoint_dir))
    result_path = path(cfg.get("output", {}).get("predictions_dir", "experiments/predictions")) / "evaluation.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = evaluation["metrics"]
    predictions = evaluation["predictions"]
    valid_studies = {name: int(pd.notna(predictions["labels"][:, i]).sum()) for i, name in enumerate(LABELS)}
    result_path.write_text(json.dumps({
        "experiment": cfg.get("experiment", {}).get("name"), "history": history,
        "macro_roc_auc": metrics.macro_auc, "per_label_roc_auc": metrics.per_label_auc,
        "valid_labels": metrics.valid_labels, "valid_studies_per_label": valid_studies,
        "macro_pr_auc": metrics.macro_pr_auc, "per_label_pr_auc": metrics.per_label_pr_auc,
        "training_seconds": history["total_time"],
        "inference_seconds": predictions.get("inference_seconds"),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "checkpoint": str(checkpoint),
    }, indent=2, default=str), encoding="utf-8")
    return {"checkpoint": checkpoint, "evaluation": result_path, "split": split}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train OrthoVision from YAML")
    parser.add_argument("--config", default="configs/baseline_dinov2.yaml")
    args = parser.parse_args(argv)
    result = train(args.config)
    print(f"checkpoint: {result['checkpoint']}\nevaluation: {result['evaluation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
