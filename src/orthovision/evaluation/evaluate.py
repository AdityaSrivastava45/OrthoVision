"""Evaluation utilities for trained models."""

from __future__ import annotations

import logging
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from orthovision.models.baseline import DINOv2Baseline, BaselineConfig
from orthovision.models.attention_mil import AttentionMILConfig
from orthovision.models.dinov2_encoder import DINOv2Config
from orthovision.training.losses import create_loss_function
from orthovision.training.metrics import (
    AUCMetrics,
    compute_auc_metrics,
    log_metrics,
    predictions_to_numpy,
)
from orthovision.training.trainer import collate_fn

log = logging.getLogger("orthovision.evaluation.evaluate")


def _resolve_safe_path(base_dir: Path, relative_path: str) -> Path:
    """Resolve a path safely within base directory."""
    base_dir = base_dir.resolve()
    full_path = (base_dir / relative_path).resolve()
    if not full_path.is_relative_to(base_dir):
        raise ValueError(f"Path {full_path} escapes base directory {base_dir}")
    return full_path


def evaluate_model(
    model: DINOv2Baseline,
    dataloader: DataLoader,
    device: torch.device,
    criterion: Any = None,
    return_predictions: bool = False,
) -> tuple[float, AUCMetrics, dict[str, Any] | None]:
    """Evaluate model on a dataset."""
    model.eval()
    all_logits = []
    all_labels = []
    all_study_uids = []
    total_loss = 0.0
    num_batches = 0

    started = time.perf_counter()
    with torch.no_grad():
        for batch in dataloader:
            images = batch["images"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            logits = model(images, mask, batch.get("sample_metadata"))

            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += loss.item()
                num_batches += 1

            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
            all_study_uids.extend(batch["study_uids"])

    logits_cat = torch.cat(all_logits, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)

    y_score = predictions_to_numpy(logits_cat)
    y_true = labels_cat.numpy()
    metrics = compute_auc_metrics(y_true, y_score)

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    inference_seconds = time.perf_counter() - started

    predictions = None
    if return_predictions:
        predictions = {
            "study_uids": all_study_uids,
            "logits": logits_cat.numpy(),
            "probs": y_score,
            "labels": y_true,
            "inference_seconds": inference_seconds,
        }

    return avg_loss, metrics, predictions


def evaluate_checkpoint(
    checkpoint_path: str,
    dataloader: DataLoader,
    device: torch.device,
    baseline_config: BaselineConfig | None = None,
    checkpoint_base_dir: str = "experiments/checkpoints",
) -> dict[str, Any]:
    """Evaluate a saved checkpoint."""
    base_dir = Path(checkpoint_base_dir).resolve()
    safe_path = _resolve_safe_path(base_dir, checkpoint_path)
    checkpoint = torch.load(safe_path, map_location=device, weights_only=True)

    if baseline_config is None:
        model_config = checkpoint.get("model_config", {})
        model_config = dict(model_config)
        model_config.pop("report_guidance", None)
        baseline_config = baseline_config_from_dict(model_config)

    model = DINOv2Baseline(baseline_config, load_pretrained=False).to(device)
    state = {k: v for k, v in checkpoint["model_state_dict"].items()
             if not k.startswith(("report_encoder.", "visual_projection.", "report_projection."))}
    model.load_state_dict(state)

    criterion = create_loss_function(device=device)
    if checkpoint.get("criterion_pos_weight") is not None:
        criterion.pos_weight = checkpoint["criterion_pos_weight"].to(device)

    avg_loss, metrics, predictions = evaluate_model(
        model, dataloader, device, criterion, return_predictions=True
    )

    log_metrics(metrics, prefix="Checkpoint evaluation ")

    return {
        "loss": avg_loss,
        "metrics": metrics,
        "predictions": predictions,
        "checkpoint_info": {
            "epoch": checkpoint.get("epoch"),
            "global_step": checkpoint.get("global_step"),
            "best_macro_auc": checkpoint.get("best_macro_auc"),
        },
    }


def baseline_config_from_dict(model_config: dict) -> BaselineConfig:
    return BaselineConfig(
        dinov2=DINOv2Config(**model_config.get("dinov2", {})),
        pooling_type=model_config.get("pooling_type", "mean"),
        pooling_kwargs=model_config.get("pooling_kwargs", {}),
        num_labels=model_config.get("num_labels", 12),
        classifier_dropout=model_config.get("classifier_dropout", 0.0),
        attention_mil=AttentionMILConfig(**model_config["attention_mil"]) if model_config.get("attention_mil") else None,
        report_guidance=model_config.get("report_guidance"),
    )


def run_inference(
    model: DINOv2Baseline,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Run inference and return predictions with binary decisions."""
    model.eval()
    results = []

    with torch.no_grad():
        for batch in dataloader:
            images = batch["images"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            metadata = batch.get("sample_metadata")
            output = model.inference(images, mask, metadata)
            probs = output["probs"].numpy()
            attention = output["attention"]
            preds = (probs >= threshold).astype(int)

            for i, study_uid in enumerate(batch["study_uids"]):
                explanations = {}
                if attention is not None:
                    for label_idx, label in enumerate(model.labels):
                        ranked = torch.argsort(attention[i, :, label_idx], descending=True)
                        explanations[label] = [
                            {**metadata[i][int(j)], "attention_weight": float(attention[i, j, label_idx])}
                            for j in ranked[:5] if mask[i, j] and metadata and metadata[i][int(j)]
                        ]
                results.append({
                    "study_uid": study_uid,
                    "probabilities": dict(zip(model.labels, probs[i].tolist())),
                    "predictions": dict(zip(model.labels, preds[i].tolist())),
                    "explanations": explanations,
                    "explanation_note": "Attention is a model evidence visualization, not definitive clinical localization.",
                })

    return results
