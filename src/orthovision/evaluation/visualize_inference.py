"""Small matplotlib outputs for MRI-only prediction and attention evidence."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def visualize_study(sample: dict, result: dict, output_dir: str | Path) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probabilities = result["probabilities"]
    labels = list(probabilities)
    values = [probabilities[name] for name in labels]
    written = []

    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    order = np.argsort(values)
    ax.barh(np.asarray(labels)[order], np.asarray(values)[order], color="#3276a8")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted probability")
    ax.set_title(f"Study {result['study_uid']} · MRI-only predictions")
    for y, value in enumerate(np.asarray(values)[order]):
        ax.text(min(value + 0.015, 0.91), y, f"{value:.3f}", va="center", fontsize=8)
    path = output_dir / "predictions.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    written.append(path)

    explanations = result.get("explanations", {})
    ranked = {}
    for label, items in explanations.items():
        for item in items:
            key = (item.get("series_uid"), item.get("center_slice_index"))
            if key not in ranked:
                ranked[key] = {"metadata": item, "weights": {}}
            ranked[key]["weights"][label] = item["attention_weight"]
    if not ranked:
        return written

    instances = list(ranked.values())
    matrix = np.full((len(labels), len(instances)), np.nan)
    for col, item in enumerate(instances):
        for row, label in enumerate(labels):
            if label in item["weights"]:
                matrix[row, col] = item["weights"][label]
    names = [f"{m.get('plane_derived') or m.get('plane_csv') or '?'}\n{m.get('center_slice_index', '?')}"
             for m in (item["metadata"] for item in instances)]
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(instances)), 5.5), layout="constrained")
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="magma", vmin=0)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_xlabel("Plane / center slice index (union of top five per label)")
    ax.set_title("Model attention/evidence visualization · not clinical localization")
    fig.colorbar(image, ax=ax, label="Attention weight")
    path = output_dir / "attention_overview.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    written.append(path)

    sample_meta = sample.get("sample_metadata", [])
    sample_images = sample.get("images")
    indices = {}
    for i, meta in enumerate(sample_meta):
        indices[(meta.get("series_uid"), meta.get("center_slice_index"))] = i
    for label, items in explanations.items():
        selected = [(item, indices.get((item.get("series_uid"), item.get("center_slice_index"))))
                    for item in items]
        selected = [(item, i) for item, i in selected if i is not None]
        if not selected:
            continue
        cols = min(3, len(selected))
        rows = (len(selected) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False, layout="constrained")
        for ax, (item, i) in zip(axes.flat, selected):
            ax.imshow(sample_images[i, 1].cpu().numpy(), cmap="gray")
            plane = item.get("plane_derived") or item.get("plane_csv") or "Unknown plane"
            ax.set_title(f"{plane} · slice {item.get('center_slice_index')}\nattention {item['attention_weight']:.3f}")
            ax.axis("off")
        for ax in list(axes.flat)[len(selected):]:
            ax.axis("off")
        fig.suptitle(f"{label}: p={probabilities[label]:.3f} · model attention/evidence examples")
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        path = output_dir / f"explanation_{slug}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        written.append(path)
    return written
