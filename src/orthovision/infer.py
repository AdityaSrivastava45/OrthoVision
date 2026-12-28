"""MRI-only inference from a saved OrthoVision checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from orthovision.evaluation.evaluate import baseline_config_from_dict, run_inference
from orthovision.evaluation.visualize_inference import visualize_study
from orthovision.models.baseline import DINOv2Baseline
from orthovision.preprocessing.config import PreprocessConfig
from orthovision.preprocessing.dataset import KneeStudyDataset
from orthovision.preprocessing.discovery import ensure_header_cache
from orthovision.training.trainer import collate_fn


def infer(checkpoint_path: str | Path, study_ids: list[str], output: str | Path,
          series_csv: str | Path | None = None, visualizations_dir: str | Path | None = None,
          data_root: str | Path | None = None, headers_cache: str | Path | None = None,
          cache_dir: str | Path | None = None) -> Path:
    checkpoint_path = Path(checkpoint_path).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = checkpoint.get("run_metadata", {})
    data = metadata.get("data", {})
    raw = Path(data_root or data.get("root", "data/raw"))
    series = Path(series_csv) if series_csv else raw / "test_series.csv"
    headers = Path(headers_cache or data.get("headers_cache", "outputs/reports/dicom_headers.csv"))
    ensure_header_cache(raw, headers, force=True)
    prep_raw = metadata.get("preprocessing")
    if prep_raw:
        for key in ("image_size", "clip_percentiles", "planes", "neighbor_offsets", "sample_positions"):
            if prep_raw.get(key) is not None:
                prep_raw[key] = tuple(prep_raw[key])
        prep = PreprocessConfig(**prep_raw)
    else:
        prep = PreprocessConfig()
    prep = prep.with_overrides(cache_dir=Path(cache_dir or "outputs/cache/preprocessing"))
    dataset = KneeStudyDataset(study_ids, data_root=raw, series_csv=series, headers_cache=headers,
                               cfg=prep, mode="inference")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = checkpoint["model_config"].copy()
    report_only = bool(config.pop("report_guidance", None))
    model = DINOv2Baseline(baseline_config_from_dict(config), load_pretrained=False).to(device)
    weights = checkpoint["model_state_dict"]
    if report_only:
        weights = {k: v for k, v in weights.items() if not k.startswith(("report_encoder.", "visual_projection.", "report_projection."))}
    model.load_state_dict(weights)
    results = run_inference(model, loader, device)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    if visualizations_dir:
        for i, result in enumerate(results):
            visualize_study(dataset[i], result, Path(visualizations_dir) / result["study_uid"])
    return output


def format_prediction_table(result: dict) -> str:
    rows = ["Abnormality | Probability", "--- | ---"]
    rows.extend(f"{name} | {value:.4f}" for name, value in result["probabilities"].items())
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--study-ids", nargs="+", required=True)
    parser.add_argument("--output", default="experiments/predictions/inference.json")
    parser.add_argument("--series-csv", help="Defaults to data/raw/test_series.csv")
    parser.add_argument("--visualizations-dir", default="outputs/reports/visualizations")
    parser.add_argument("--data-root", help="Override the DICOM root recorded in the checkpoint (e.g. when the checkpoint was trained on another machine)")
    parser.add_argument("--headers-cache", help="Override the header cache path recorded in the checkpoint")
    parser.add_argument("--cache-dir", help="Override the preprocessing cache directory")
    args = parser.parse_args(argv)
    result_path = infer(args.checkpoint, args.study_ids, args.output, args.series_csv, args.visualizations_dir,
                        data_root=args.data_root, headers_cache=args.headers_cache, cache_dir=args.cache_dir)
    for result in json.loads(result_path.read_text(encoding="utf-8")):
        print(f"\nStudy: {result['study_uid']}\n{format_prediction_table(result)}")
    print(f"\nPrediction/explanation JSON: {result_path}\nVisualizations: {Path(args.visualizations_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
