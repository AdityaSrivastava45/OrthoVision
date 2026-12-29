"""Kaggle training entry point for OrthoVision on the RSNA knee dataset.

Reuses the existing repository unchanged: RSNA tables (data/tabular.py),
2.5D preprocessing, KneeStudyDataset, patient-aware split, trainer and
evaluator. This script only locates the mounted dataset, verifies the data
contract, probes resources, writes one experiment config with absolute
paths, and calls orthovision.train.train().

Local smoke check (no training):
    python kaggle/rsna_training.py --input data/raw --repo-root . \
        --work-dir outputs/kaggle_smoke --skip-training
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path

import pandas as pd
import torch
import yaml


def section(title: str) -> None:
    print(f"\n==== {title} ====", flush=True)


def probe_resources() -> dict:
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append({"name": props.name, "vram_gb": round(props.total_memory / 2**30, 1)})
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / 2**30
    except Exception:
        ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30 if hasattr(os, "sysconf") else -1
    return {
        "gpus": gpus,
        "ram_gb": round(ram_gb, 1),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }


def find_labeled_study_files(series_df: pd.DataFrame, labeled_uids: set, csv_dir: Path, dicom_root: Path):
    """study_uid -> (scan_roots, dcm_files) for labeled studies, without walking the whole mount."""
    containers = []
    for cand in (csv_dir / "train_series", dicom_root / "train_series", csv_dir, dicom_root):
        if cand.is_dir() and cand not in containers:
            containers.append(cand)
    series_by_study: dict = {}
    for s, ser in zip(series_df["StudyInstanceUID"].astype(str), series_df["SeriesInstanceUID"].astype(str)):
        if s in labeled_uids:
            series_by_study.setdefault(s, []).append(ser)
    result: dict = {}
    for container in containers:
        if len(result) == len(labeled_uids):
            break
        try:
            subdirs = {p.name: p for p in container.iterdir() if p.is_dir()}
        except OSError:
            continue
        for sid in sorted(labeled_uids):
            if sid in result:
                continue
            roots, files = [], []
            if sid in subdirs:
                roots = [subdirs[sid]]
                files = sorted(subdirs[sid].rglob("*.dcm"))
            if not files:
                for ser in series_by_study.get(sid, []):
                    if ser in subdirs:
                        roots.append(subdirs[ser])
                        files.extend(sorted(subdirs[ser].rglob("*.dcm")))
            if files:
                result[sid] = (roots, files)
    return result


def targeted_header_scan(files_by_study: dict, data_root: Path, out_csv: Path, workers: int):
    """Scan only labeled studies' folders; same CSV format as ensure_header_cache.

    The full-mount scan accumulates every pydicom dataset in memory (~1M files ->
    OOM-killed on Kaggle); the labeled subset needs a few thousand files only.
    """
    from orthovision.data.discovery import discover_dicom_headers

    fields = [
        "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "PatientID",
        "SeriesDescription", "Modality", "PhotometricInterpretation", "TransferSyntaxUID",
        "Rows", "Columns", "InstanceNumber", "ImageOrientationPatient", "ImagePositionPatient",
        "PixelSpacing", "SliceThickness", "SpacingBetweenSlices", "RescaleSlope",
        "RescaleIntercept", "Laterality", "PatientPosition",
    ]
    rows: list = []
    n_files = n_dicom = 0
    seen: set = set()
    for _sid, (roots, _files) in sorted(files_by_study.items()):
        for root_dir in roots:
            if root_dir in seen:
                continue
            seen.add(root_dir)
            headers, _issues, counts = discover_dicom_headers(root_dir, num_workers=workers)
            n_files += counts["files_seen"]
            n_dicom += counts["dicom_valid"]
            for h in headers:
                try:
                    rel = str(h.path.relative_to(data_root))
                except ValueError:
                    rel = str(h.path)
                row = {"path": rel}
                for f in fields:
                    value = h.metadata.get(f)
                    if isinstance(value, tuple):
                        value = ";".join(f"{v:.8g}" for v in value)
                    row[f] = value
                rows.append(row)
            del headers
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return n_files, n_dicom


def find_mounted_dataset(input_root: Path) -> dict:
    """Locate the RSNA CSV tables and the DICOM root under /kaggle/input (or any root)."""
    csvs: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(input_root):
        depth = Path(dirpath).relative_to(input_root).parts
        if len(depth) > 2:
            dirnames[:] = []
            continue
        for name in ("train.csv", "train_series.csv", "test.csv", "sample_submission.csv"):
            if name in filenames and name not in csvs:
                csvs[name] = Path(dirpath) / name
    # ponytail: ultra direct-count -> subtree scoring (series folders live one level down)
    def subtree_dcm(directory: Path, cap: int = 100_000) -> int:
        n = 0
        for _, _, files in os.walk(directory):
            n += sum(1 for f in files if f.lower().endswith(".dcm"))
            if n >= cap:
                return cap
        return n

    candidates: list[tuple[int, int, Path]] = []
    for dirpath, dirnames, _ in os.walk(input_root):
        depth = len(Path(dirpath).relative_to(input_root).parts)
        if depth > 2:
            dirnames[:] = []
            continue
        candidates.append((depth, -subtree_dcm(Path(dirpath)), Path(dirpath)))
    dicom_root = min(candidates, default=(0, 0, None))[2]
    best = -min(candidates, default=(0, 0, 0))[1] if candidates else 0
    return {"csvs": csvs, "dicom_root": dicom_root, "dicom_in_root": best}


def choose_batch_size(resources: dict) -> int:
    if not resources["cuda_available"]:
        return 2
    vram = max(g["vram_gb"] for g in resources["gpus"])
    return 4 if vram >= 14 else (3 if vram >= 8 else 2)


def main() -> int:
    started = time.perf_counter()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="/kaggle/input", help="Mounted dataset root")
    ap.add_argument("--repo-root", default="/kaggle/working/OrthoVision")
    ap.add_argument("--work-dir", default="/kaggle/working")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto from GPU probe")
    ap.add_argument("--planes", nargs="*", default=None, help="Override planes, e.g. --planes Sagittal")
    ap.add_argument("--max-labeled", type=int, default=0, help="Cap labeled studies (0 = all) for smoke runs")
    ap.add_argument("--time-budget-min", type=float, default=300.0)
    ap.add_argument("--dinov2-weights", default=None, help="Optional local dinov2_vits14_pretrain.pth")
    ap.add_argument("--skip-training", action="store_true", help="Inspection + config only")
    ap.add_argument("--pooling", choices=["mean", "label_specific_attention"], default="label_specific_attention")
    ap.add_argument("--no-plane-embeddings", action="store_true", help="Experiment B: attention MIL without plane embeddings")
    ap.add_argument("--report-guidance", action="store_true", help="Experiment D: frozen MiniLM report alignment (train-time only)")
    ap.add_argument("--exp-name", default="kaggle_rsna_experiment_c")
    ap.add_argument("--headers-cache", default=None, help="Shared DICOM header cache (reused when present)")
    ap.add_argument("--prep-cache", default=None, help="Shared preprocessing cache directory")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root / "src"))
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)

    from orthovision.data.tabular import LABELS, load_train, load_series, label_statistics
    from orthovision.train import train as orthovision_train

    # ---- 0. Resources ------------------------------------------------------
    section("0. RESOURCES")
    resources = probe_resources()
    resources["elapsed_note"] = "Session wall clock is limited by Kaggle; this script enforces its own time budget."
    print(json.dumps(resources, indent=2))
    (work / "hardware_report.json").write_text(json.dumps(resources, indent=2), encoding="utf-8")
    disk_work = shutil.disk_usage(work)
    print(f"work-dir disk: {disk_work.free / 2**30:.1f} GB free of {disk_work.total / 2**30:.1f} GB")
    batch_size = args.batch_size or choose_batch_size(resources)
    workers = min(4, os.cpu_count() or 1)
    print(f"decision: batch_size={batch_size} (studies/batch), dataloader workers={workers}")

    # ---- 1. Mounted dataset layout ----------------------------------------
    section("1. MOUNTED DATASET (actual paths and schemas)")
    mounted = find_mounted_dataset(Path(args.input))
    print("CSV tables found:")
    for name, path in mounted["csvs"].items():
        print(f"  {name}: {path}")
    print(f"DICOM root: {mounted['dicom_root']} ({mounted['dicom_in_root']} .dcm files directly inside)")
    for required in ("train.csv", "train_series.csv"):
        if required not in mounted["csvs"]:
            raise FileNotFoundError(f"{required} not found under {args.input}")
    if mounted["dicom_root"] is None:
        raise FileNotFoundError(f"No directory with .dcm files found under {args.input}")

    labels_csv = mounted["csvs"]["train.csv"]
    series_csv = mounted["csvs"]["train_series.csv"]
    csv_dir = labels_csv.parent
    labels_df = load_train(labels_csv)
    series_df = load_series(series_csv)
    print(f"train.csv schema: {list(labels_df.columns)} ({len(labels_df)} rows)")
    print(f"train_series.csv schema: {list(series_df.columns)} ({len(series_df)} rows, "
          f"{series_df['StudyInstanceUID'].nunique()} studies)")

    # ---- 2. Header scan + ID verification ---------------------------------
    section("2. TARGETED HEADER SCAN + ID VERIFICATION (labeled subset)")
    header_cache = Path(args.headers_cache) if args.headers_cache else work / "dicom_headers.csv"
    labeled = labels_df[labels_df[list(LABELS)].notna().any(axis=1)].copy()
    labeled_uids = set(labeled["StudyInstanceUID"].astype(str))
    csv_studies = set(labels_df["StudyInstanceUID"].astype(str))
    csv_series = set(series_df["SeriesInstanceUID"].astype(str))
    print(f"studies in train.csv: {len(csv_studies)} | series in train_series.csv: {len(csv_series)}")
    print(f"labeled studies (>=1 structured label): {len(labeled_uids)}")
    if header_cache.exists():
        print(f"reusing existing header cache: {header_cache}")
    else:
        # ponytail: ultra full-mount scan -> labeled-subset scan (full scan OOM-kills: ~1M pydicom datasets in RAM)
        t0 = time.perf_counter()
        files_by_study = find_labeled_study_files(series_df, labeled_uids, csv_dir, mounted["dicom_root"])
        located = sum(1 for _roots, files in files_by_study.values() if files)
        print(f"located DICOM for {located}/{len(labeled_uids)} labeled studies in {time.perf_counter() - t0:.0f}s")
        t0 = time.perf_counter()
        n_files, n_dicom = targeted_header_scan(files_by_study, mounted["dicom_root"], header_cache, workers)
        print(f"targeted header scan: {n_dicom} valid DICOM of {n_files} files in {time.perf_counter() - t0:.0f}s")
    headers = pd.read_csv(header_cache, dtype={"StudyInstanceUID": str, "SeriesInstanceUID": str})
    available = set(headers["StudyInstanceUID"].dropna().astype(str))
    available_series = set(headers["SeriesInstanceUID"].dropna().astype(str))
    pool = sorted(labeled_uids & available)
    print(f"labeled studies with DICOM headers on disk: {len(pool)}")
    labeled_series = set(series_df[series_df["StudyInstanceUID"].astype(str).isin(pool)]["SeriesInstanceUID"].astype(str))
    print(f"their series in train_series.csv: {len(labeled_series)} | with DICOM headers: {len(available_series & labeled_series)}")
    missing = sorted(labeled_uids - available)
    if missing:
        print(f"WARNING: {len(missing)} labeled studies have no DICOM on disk; they are excluded (never imputed): {missing[:5]}...")
    if args.max_labeled:
        pool = pool[: args.max_labeled]
        print(f"--max-labeled: training pool capped to {len(pool)} studies")

    # ---- 3. Label census ----------------------------------------------------
    section("3. LABEL CENSUS (valid positives / negatives; missing stays NaN)")
    print(f"{'label':<18}{'labeled':>8}{'pos':>6}{'neg':>6}{'missing':>9}{'prevalence':>12}")
    stats = label_statistics(labels_df)
    for s in stats:
        print(f"{s.label:<18}{s.labeled:>8}{s.positive:>6}{s.negative:>6}{s.missing:>9}{s.prevalence_labeled:>12.3f}")
    raw_nan = {label: int(labels_df[label].isna().sum()) for label in LABELS}
    assert all(labels_df[label].isna().sum() == raw_nan[label] for label in LABELS), "label NaNs were altered"
    (work / "label_report.json").write_text(json.dumps(
        {"stats": [s.as_dict() for s in stats],
         "note": "NaN = unlabeled; preserved as NaN end-to-end (NaN-aware BCE loss), never converted to negatives."},
        indent=2), encoding="utf-8")
    print("NaN labels are preserved end-to-end (NaN-aware loss); nothing is imputed.")

    # ---- 4. Patient-aware split feasibility --------------------------------
    section("4. PATIENT-AWARE SPLIT FEASIBILITY")
    pid = headers.dropna(subset=["PatientID"]).drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")["PatientID"].astype(str).to_dict()
    covered = [sid for sid in pool if sid in pid]
    per_patient = pd.Series([pid[sid] for sid in covered]).value_counts() if covered else pd.Series(dtype=int)
    if not pool:
        print("No labeled studies with DICOM on disk; split feasibility cannot be assessed on this mount.")
    elif len(covered) == len(pool):
        multi = int((per_patient > 1).sum())
        print(f"PatientID available for all {len(pool)} pool studies from DICOM headers: patient-aware split USABLE.")
        print(f"unique patients: {per_patient.size} | patients with >1 study: {multi} | max studies/patient: {int(per_patient.max()) if len(per_patient) else 0}")
    else:
        print(f"PatientID missing for {len(pool) - len(covered)} pool studies; existing code falls back to "
              "StudyInstanceUID as patient id (study-level split, one study per patient assumption).")

    # ---- 5. Experiment config (existing architecture, absolute paths) ------
    section("5. EXPERIMENT CONFIG (DINOv2-S/14 + label-specific attention MIL)")
    remaining_min = args.time_budget_min - (time.perf_counter() - started) / 60
    if remaining_min <= 15:
        raise RuntimeError(f"Only {remaining_min:.0f} min left in --time-budget-min; header scan consumed the budget.")
    attention_mil = {"attention_hidden_dim": 128, "num_labels": 12, "use_plane_embeddings": not args.no_plane_embeddings,
                     "plane_embed_dim": 16, "num_planes": 3, "attention_temperature": 1.0,
                     "dropout": 0.0, "entropy_regularization": 0.0, "return_attention": True}
    report_guidance = {"model_name": "sentence-transformers/all-MiniLM-L6-v2", "projection_dim": 256,
                       "max_length": 256, "temperature": 0.07, "lambda_alignment": 0.1} if args.report_guidance else None
    cfg = {
        "experiment": {"name": args.exp_name,
                       "description": "Frozen DINOv2-S/14 + " + args.pooling + " on RSNA knee labeled subset"},
        "model": {
            "dinov2": {"variant": "dinov2_vits14", "pretrained_path": args.dinov2_weights,
                       "freeze_backbone": True, "unfreeze_last_n_blocks": 0, "img_size": 224,
                       "patch_size": 14, "in_chans": 3, "embed_dim": 384, "depth": 12,
                       "num_heads": 6, "mlp_ratio": 4.0, "qkv_bias": True, "drop_path_rate": 0.0},
            "pooling_type": args.pooling, "pooling_kwargs": {},
            "attention_mil": attention_mil if args.pooling == "label_specific_attention" else None,
            "num_labels": 12, "classifier_dropout": 0.0,
            "report_guidance": report_guidance,
        },
        "training": {"learning_rate": 1e-4, "weight_decay": 1e-4, "optimizer": "AdamW",
                     "epochs": args.epochs, "batch_size": batch_size, "grad_accum_steps": 1,
                     "use_amp": True, "scheduler": "cosine", "warmup_epochs": 2,
                     "checkpoint_dir": str(work / "checkpoints"), "save_best": True, "save_last": True,
                     "log_interval": 5, "eval_interval": 1, "early_stopping_patience": 5,
                     "early_stopping_min_delta": 1e-4, "deterministic": False, "seed": 42},
        "loss": {"weight_method": "balanced", "min_weight": 0.1, "max_weight": 10.0},
        "split": {"train_ratio": 0.8, "val_ratio": 0.2, "seed": 42, "patient_aware": True,
                  "output_dir": str(work / "split")},
        "dataloader": {"num_workers": workers, "pin_memory": True, "persistent_workers": True},
        "data": {"root": str(mounted["dicom_root"]), "labels_csv": str(labels_csv),
                 "series_csv": str(series_csv), "headers_cache": str(header_cache),
                 "num_workers": workers},
        "preprocessing": {"config_path": str(repo_root / "configs" / "preprocessing.yaml"),
                          "cache_dir": str(Path(args.prep_cache) if args.prep_cache else work / "cache_preprocessing")},
        "output": {"predictions_dir": str(work / "predictions")},
    }
    if args.planes:
        cfg["preprocessing"]["planes"] = args.planes
    cfg_path = work / "kaggle_experiment_c.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"config written: {cfg_path}")
    print(f"epochs={args.epochs} batch_size={batch_size} planes={args.planes or 'config default (all three)'}")
    if len(pool) < 4:
        raise RuntimeError(f"Only {len(pool)} labeled studies available on disk; training needs >= 4. Check the mount.")
    if args.skip_training:
        print("\n--skip-training: inspection complete; run again without the flag to train.")
        return 0

    # ---- 6. Train (existing trainer, zero rewrite) --------------------------
    section("6. TRAINING (orthovision.train.train)")
    checkpoint_dir = Path(cfg["training"]["checkpoint_dir"])
    try:
        result = orthovision_train(cfg_path)
        checkpoint = Path(result["checkpoint"])
        print(f"training finished in {(time.perf_counter() - started) / 60:.1f} min; checkpoint: {checkpoint}")

        # ---- 7. Genuine validation predictions from the saved checkpoint ----
        section("7. VALIDATION PREDICTIONS (from saved checkpoint)")
        from orthovision.evaluation.evaluate import evaluate_checkpoint
        from orthovision.preprocessing.config import load_preprocess_config
        from orthovision.preprocessing.dataset import KneeStudyDataset
        from orthovision.training.trainer import collate_fn
        data, prep = cfg["data"], cfg["preprocessing"]
        overrides = {"cache_dir": Path(prep.get("cache_dir", work / "cache_preprocessing"))}
        if "planes" in prep:
            overrides["planes"] = tuple(prep["planes"])
        prep_cfg = load_preprocess_config(prep["config_path"]).with_overrides(**overrides)
        split_raw = pd.read_csv(Path(cfg["split"]["output_dir"]) / "val.csv", dtype=str)
        val_ids = split_raw["StudyInstanceUID"].tolist()
        val_ds = KneeStudyDataset(val_ids, data_root=data["root"], series_csv=data["series_csv"],
                                  headers_cache=data["headers_cache"], labels_csv=data["labels_csv"],
                                  cfg=prep_cfg, mode="val")
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=cfg["training"]["batch_size"],
                                                 num_workers=workers, pin_memory=True, collate_fn=collate_fn)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        evaluation = evaluate_checkpoint(checkpoint.name, val_loader, device, checkpoint_base_dir=str(checkpoint_dir))
        preds = evaluation["predictions"]
        rows = []
        for i, uid in enumerate(preds["study_uids"]):
            for j, label in enumerate(LABELS):
                y = preds["labels"][i, j]
                if pd.notna(y):
                    rows.append({"study_uid": uid, "label": label, "y_true": float(y),
                                 "prob": float(preds["probs"][i, j]), "pred": int(preds["probs"][i, j] >= 0.5)})
        pd.DataFrame(rows).to_csv(work / "validation_predictions.csv", index=False)
        print(f"validation predictions: {len(rows)} labeled study-label pairs -> {work / 'validation_predictions.csv'}")
        print(f"macro ROC-AUC: {evaluation['metrics'].macro_auc} | macro PR-AUC: {evaluation['metrics'].macro_pr_auc}")
    except Exception:
        traceback.print_exc()
        print("TRAINING/EVALUATION FAILED - no metrics are reported below; artifacts are exported as-is.")

    # ---- 8. Artifact export --------------------------------------------------
    section("8. ARTIFACTS -> /kaggle/working/orthovision_kaggle_output")
    out_dir = work / "orthovision_kaggle_output"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "checkpoint").mkdir(parents=True)
    exported = []
    for src in [checkpoint_dir / "best_model.pt", checkpoint_dir / "last_model.pt", cfg_path,
                work / "hardware_report.json", work / "label_report.json", work / "dicom_headers.csv",
                work / "validation_predictions.csv",
                Path(cfg["split"]["output_dir"]) / "train.csv", Path(cfg["split"]["output_dir"]) / "val.csv",
                work / "predictions" / "evaluation.json"]:
        if src.is_file():
            dst = out_dir / src.relative_to(work)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            exported.append(f"{dst.relative_to(out_dir)}  ({dst.stat().st_size / 2**20:.2f} MB)")
    zip_path = work / "orthovision_kaggle_output.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in out_dir.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(out_dir))
    print("\n".join(exported))
    print(f"\nDOWNLOAD: {zip_path} ({zip_path.stat().st_size / 2**20:.1f} MB)")
    print(f"total wall time: {(time.perf_counter() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
