# OrthoVision

OrthoVision predicts twelve knee MRI abnormalities at study level. Reports may guide training but are never required by MRI-only inference.

## Dataset and labels

The repository uses DICOM studies indexed by `StudyInstanceUID`, `train_series.csv` plane/sequence metadata, and `train.csv` reports and structured labels. Targets are ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, and Fracture. Missing targets remain NaN and are excluded from classification loss. Splits use DICOM `PatientID` when available for every selected study; otherwise `StudyInstanceUID` is used, which cannot detect repeat studies from one patient.

## Method

The existing DICOM pipeline groups by UIDs, orders slices using geometry where possible, selects configured series per plane, samples neighboring slices into 2.5D triplets, applies configured intensity normalization, and resizes images. Samples share official pretrained Meta DINOv2 ViT-S/14 (`dinov2_vits14`) and its 384-dimensional class-token embeddings. The backbone is frozen by default. Study pooling is mean pooling or the existing label-specific attention MIL (shared projection, twelve learned label queries, and twelve binary classifiers). Experiments C/D use learned plane embeddings for whatever planes exist; absent planes add no samples and padded instances are masked.

Experiment D adds frozen MiniLM report encoding and normalized symmetric contrastive alignment during training. Its weight is configured as `model.report_guidance.lambda_alignment`; missing reports skip alignment. The classification objective is NaN-aware `BCEWithLogitsLoss`; unlabeled targets do not contribute. Reports are present in the training table but are not required at test/inference. No report encoder runs in MRI-only inference. Attention/slice rankings are model evidence visualizations, not definitive clinical localization.

![OrthoVision architecture](docs/architecture.svg)

## Experiments and reproducibility

Install dependencies with `python -m pip install -r requirements.txt`. Fixed-seed configs define A (sagittal mean), B (sagittal attention), C (multi-plane attention), and D (C plus report guidance):

```powershell
python -m orthovision.train --config configs/experiment_a.yaml
python -m orthovision.train --config configs/experiment_b.yaml
python -m orthovision.train --config configs/experiment_c.yaml
python -m orthovision.train --config configs/experiment_d.yaml
pytest -q
python -m compileall -q src tests
```

Evaluation reports macro/per-label ROC-AUC and PR-AUC; a single-class validation label has undefined AUC. Parameter counts and runtimes are written when experiments run. Checkpoints include weights, model and training configuration, split, dataset paths, preprocessing/normalization settings, label names, and experiment metadata.

## Kaggle GPU training

The RSNA competition data is trained on Kaggle via a pushed kernel that runs experiments C, B, A and D sequentially on one GPU session, sharing the DICOM header scan and preprocessing cache. See [kaggle/NOTEBOOK_STEPS.md](kaggle/NOTEBOOK_STEPS.md) for the kernel URL, artifact layout, and local integration steps.

## MRI-only inference and explainability

```powershell
python -m orthovision.infer --checkpoint experiments/checkpoints/kaggle_rsna/experiment_c/best_model.pt --study-ids <StudyInstanceUID> --data-root data/raw --series-csv data/raw/train_series.csv --headers-cache outputs/reports/dicom_headers.csv
```

Inference defaults to `data/raw/test_series.csv`; pass `--series-csv` to override. It prints an `Abnormality | Probability` table, writes JSON probabilities and attention provenance, and creates `predictions.png`, `attention_overview.png`, and a highest-probability-label slice montage under `outputs/reports/visualizations/<StudyInstanceUID>/` when attention MIL is enabled.

## Local demo (viva)

```powershell
streamlit run app.py
```

Select a local DICOM study or upload a study ZIP, point at a trained checkpoint (the app scans `experiments/checkpoints/**/*.pt`, e.g. `experiments/checkpoints/experiment_c/best_model.pt`), and run MRI-only inference. The app reuses `orthovision.infer` unchanged and displays all twelve abnormality probabilities, the architecture/checkpoint identity, and per-abnormality top-attended instances with plane, slice, and provenance metadata. Attention is shown as model evidence visualization, not definitive clinical localization. No predictions are fabricated when no checkpoint is available.

## Results and limitations

**Trained on the real RSNA labeled data (Kaggle GPU, 2026-12-29):** all four experiments A–D ran on the 58 structured-label studies (46 train / 12 val, patient-aware split, missing labels masked — never negatives). Genuine validation macro ROC-AUC: **C 0.523 · B 0.560 · A 0.494 · D 0.524** — near-chance, as expected from 46 training studies with a frozen backbone; this demonstrates the pipeline end-to-end, not a clinically useful model. Full tables, per-label metrics, loss curves, and limitations: [results/kaggle_rsna/RESULTS.md](results/kaggle_rsna/RESULTS.md). Trained checkpoints live in `experiments/checkpoints/kaggle_rsna/<exp>/` (local; too large for git) and in the run archives under `outputs/kaggle_kernel_output3/`.

Earlier EDA-only results remain in [outputs/reports/FINAL_RESULTS.md](outputs/reports/FINAL_RESULTS.md); see also the [architecture diagram](docs/architecture.svg) and the [project report](docs/FINAL_PROJECT_REPORT.md). DICOM acquisition/encoding varies, labels are sparse and imbalanced, attention is not clinical localization, and external validation has not been performed.
