# Kaggle RSNA training — actual results

Run date: 2026-12-29 (UTC+05:30). Platform: Kaggle notebook kernel
[orthovision-rsna-training](https://www.kaggle.com/code/adityasrivastava45/orthovision-rsna-training),
2x Tesla T4 (14.6 GB), 31.3 GB RAM, 4 CPUs, torch 2.11.0+cu130, AMP enabled.
All numbers below are genuine outputs of the runs; nothing is simulated or imputed.

## Data and protocol

- RSNA Knee Abnormality Detection competition data (mounted on Kaggle).
- 4,407 studies in `train.csv`; **58 studies carry structured labels** (all 12 label columns filled).
  The other 4,349 studies were **never** treated as negatives — they are outside the training pool.
- Targeted DICOM header scan located **58/58 labeled studies** (46 s); the full-mount scan was
  deliberately skipped (it accumulates ~1M pydicom datasets in RAM and was OOM-killed in an
  earlier session — see `kaggle/rsna_training.py` docstring).
- Split: patient-aware, seed 42 → **46 train / 12 val studies**. PatientID was available for all
  58 studies from DICOM headers; all 58 patients have exactly 1 study, so the patient-aware
  grouping degenerates to study-level (the existing code handles and reports this). The split
  CSV hash is identical across all four runs (comparable experiments). Leakage check passed.
- Model: official pretrained Meta DINOv2 ViT-S/14 (frozen, downloaded from dl.fbaipublicfiles.com)
  + the existing pooling heads. 8 epochs configured; early stopping (patience 5) ended experiment C
  at epoch 6 — its best validation macro AUC occurred at epoch 0.
- Loss: NaN-aware balanced `BCEWithLogitsLoss`; missing labels masked, never imputed.

## Aggregate validation metrics (12 val studies, 144 labeled study-label pairs each)

| Experiment | Configuration | Macro ROC-AUC | Macro PR-AUC | Trainable params | Train wall time |
|---|---|---|---|---|---|
| **C** (priority) | multi-plane, label-specific attention MIL | **0.523** | 0.535 | 71,228 | 17.2 min |
| **B** | sagittal, attention MIL, no plane embeddings | **0.560** | 0.557 | 64,652 | 1.3 min |
| **A** | sagittal, mean pooling | **0.494** | 0.506 | 5,388 | 0.9 min |
| **D** | C + frozen MiniLM report-guided alignment | **0.524** | **0.561** | 268,348 | 1.6 min |

Wall times exclude the shared one-time setup (repo clone, DINOv2 download, targeted scan,
first-epoch DICOM decode); B/A/D reused the shared preprocessing cache.

## Per-label validation ROC-AUC

| Label | C | B | A | D |
|---|---|---|---|---|
| ACL | 0.571 | 0.600 | 0.457 | 0.486 |
| MCL | 0.100 | 0.550 | 0.700 | 0.550 |
| Medial Meniscus | 0.571 | 0.571 | 0.600 | 0.286 |
| Lateral Meniscus | 0.306 | 0.472 | 0.639 | 0.417 |
| Medial OA | 0.750 | 0.562 | 0.688 | 0.562 |
| Lateral OA | 0.778 | 0.741 | 0.519 | 0.259 |
| PF OA | 0.571 | 0.457 | 0.371 | 0.857 |
| Effusion | 0.444 | 0.407 | 0.333 | 0.630 |
| Synovitis | 0.571 | 0.657 | 0.400 | 0.800 |
| Baker's | 0.704 | 0.519 | 0.222 | 0.222 |
| Contusion | 0.344 | 0.406 | 0.438 | 0.656 |
| Fracture | 0.562 | 0.781 | 0.562 | 0.562 |

Per-label PR-AUC and the full training history (loss curves, LR schedule, per-epoch AUC)
are in `results/kaggle_rsna/<exp>/predictions/evaluation.json`.

Experiment C loss curve: train_loss 0.979 → 0.921, val_loss 1.023 → 0.992 over 6 epochs;
val_macro_auc 0.527 (epoch 0, best) → 0.520 (epoch 5).

## Local verification with the trained checkpoints

- `experiments/checkpoints/kaggle_rsna/<exp>/{best_model.pt,last_model.pt}` load and reconstruct
  via the existing `baseline_config_from_dict` + `DINOv2Baseline` path.
- Experiment D (174 MB, contains the MiniLM report encoder) reconstructs correctly for
  **MRI-only inference**: report-encoder weights are stripped automatically; reports are not
  required at inference (verified: probs (1,12) + attention (1,4,12) from random input).
- Real MRI-only inference executed on local study
  `1.2.826.0.1.3680043.8.498.10004873229099053869093324292195817260` (not in the labeled set):
  12 probabilities, attention explanations for all 12 labels with full provenance (plane,
  slice indices, physical positions, SOP UIDs, source paths), `predictions.png`,
  `attention_overview.png` and 12 explanation montages under
  `outputs/kaggle_rsna_inference/`.
- Streamlit demo (`streamlit run app.py`) serves and auto-detects the checkpoints.

## Honest limitations

- **The metrics are near chance (0.49–0.56 macro ROC-AUC).** With 46 training studies, a frozen
  backbone, and 12 validation studies, this run demonstrates the *pipeline*, not a clinically
  useful model. No claim of clinical validity or generalization is made.
- Per-label AUC on 12 studies has 1/12 ≈ 0.083 granularity and is extremely noisy; MCL at 0.100
  in experiment C is below chance — a small-sample/class-imbalance artifact (MCL has 9 positives
  among the 58 labeled studies), not evidence of anti-learning.
- The 58 labeled patients each contribute exactly one study; there is no within-patient
  repetition to test robustness.
- No external validation was performed; the RSNA test phase has no local labels.
- Missing labels remained masked end-to-end (NaN-aware loss); nothing was converted to negative.

## Artifacts

- Checkpoints: `experiments/checkpoints/kaggle_rsna/<exp>/` (local; not committed to git —
  85–174 MB binaries, experiment D exceeds GitHub's 100 MB file limit).
- Full run archives (checkpoints + config + evaluation + predictions + split):
  `outputs/kaggle_kernel_output3/run_{a,b,c,d}/orthovision_kaggle_output.zip`.
- Small reviewable artifacts (this directory): evaluation JSON, validation predictions,
  split CSVs, exact configs, hardware and label reports.

## Reproduce

See `kaggle/NOTEBOOK_STEPS.md` (kernel push/status/output commands) and
`kaggle/rsna_training.py` (entry point; flags for experiments A–D).