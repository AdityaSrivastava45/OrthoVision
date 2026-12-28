# OrthoVision on Kaggle — training via the pushed kernel

Training runs on Kaggle GPU infrastructure through a **pushed kernel** (no manual
notebook creation needed):
**https://www.kaggle.com/code/adityasrivastava45/orthovision-rsna-training**

The kernel attaches the RSNA Knee Abnormality Detection competition data, clones this
repo, and runs `kaggle/rsna_training.py` four times sequentially in one session,
sharing the DICOM header scan and preprocessing cache (in `/kaggle/tmp`):

| Run | Experiment | Configuration |
|---|---|---|
| `run_c` | **C** (priority) | multi-plane, label-specific attention MIL |
| `run_b` | **B** | sagittal, attention MIL, no plane embeddings |
| `run_a` | **A** | sagittal, mean pooling |
| `run_d` | **D** | C + frozen MiniLM report-guided alignment (train-time only) |

Each run writes `/kaggle/working/run_<exp>/orthovision_kaggle_output.zip` containing
best/last checkpoints, the exact config, evaluation JSON (macro/per-label ROC-AUC &
PR-AUC + history), validation predictions CSV, split CSVs, and hardware/label reports.

## Re-run or extend

From this repo root (requires `kaggle auth login` once):

```powershell
kaggle kernels push -p kaggle/kernel          # upload current code + notebook
kaggle kernels status adityasrivastava45/orthovision-rsna-training
kaggle kernels output adityasrivastava45/orthovision-rsna-training -p outputs/kaggle_kernel_output
```

Kernel settings live in `kaggle/kernel/kernel-metadata.json` (T4 GPU, internet ON —
required for the DINOv2 hub download — competition source attached).

## What the training script guarantees

- Only studies with structured labels **and** DICOM on disk are trained on (58 labeled
  studies exist in the table; missing labels stay NaN and are masked by the
  NaN-aware loss — never converted to negatives).
- Patient-aware split when DICOM PatientID covers the pool (it does for RSNA);
  leakage check runs automatically.
- Frozen DINOv2-S/14 backbone; reports are train-time privileged for experiment D
  only and are never required at inference.
- No metrics are written unless training and evaluation genuinely completed.

## Local use of the artifacts

```powershell
# copy best_model.pt into the repo's checkpoint tree, then:
streamlit run app.py                          # point the app at the checkpoint
python -m orthovision.infer --checkpoint experiments/checkpoints/kaggle_rsna/best_model.pt \
    --study-ids <StudyInstanceUID> --data-root data/raw \
    --series-csv data/raw/train_series.csv --headers-cache outputs/reports/dicom_headers.csv
```

The `--data-root/--series-csv/--headers-cache` overrides exist because the checkpoint
records the Kaggle mount paths from training time.