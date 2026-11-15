# OrthoVision on Kaggle — exact notebook steps

Trains the **existing** OrthoVision architecture (frozen DINOv2-S/14 + label-specific
attention MIL = experiment C) on the RSNA Knee Abnormality Detection dataset mounted
as a notebook input. Nothing in the ML code is rewritten; `kaggle/rsna_training.py`
locates the mount, verifies the data contract, and calls `orthovision.train.train`.

## 1. Create the notebook

1. kaggle.com → **Create → New Notebook**.
2. **Settings → Accelerator**: GPU T4 x2 *or* P100.
3. **Settings → Internet**: **ON** (required: `torch.hub` clones the DINOv2 repo from
   GitHub on first model build; weights download from dl.fbaipublicfiles.com).
4. **Add Input → Datasets**: search and add *RSNA Knee Abnormality Detection* (your
   dataset). It mounts under `/kaggle/input/<dataset-slug>/`.

## 2. Get the OrthoVision repo into the notebook

Either (a) upload the repo as a second Kaggle dataset and unzip it in cell 1, or
(b) push to GitHub and clone:

```python
!git clone https://github.com/<you>/OrthoVision.git /kaggle/working/OrthoVision
```

## 3. Install the repo (cell 2)

```python
!cd /kaggle/working/OrthoVision && pip install -e . -q
```

torch/torchvision/pandas/pydicom are preinstalled on Kaggle; `pip install -e .` keeps
the satisfied versions.

## 4. Run the training entry point (cell 3)

```python
!python /kaggle/working/OrthoVision/kaggle/rsna_training.py \
    --input /kaggle/input \
    --repo-root /kaggle/working/OrthoVision \
    --work-dir /kaggle/working \
    --time-budget-min 480
```

The script prints eight sections: resources → mounted layout → ID verification →
label census → split feasibility → experiment config → training → artifact export.
Only **studies that actually have structured labels and DICOM files on disk** are
trained on (the table has 58 labeled of 4,407 studies); missing labels stay NaN and
are never converted to negatives.

Useful flags:

| Flag | Effect |
|---|---|
| `--epochs 12` | longer run (default 8, early-stopping patience 5) |
| `--planes Sagittal` | 1/3 of the instances per study if time is short |
| `--max-labeled 20` | smoke train on a capped subset |
| `--dinov2-weights /kaggle/input/<weights>/dinov2_vits14_pretrain.pth` | offline weights (Internet can stay ON; hub repo still cloned) |
| `--skip-training` | inspection + config only |

## 5. Export artifacts

At the end the script writes `/kaggle/working/orthovision_kaggle_output.zip`
(shown in the notebook **Output** tab → download). It contains:

- `checkpoint/best_model.pt`, `checkpoint/last_model.pt` (weights + model/training
  config + preprocessing metadata, loadable by the local demo and `orthovision.infer`)
- `kaggle_experiment_c.yaml` (exact configuration used)
- `validation_predictions.csv` (per labeled study-label pair: y_true, prob, pred —
  genuine numbers evaluated from the saved checkpoint)
- `predictions/evaluation.json` (macro/per-label ROC-AUC and PR-AUC, training history)
- `split/train.csv`, `split/val.csv` (patient-aware split actually used)
- `dicom_headers.csv`, `label_report.json`, `hardware_report.json`

## 6. Use the checkpoint in the local demo

Copy `best_model.pt` anywhere locally (e.g.
`OrthoVision/experiments/checkpoints/kaggle_experiment_c/best_model.pt`), then:

```powershell
streamlit run app.py
```

point "Checkpoint file path" at it (or upload it in the app), select one of the five
local studies, and run MRI-only inference. The app reads architecture/attention
settings from the checkpoint itself, so a Kaggle-trained checkpoint works unchanged.

## Honest limitations

- **58 labeled studies total** → an 80/20 patient-aware split gives ~46 train / ~12
  val studies. Metrics are real but from a tiny labeled subset; per-label AUC is
  undefined wherever a split side has only one class.
- The remaining ~4,349 studies have **no structured labels** in this table; they are
  neither trainable targets nor negatives here.
- First run cost: full-mount header scan (~700k files, a few minutes) + DINOv2 hub
  download. The header cache is written to `/kaggle/working` and reused on re-runs.
