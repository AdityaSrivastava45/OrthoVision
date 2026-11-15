# OrthoVision: Final Project Report

## 1. Abstract

OrthoVision is a study-level knee MRI classification pipeline for twelve abnormalities. It combines 2.5D DICOM preprocessing, official pretrained DINOv2 ViT-S/14 features, masked study pooling, and label-specific attention. Experiment D additionally uses report text as training-time guidance. The available local MRI data has no overlap with labeled studies, so this report documents the implemented method and software checks; it makes no performance claim.

## 2. Problem Statement

The task is to estimate independent binary probabilities for ACL, MCL, medial meniscus, lateral meniscus, medial OA, lateral OA, PF OA, effusion, synovitis, Baker's cyst, contusion, and fracture from a knee MRI study. Radiology reports may guide training but are unavailable to the final MRI-only inference path.

## 3. Dataset

The repository contains RSNA-style `train.csv`, `train_series.csv`, `test.csv`, and DICOM data. The local header scan found five studies; 58 studies in `train.csv` have at least one structured label, but none of their UIDs match the local DICOM set. Missing labels are preserved as NaN and ignored by the classification loss. Splitting groups by DICOM PatientID when available for every selected study; otherwise StudyInstanceUID is the grouping key, which cannot prevent repeat-patient leakage.

## 4. Methodology

Experiments A–D are fixed ablations: sagittal mean pooling; sagittal label-specific attention; attention with configured available planes and plane embeddings; and C plus report-guided alignment. DICOM studies are processed into a variable number of instances and classified into twelve independent logits.

## 5. Preprocessing

The existing pipeline discovers DICOM studies and series by UID, orders slices using spatial geometry when available, chooses configured series per plane, samples evenly spread neighboring triplets, normalizes intensity, and resizes each three-channel 2.5D sample. Cache keys include preprocessing configuration, ordered SOP UIDs, source paths, and file metadata. A study missing one or more planes contributes only instances from its available configured planes; batch padding is masked.

## 6. Visual Encoder

All planes share official Meta DINOv2 ViT-S/14 (`dinov2_vits14`), pretrained and frozen by default. Its class-token representation is 384-dimensional. No generic torchvision ViT or random initialization is used for training.

## 7. MIL Architecture

The attention experiments reuse the existing shared attention projection and twelve learned label query vectors. Each label obtains an instance attention distribution and study representation, followed by its own binary classifier. Mean pooling remains the A baseline. Attention rankings are model evidence visualizations and are not guaranteed clinical localization.

## 8. Multi-plane Reasoning

The C/D input includes any sagittal, coronal, and axial series produced by the configured preprocessing selection. A learned plane embedding is added before shared attention scoring. Missing planes do not create placeholder images or independent backbones; padded instances are excluded by the mask.

## 9. Multimodal Training

Experiment D encodes available reports with frozen `sentence-transformers/all-MiniLM-L6-v2`. A trainable projection maps the MRI study representation and masked-mean report representation into a shared normalized space. Symmetric batch contrastive alignment is added to NaN-aware BCE using YAML `lambda_alignment`; empty reports skip alignment. Reports are not consumed by inference.

## 10. Explainability

MRI-only inference returns per-label probabilities and, for attention MIL, top-five attended instances with series UID, plane, center slice index, source paths, SOP UIDs, and attention weight. The CLI writes a probability bar chart, a per-label attention overview, and a slice montage for the highest-probability label. These outputs describe model evidence, not definitive pathology localization.

## 11. Experiments

Four YAML configurations define A–D with a fixed seed. Patient-aware train/validation splits are saved with checkpoints. Evaluation computes per-label and macro ROC-AUC and PR-AUC; single-class labels are undefined. Training/evaluation output records valid sample counts, parameter counts, and runtimes when an experiment can be run.

## 12. Results

No real experiment could be run: five local DICOM studies have zero UID overlap with labeled `train.csv` studies. ROC-AUC, PR-AUC, parameter count reports, and experiment runtimes are therefore not reported. The software smoke passed on one real local MRI/report pair with zero structured labels; it only checked forward, masked loss/backward, optimizer, checkpoint reload, MRI-only inference, and attention output. See `outputs/reports/FINAL_RESULTS.md` and `outputs/reports/final_results.csv`.

## 13. Limitations

- Labeled DICOM training and validation data are unavailable locally.
- Report availability differs between train and test; inference intentionally does not need a report.
- Attention is not validated clinical localization.
- DICOM acquisition, orientation, and pixel encoding vary; compressed transfer syntaxes may need optional handlers.
- Labels are sparse, missing, and imbalanced; small validation sets may make AUC undefined.
- Computation is substantial even with frozen DINOv2; current smoke ran on CPU and is not a timing benchmark.
- No external clinical validation has been performed.
- If PatientID is unavailable, StudyInstanceUID grouping cannot identify repeat studies from one patient.

## 14. Future Work

Mount the labeled competition DICOMs, run the four fixed experiments, inspect validation and attention outputs, select a model from measured comparisons, and perform external validation before clinical interpretation.

## 15. Conclusion

The end-to-end software path and reproducible experiment definitions are implemented and tested. Experiment C is designated the primary MRI-only architecture for the capstone based on the requested design; it is not an empirically selected best model. Labeled DICOM availability is the only blocker to measured experiments and a final trained checkpoint.
