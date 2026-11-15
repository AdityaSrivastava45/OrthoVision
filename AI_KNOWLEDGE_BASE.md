# OrthoVision AI Knowledge Base

Repository reverse-engineering guide prepared 2026-10-03. This document describes the current files and code paths, not an intended future product. Statements based on `docs/` or checked-in reports are identified as documented findings; they are not represented as a fresh full-corpus validation.

## 1. Project Overview

OrthoVision is a Python research codebase for knee MRI data inspection and multi-abnormality classification. The motivating question in `README.md` is whether radiology reports can act as privileged information during training while inference remains MRI-only. The code includes DICOM discovery/QA, a deterministic 2.5D preprocessing path, DINOv2-based multiple-instance models, and training/evaluation primitives.

- **Problem/users:** research developers working with RSNA knee MRI data; no end-user application is present.
- **Architecture:** offline local Python package and scripts; DICOM/CSV inputs → metadata catalog or preprocessing → tensors → PyTorch model/training utilities.
- **Maturity:** research prototype. Stage-1/2 pipeline has substantial synthetic tests; model/training components exist, but no end-to-end runnable training command or evidence of validated clinical performance is included.
- **Limitations:** report-to-image learning is not implemented; multi-frame DICOM expansion is absent; cohort labels are sparse; full-corpus behavior is not guaranteed by the checked-in subset reports. No web app, API service, database, deployment, or clinical viewer exists.
- **Repository/doc drift:** README still says “milestone 1 only,” “no neural networks,” and describes an empty initial project/data directory. Current tree contradicts these claims. Trust implementations/configs for current capabilities; use README mainly for intended research framing and setup conventions.

## 2. High Level Architecture

```text
Local CSV + DICOM files
       │
       ├─ DICOM inspection CLI ── header scan (pydicom) ── UID grouping
       │                                                ├─ spatial order/plane/QC
       │                                                └─ manifest + mosaics
       │
       └─ preprocessing dataset ── header CSV + series CSV
             └─ geometry/order → select one series/plane → decode pixels
                    → rescale/invert/normalize → sample adjacent slices
                    → letterbox 224×224 → provenance + optional NPZ cache
                                  │
                                  ▼
                   variable-length study tensors + labels
                                  │
                      DINOv2 → MIL pooling → 12 logits
                                  │
                     BCE training / AUC evaluation
```

- **Frontend/browser:** none. Jupyter notebooks are research/QA interfaces.
- **Backend/API/database/auth/storage/deployment/cloud/workers:** no service backend, persistence database, auth, cloud or deployment config. Local files are the storage system. Header discovery can use a Python thread pool; PyTorch DataLoader worker settings are in YAML but no orchestration command is provided.
- **External services:** none in core code. Pretrained weights may be loaded from a caller-provided local file; download behavior is absent.
- **Request flow:** not applicable. The equivalent offline flow starts from CLI/config or direct Python calls, scans/loads local files, groups on DICOM UIDs, transforms to in-memory models/tensors, then writes local reports/checkpoints when invoked.

## 3. Tech Stack

| Technology | Use / reason evident from code | Packaging status |
|---|---|---|
| Python ≥3.10 | package, CLI, scripts, notebooks | declared |
| NumPy | geometry, arrays, metrics | declared |
| pydicom | DICOM headers and pixel decode | declared |
| PyYAML | YAML configs | declared |
| pandas | CSV data and header tables/manifests | declared |
| matplotlib | DICOM mosaics and analysis | declared |
| PyTorch | preprocessing resize/dataset, DINOv2, training | **used but not declared in pyproject/requirements** |
| torchvision | ViT implementation in encoder | used, not declared |
| scikit-learn | ROC AUC and average precision | used, not declared |
| pytest/ipykernel | tests and notebooks | optional `dev` extra |
| pylibjpeg family | compressed DICOM handlers | optional `jpeg` extra |

No ORM, UI framework, state-management library, build frontend, container, CI, or cloud SDK. `setuptools` builds the installable `src`-layout package. The dependency declaration is incomplete for model/preprocessing-dataset installs; an environment may work due to manually installed packages, but this cannot be inferred from metadata.

## 4. Folder Structure

| Folder | Purpose and interactions |
|---|---|
| `src/orthovision/data/` | Stage-1 DICOM/tabular layer; discovery feeds catalog, spatial logic and validation; manifests/visualization consume catalog. |
| `src/orthovision/preprocessing/` | Header-cache ingestion and Stage-2 transforms; consumes data pixel decoder, emits study samples for `KneeStudyDataset`. |
| `src/orthovision/models/` | ViT encoder, pooling and 12-label classifier/MIL. |
| `src/orthovision/training/` | Study split, missing-label-aware loss, AUC metrics and training loop. |
| `src/orthovision/evaluation/` | checkpoint evaluation and inference helpers. |
| `src/orthovision/utils/` | reproducibility helpers; `__init__.py` also references missing experiment logger module (see debt). |
| `configs/` | inspection/preprocessing and model/training YAML examples. |
| `scripts/` | dataset audit/report generation and notebook source generators. |
| `notebooks/` | generated/executed EDA, preprocessing/model analysis, and manual study inspection. |
| `tests/` | synthetic DICOM fixtures and tests for catalog, preprocessing, models and training. |
| `docs/` | dataset findings and preprocessing design/limitations. |
| `data/raw/` | CSV tables and `train_series` DICOMs; `.gitignore` intends raw MRI not to be committed. Inspect local availability before assuming it exists elsewhere. |
| `outputs/reports/`, `outputs/cache/` | generated audits/header cache and preprocessing NPZs; ignored by git. |
| `experiments/` | intended checkpoints/predictions/logs in YAML; no directories/files currently present in the inspected tree. |

Generated `__pycache__`, `.pytest_cache`, egg-info, notebook outputs and DICOM instances are excluded from the code index. No `AGENTS.md` or Git repository metadata was found at the workspace root.

## 5. Complete File Index

### Package: `src/orthovision`

| File | Purpose, important symbols, connections |
|---|---|
| `__init__.py` | Public top-level exports: `KneeMRIDataset`, `DataConfig`, `load_data_config`; imports data layer. |
| `cli.py` | `main`, parser and `inspect`, `manifest`, `study-summary`, `visualize` commands; uses config/catalog/manifests/visualization. Only declared console entry point. |
| `data/__init__.py` | Public exports for catalog/config/models and tabular labels/loaders. |
| `data/config.py` | `DataConfig`, `find_project_root`, `load_data_config`; resolves paths relative to project root and parses inspection thresholds. |
| `data/models.py` | Dataclasses and literals for `Study`, `Series`, `SliceRecord`, spatial/plane/order audits, validation, issues, summaries and scan counts. Shared data contracts. |
| `data/tags.py` | Safe typed DICOM tag reads; missing/unparseable values return `None`. Used by discovery and pixel decode. |
| `data/logutil.py` | Configures namespaced `orthovision` stream/file logging. |
| `data/discovery.py` | `HeaderRecord`, `extract_header_fields`, `_read_header`, `iter_candidate_files`, `discover_dicom_headers`; recursive scan, tolerant DICOM detection, header-only reads, optional thread pool, UID/tag extraction and issue accounting. |
| `data/spatial.py` | `slice_normal`, `project_position`, `spatial_ready`, `order_slices`, plane hint/detection. Geometry wins; deterministic fallback order is audited. |
| `data/validate.py` | `validate_series`, `_positions`, `series_slice_spacing`; assigns VALID/WARNING/INVALID and messages from metadata/geometry. Does not decode all pixels. |
| `data/catalog.py` | `build_studies`, `summarize_study`, `KneeMRIDataset`; orchestrates scan→group by header Study/Series UID→order/plane/QC. Lazy scans on read methods. |
| `data/pixels.py` | `PixelPayload`, `PixelDecodeError`, `decode_dataset/path`, `display_preview`; raw and rescaled arrays separated; preview min-max/windowing is for display. |
| `data/manifest.py` | `series_rows`, `write_manifests`; emits series CSV/JSON, file issues CSV and scan summary JSON without pixels. |
| `data/visualize.py` | `_pick_indices`, `series_mosaic`, `visualize_study`; evenly samples ordered slices and saves PNG QA mosaics. |
| `data/tabular.py` | `LABELS`, schema-checked train/series/test/submission loaders, `label_statistics`, `cooccurrence_matrix`, `series_per_study`; preserves NaN labels. |
| `preprocessing/__init__.py` | Exports config, discovery, pipeline and selection entry points. |
| `preprocessing/config.py` | Frozen `PreprocessConfig`, fingerprint, YAML loader/overrides; central transform/ranking/QC/cache knobs. |
| `preprocessing/discovery.py` | `SeriesInfo`, header-table parsing/join with series CSV, geometry and plane derivation, UID grouping, `ensure_header_cache`; consumes Stage-1 scanner/cache. Existing cache file is trusted without freshness check. |
| `preprocessing/geometry.py` | `SliceRow`, `SeriesGeometry`, `build_geometry`, `order_slices`; projected LPS coordinate sort, spacing and duplicate metrics, fallbacks. |
| `preprocessing/selection.py` | `CandidateScore`, `SelectionReport`, scoring/ranking and per-plane selection; transparent weighted heuristic, not clinically validated. |
| `preprocessing/qc.py` | `QCIssue`, `SeriesQC`, `validate_series`, `enforce`, pixel-array check; blocking vs warning issues; permissive/strict behavior. |
| `preprocessing/intensity.py` | `prepare_slice`, `prepare_triplet`, normalization metadata; optional MONOCHROME1 inversion, percentile clip and percentile/z-score modes. |
| `preprocessing/sampling.py` | `TripletPlan`, deterministic location sampling and neighbor triplet construction (index or physical distance). |
| `preprocessing/resize.py` | aspect-preserving Torch bilinear/nearest letterbox resize; returns `ResizeMeta`, stacks three channels. |
| `preprocessing/cache.py` | config/SOP-keyed `SampleCache`, atomic NPZ writes and corruption fallback; cache key includes pipeline version/config/series/slices. |
| `preprocessing/logutil.py` | `log_cache_issue` warning helper. |
| `preprocessing/pipeline.py` | `SampleRecord`, `StudyResult`, `StudyPreprocessor`; coordinates series selection, QC, sampling, decode, transforms, provenance and cache. |
| `preprocessing/dataset.py` | `KneeStudyDataset`; PyTorch dataset over selected study IDs; transforms only in train mode; returns images, metadata, NaN-preserving labels and study UID. |
| `models/__init__.py` | Exports encoder/pooling/baseline/MIL components and attention sanity checks. |
| `models/dinov2_encoder.py` | `DINOv2Config`, checkpoint loader and `DINOv2Encoder`; currently builds only a torchvision ViT-S/14-shaped model and optionally loads local weights/freezes blocks. Despite DINOv2 name, architecture implementation is torchvision VisionTransformer, not upstream DINOv2 package. |
| `models/pooling.py` | `PoolingModule`, `MeanPooling`, `AttentionPooling`, `create_pooling_module`; mask-aware pooling over per-sample embeddings. |
| `models/attention_mil.py` | `AttentionMILConfig`, `LabelSpecificAttentionPooling`, `LabelSpecificClassifier`, factories and sanity checks; label-query attention and optional plane embeddings. |
| `models/baseline.py` | `BaselineConfig`, `DINOv2Baseline`, `create_baseline_model`; encodes `[B,N,3,H,W]`, pools, produces 12 logits; exposes embeddings, attention and inference helpers. |
| `training/__init__.py` | Public exports for loss, metrics, split, Trainer. |
| `training/split.py` | `SplitConfig`, `StudySplit`, split save/load, `get_patient_ids`, `create_study_split`, leakage check, training labels. Patient grouping only works if supplied labels CSV has PatientID; otherwise study UID is assumed unique patient. |
| `training/losses.py` | NaN-masked weighted BCE, balanced/effective-number positive weights and factory. |
| `training/metrics.py` | per-label ROC/PR AUC, macro metrics and logits-to-probability conversion; undefined/single-class labels produce NaN. |
| `training/trainer.py` | `TrainerConfig`, variable-N `collate_fn`, `Trainer`; optimizer, AMP, schedulers, evaluation, checkpointing and early stopping. Caller must set criterion before training. |
| `evaluation/__init__.py` | Exports model/checkpoint evaluation. |
| `evaluation/evaluate.py` | `evaluate_model`, `evaluate_checkpoint`, `run_inference`; expects collated batches with mask, labels and UIDs. Safe checkpoint path helper uses string-prefix containment (path-boundary robustness should be checked). |
| `utils/__init__.py` | Intended exports `ExperimentLogger`, `create_experiment_logger`, `set_seed`, `get_deterministic_config`; currently fails import because `utils/experiment.py` is missing. |
| `utils/reproducibility.py` | seed, deterministic mode, DataLoader worker seed/generator, system/GPU info. Imports Torch. |

### Root, configs, docs and support files

| File/pattern | Responsibilities |
|---|---|
| `README.md` | Project motivation, stale milestone status, setup and inspection CLI examples. Conflicts with current implementation/data. |
| `pyproject.toml` | setuptools src-layout metadata, Python floor, base/dev/jpeg dependencies, console script, pytest config. Missing ML dependencies used by source. |
| `requirements.txt` | Base inspection dependencies plus pytest/ipykernel; also omits Torch/torchvision/scikit-learn. |
| `.gitignore` | Excludes environments, generated caches/outputs, raw DICOM and `.env`; preserves `.gitkeep`. |
| `configs/data.yaml` | Root paths, worker/logging and geometry/QC thresholds. |
| `configs/preprocessing.yaml` | plane preferences/ranking, intensity, resize, sampling, neighbors, QC and cache. |
| `configs/baseline_dinov2.yaml` | Intended baseline/model/training/split/DataLoader hyperparameters; no checked-in loader/CLI wiring. |
| `configs/attention_mil.yaml` | Intended Stage-4 attention model/training configuration; likewise no loader/runner wiring. |
| `docs/DATASET_INTELLIGENCE.md` | Dated cohort/subset statistics, caveats and recommendations; findings are scoped and should not be treated as independently reproduced. |
| `docs/PREPROCESSING_PIPELINE.md` | Detailed Stage-2 design/API/config guide; includes historical test/definition-of-done claims that are not freshly run for this knowledge-base task. |
| `scripts/common.py` | Shared project-root/sys.path, report writing and summary helpers for audit scripts. |
| `scripts/scan_dicom_headers.py` | Scans configured local raw DICOM headers into CSV/issues report; prerequisite for several other audits. |
| `scripts/dataset_structure.py` | CSV/disk coverage and dataset structure report. |
| `scripts/label_analysis.py` | Label prevalence/co-occurrence report. |
| `scripts/dicom_analysis.py` | DICOM metadata and sampled pixel analysis. |
| `scripts/orientation_analysis.py` | Compares CSV anatomical plane with orientation-derived plane. |
| `scripts/slice_ordering_analysis.py` | Compares physical projection and InstanceNumber order. |
| `scripts/quality_audit.py` | Full available DICOM pixel decode/hash/quality report. |
| `scripts/build_eda_notebook.py` | Regenerates `notebooks/01_dataset_eda.ipynb`. |
| `scripts/build_2p5d_visualization_notebook.py` | Regenerates `notebooks/02_2p5d_visualization.ipynb`. |
| `scripts/build_03_baseline_analysis_notebook.py` | Regenerates `notebooks/03_baseline_analysis.ipynb`; notebook expects experiment artifacts that may not exist. |
| `notebooks/inspect_study.ipynb` | Manual DICOM order/plane study inspection. |
| `notebooks/01_dataset_eda.ipynb` | Dataset EDA generated by matching script. |
| `notebooks/02_2p5d_visualization.ipynb` | Stage-2 image/sample QA generated by matching script. |
| `notebooks/03_baseline_analysis.ipynb` | Experiment result analysis generated by matching script. |
| `tests/conftest.py` | Temporary-path `DataConfig` fixture. |
| `tests/synth_dicom.py` | Small synthetic MR DICOM writer; test data only. |
| `tests/__init__.py` | Package marker for test utilities/imports. |
| `tests/test_discovery_grouping.py` | DICOM detection, malformed-file handling, UID grouping. |
| `tests/test_spatial.py` | Stage-1 physical ordering, fallbacks, plane detection. |
| `tests/test_validation_pixels.py` | Validation, pixel rescaling, manifest behavior. |
| `tests/test_visualize.py` | Mosaic output smoke check. |
| `tests/test_tabular.py` | CSV schemas, labels and summary calculations. |
| `tests/test_preprocessing_geometry.py` | Stage-2 geometry/order/audit behavior. |
| `tests/test_preprocessing_selection.py` | Candidate ranking and deterministic tie-breaks. |
| `tests/test_preprocessing_intensity_sampling_resize.py` | Normalization, triplets and resize behavior. |
| `tests/test_preprocessing_pipeline.py` | Synthetic DICOM end-to-end, provenance, cache and dataset shape/labels. |
| `tests/test_models.py` | Encoder, pooling, baseline shapes/masks/trainable params. |
| `tests/test_training.py` | Loss, weights, AUC, split and collate behavior. |

## 6. Data Flow

1. **Inspect/catalog:** user runs CLI or `KneeMRIDataset.scan()` → config resolves `data/raw` → recursive candidate listing → header-only pydicom read → `StudyInstanceUID`/`SeriesInstanceUID` grouping → physical slice ordering and plane derivation → metadata validation → in-memory catalog and counts.
2. **Manifest/visualize:** CLI command → catalog lazy scan → CSV/JSON summaries or per-series image decode → preview scaling/windowing → local CSV/JSON/PNG output. Pixels are not in manifests.
3. **Preprocessing dataset setup:** caller supplies `study_ids`, DICOM root, `train_series.csv`, header-cache CSV and optional train labels CSV → cache table joined to series attributes → per-series geometry/info constructed.
4. **Study item:** select candidate series per configured plane → QC → deterministic centers across stack → three neighboring slices → pydicom decode and rescale → MONOCHROME1 inversion and percentile/z-score transform → letterbox and record metadata → optional series-keyed NPZ cache → torch tensor plus NaN-aware labels.
5. **Training:** caller builds DataLoaders with `collate_fn` → images padded to max N and mask marks valid samples → model encodes each image sample → mean/attention/label-specific MIL pooling → 12 logits → NaN-masked BCE → optimizer steps; validation computes per-label/macro AUC and checkpoints.
6. **Inference/evaluation:** caller supplies model/dataloader/checkpoint → sigmoid probabilities and optional 0.5 threshold decisions, metrics or prediction records. Final MRI-only constraint is a design statement; no report input is present in the model path.

## 7. Feature Breakdown

| Feature | Files / flow | Edge cases, limits and status |
|---|---|---|
| DICOM catalog & QA | `data/{discovery,models,spatial,validate,catalog}.py`; header-only reads → UID group/order/plane/QC. | Accepts files without preamble when forced read exposes SOP UID; bad files become issues. Multi-frame detected, not expanded. |
| Pixel decode/visualization | `data/pixels.py`, `data/visualize.py`; raw/rescaled/display arrays separated, mosaic saved per series. | Compressed syntax may need jpeg extra. Decode errors displayed for mosaic; preview is not training math. |
| Tabular dataset audit | `data/tabular.py`, audit scripts, reports/notebooks. | NaN means unlabeled, never negative. Reports describe local subset/full CSV scopes; reports are train-time only per research framing. |
| 2.5D preprocessing | `preprocessing/*.py`; selection → QC → triplets → normalization → letterbox → provenance/cache. | One series per configured plane; heuristic is not medically validated. Strict/permissive handling. No augmentation built in beyond callback. |
| Study torch dataset | `preprocessing/dataset.py`; returns all samples for one study, labels NaN when missing. | `discover_studies` requires valid header cache + matching series CSV; currently requires every requested study to exist in local discovered data. |
| Classification models | `models/{dinov2_encoder,pooling,attention_mil,baseline}.py`. | Only small ViT path implemented; random init if no pretrained weights. No report encoder/distillation/explainability product. |
| Training/evaluation | `training/*.py`, `evaluation/evaluate.py`. | Primitives exist, no command/config wiring. Only 58 labeled studies is reported in docs; test split has no local DICOM according to docs. |
| Analysis notebooks | scripts/build_* and notebooks. | Generated content can go stale; generator script is source for generated notebook. |

No application-level known bug tracker is present. Concrete technical issues are listed in §22; other clinical/model limitations remain unknown.

## 8. API Documentation

There are **no HTTP endpoints**. The only command-line API is `orthovision-data` (or `python -m orthovision.cli`):

| Command | Args | Effect/output | Errors |
|---|---|---|---|
| `inspect` | global `--config`, optional `--manifest` | scans, prints JSON counts; optionally writes manifests | CLI maps FileNotFoundError/KeyError to exit 2; other errors propagate |
| `manifest` | global `--config`, optional `--dest` | scan and write manifests | same limited top-level catches |
| `study-summary` | global config, required `--study UID` | prints one study summary JSON | unknown UID → exit 2 |
| `visualize` | global config, required study, optional dest/`--n-slices`/`--include-invalid` | saves PNG mosaics | unknown UID → exit 2; missing data root → exit 2 |

No authentication. Request/response schema, network validation and HTTP error behavior are not applicable. Python API contracts are described in §5/§6. CLI config option is global and should precede subcommand in standard argparse usage.

## 9. Database Documentation

No SQL, NoSQL, ORM or database migrations exist. The logical data entities are Python dataclasses, not persisted tables:

- **Study** keyed by `StudyInstanceUID` → list of series + extra file issues.
- **Series** keyed by `SeriesInstanceUID`, associated to study; modality/description/plane/QC and ordered slices.
- **SliceRecord** keyed by SOP UID when present (path fallback otherwise); path, instance number, transfer syntax, spatial tags, metadata and optional read error.
- **Train CSV row** keyed by study UID in intent; report + twelve labels, NaN indicates missing structured label.
- **Series CSV row** maps study UID and series UID with fluid sensitivity, fat suppression and plane.

Database indexes/constraints are **not applicable**. Dicts/groupby/sorted lists provide in-memory lookup; generated CSV/JSON/NPZ are files, not a database schema.

## 10. Business Logic

- **Grouping:** trust DICOM header UIDs, not filesystem naming.
- **Geometry:** normal is normalized IOP row × column in LPS; order by `IPP·normal`, requiring every slice to have consistent geometry. Fallback is InstanceNumber then SOP UID, with audit.
- **Plane:** dominant absolute normal component maps X→sagittal, Y→coronal, Z→axial, subject to alignment and separation thresholds; series description is hint only.
- **Selection:** hard plane eligibility then weighted components (fluid match, slice count, resolution, completeness, consistency); ties score↓, slices↓, UID↑. Heuristic, not clinical validation.
- **Intensity/sampling:** apply DICOM slope/intercept when tagged, preserve raw array separately; MONOCHROME1 handling; configurable percentile clipping/normalization; sample anatomical fractions and form previous/center/next triplets.
- **QC:** blocked empty/too-short/mixed-dimension conditions; warns on fallback geometry, duplicates, irregular spacing, modality/plane uncertainty. Permissive skips invalid samples/series; strict raises in pipeline.
- **Labels:** per-entry NaN masks loss; class weights computed from training label matrix (API caller is responsible for passing train-only labels).
- **Permissions/security:** no user permissions or roles. See §19.
- **Cache:** SHA-256 over pipeline version, config fingerprint, series UID and ordered SOP IDs; atomic temp replace; unreadable cache logs and recomputes.
- **Retry/rate limiting:** none. Discovery handles individual malformed headers; no network calls to retry.

## 11. Frontend Architecture

No app routing/pages/components/hooks/context/store/theme exists. Jupyter notebooks and matplotlib figures are offline research UI. Notebook builders under `scripts/build_*notebook.py` emit notebooks into `notebooks/`; update the builder when generated notebook source needs durable edits.

## 12. Backend Architecture

No server controllers, service/repository/ORM layer, middleware, dependency injection container, or runtime server config. Equivalent code boundaries are Python modules: CLI/config → catalog/preprocessor → data/model contracts → model/training helpers. Business logic is currently organized directly into functional modules and dataclasses.

## 13. Authentication

None. No login, registration, session/JWT, refresh token, protected route or role management exists. The package runs as the local process user. This is research software, not a multi-user deployed service.

## 14. Configuration

- `configs/data.yaml`: dataset/output/manifest/viz roots, worker count, logging and inspection thresholds.
- `configs/preprocessing.yaml`: mode, planes, selection weights/preferences, normalization, resize, sampling/neighbors, QC and NPZ cache.
- `configs/baseline_dinov2.yaml` and `configs/attention_mil.yaml`: model/training/split/DataLoader hyperparameter examples; code does not currently parse these into a full run.
- `load_data_config` resolves relative data paths against discovered project root. Preprocessing config uses current-working-directory relative default path and cache dir string; callers should pass explicit paths from non-root working directories.
- No env var loader, `.env` support (indeed `.env` ignored), feature flags, secret management or production runtime config. Pretrained weights are local path options.

## 15. External Integrations

Runtime libraries: pydicom, NumPy, pandas, PyYAML, matplotlib, Torch/torchvision and scikit-learn. Optional pylibjpeg decoders handle compressed transfer syntaxes. No email, payment, maps, AI API, webhook, cron, cloud storage or external service integration. DINOv2 weights are not automatically fetched; the encoder accepts a local checkpoint path. Reports are local generated artifacts.

## 16. State Management

No client/global application state or server-state cache. `KneeMRIDataset` holds an in-memory catalog after scan; `KneeStudyDataset` holds study metadata and an in-process result dict (`_results`, currently not used for retrieval) plus disk NPZ cache. Model/optimizer/history state lives in `Trainer`; checkpoints serialize model and optimizer/scheduler/scaler state. There are no optimistic updates or network synchronization.

## 17. Important Classes & Functions

- `KneeMRIDataset.scan/get_study`: canonical metadata catalog entry point.
- `discover_dicom_headers`: tolerant header scanner; can parallelize reads, outputs sorted headers/issues/counts.
- `order_slices` / `detect_plane`: canonical DICOM spatial logic and its audit.
- `decode_path` / `decode_dataset`: pixel decode boundary; downstream should choose raw vs rescaled deliberately.
- `discover_studies` / `ensure_header_cache`: preprocessing input bridge from headers and series CSV.
- `select_study_series`: chooses one candidate per plane using configurable score.
- `StudyPreprocessor.process_study/process_series`: end-to-end series processing and provenance.
- `KneeStudyDataset.__getitem__` / `collate_fn`: study-level tensor contract and variable-length padding/mask.
- `DINOv2Baseline.forward`: input `[B,N,3,H,W]`, output `[B,12]` logits; optional attention.
- `LabelSpecificAttentionPooling`: separate learned attention distribution and study embedding for each label.
- `weighted_bce_loss`: ignores NaN targets and averages valid label cells.
- `Trainer.train/evaluate`: optimization/validation/checkpoints; caller must configure criterion.
- `compute_auc_metrics`: per-label metrics robust to missing/single-class labels.
- `create_study_split`: deterministic seeded study or optional patient grouping; patient correctness depends on actual PatientID availability.

## 18. Error Handling

DICOM header scan isolates bad files into `FileIssue` and keeps scanning; tags return `None` rather than fabricated values. Pixel decoding raises `PixelDecodeError` with transfer-syntax guidance. Catalog validation stores messages. Preprocessing permissive mode logs and records skipped series/samples; strict mode raises QC/decoding errors. CLI catches only missing files and unknown-key errors. Training has no global recovery/retry framework; PyTorch errors generally propagate. Logging is standard Python namespaced logging; no telemetry or monitoring integration.

## 19. Security

No auth or network boundary exists. DICOM/report data can be sensitive; `.gitignore` excludes DICOM, raw data, outputs and `.env`, but ignore rules do not prevent a user from forcing those files into version control. Keep local data out of commits and generated logs/reports. Pretrained `.pt` load uses `weights_only=True`; safetensors optional branch uses its library. `evaluate_checkpoint` attempts directory confinement but string-prefix comparison can accept sibling paths sharing the base prefix; audit before exposing this to untrusted paths. No web CORS/CSRF/XSS/SQL injection concerns because there is no web/database layer. Input schema checks exist for tabular CSV; config validation is mostly type conversion rather than comprehensive range checking.

## 20. Performance

- Header scan reads `stop_before_pixels=True`, uses configurable thread pool, sorts resulting records for determinism.
- Pixel decode is on demand; preprocessing cache stores processed series as compressed NPZ keyed by input SOP list/config.
- Sampling bounds number of images per plane; preprocessing caches prevent repeated decode/transform.
- DataLoader and AMP knobs appear in YAML/TrainerConfig, but no runner wires them; `collate_fn` pads variable sample counts.
- No SQL indexing, web lazy loading, distributed training, async job queue or measured profiling report.
- Cache key does not hash DICOM file contents; replacing pixels under same SOP IDs with unchanged config can leave stale cache. Header cache has no source freshness validation. These are operational ceilings.

## 21. Testing

Pytest configured with `testpaths=tests`, `pythonpath=["src", "."]`, quiet mode. Tests use synthetic DICOMs and temporary directories; no clinical PHI is required. Coverage by area is enumerated in §5. Documentation reports 67 passing tests historically, but this task did not execute tests (no request to test/verify implementation). No coverage config/report is present. ML tests focus on shapes/components, not model quality, clinical validity, full training, GPU behavior, or report-privileged learning. Missing likely checks include config range/schema validation, stale header/cache invalidation, dataset full local split integration, and actual train/eval checkpoint round trip.

## 22. Current Technical Debt

1. **Broken utility package import:** `src/orthovision/utils/__init__.py` imports nonexistent `orthovision.utils.experiment`; any `import orthovision.utils` fails.
2. **Undeclared ML dependencies:** source imports Torch, torchvision and scikit-learn but package metadata/requirements omit them. Fresh installs cannot rely on model/training imports working.
3. **Stale README:** claims no preprocessing/models and empty data, inconsistent with current tree.
4. **No integrated training runner/config parser:** YAML configs are descriptive; manually assemble objects/loaders/loss or build runner.
5. **DINOv2 naming mismatch/limited implementation:** builds torchvision ViT-S/14, only one variant supported; default missing weights means random initialization despite config experiment descriptions suggesting pretrained DINOv2.
6. **Sparse labels and cohort split risks:** docs report 58 labeled studies and 4,349 all-NaN. Patient-aware split silently falls back to one-study-per-patient when PatientID absent from CSV, so leakage protection is unverified.
7. **Cache freshness:** preprocessing key uses SOP IDs/config, not source content/mtime; existing header cache is accepted indefinitely.
8. **NaN metric/loss implications:** all-missing batches return zero loss; metric validation on tiny labeled subsets may be undefined for many labels. Callers need checks before interpreting macro AUC.
9. **Checkpoint reconstruction is partial:** saved model config omits attention-MIL settings and checkpoint evaluation reconstruction only rebuilds DINOv2/pooling type/num_labels. Label-specific model checkpoint may not reconstruct equivalently.
10. **Hardcoded assumptions:** collate labels fixed at 12; model input path uses `.view` and expects compatible contiguous shapes; plane embedding fallback defaults unknown planes to sagittal index.
11. **Potential empty dataset handling:** evaluation concatenates lists of logits/labels; empty dataloader has no explicit result path.
12. **Security path check:** path containment uses string prefix rather than path-relative containment.
13. **Dependency/docs drift:** `docs/PREPROCESSING_PIPELINE.md` makes dated corpus and tests claims; validate data scope before treating them as current facts. `utils/__init__.py` references an absent experiment logger.

No future improvements are claimed as requirements; these are observed maintainability gaps or risks from code inspection.

## 23. Future Improvements (ranked)

| Rank | Change | Impact / complexity | Main files |
|---|---|---|---|
| 1 | Make package install/import coherent: either add missing utility module or remove stale exports; declare ML extras/dependencies appropriately. | High / Low | `utils/__init__.py`, `pyproject.toml`, `requirements.txt` |
| 2 | Add one minimal train/evaluate entry point that consumes existing YAML and filters unlabeled studies safely. | High / Medium | new `cli` module, `training/*`, configs |
| 3 | Update README to reflect present implementation, dependencies and local data caveats. | Medium / Low | `README.md` |
| 4 | Verify patient-level split using actual DICOM PatientID mapping; fail or loudly mark study-level fallback. | High / Medium | `training/split.py`, data cache bridge |
| 5 | Include source fingerprint/content metadata in cache validity; detect stale header cache. | Medium / Medium | `preprocessing/cache.py`, `preprocessing/discovery.py` |
| 6 | Preserve complete model config in checkpoints and add reconstruction for attention MIL. | Medium / Low | `training/trainer.py`, `evaluation/evaluate.py` |
| 7 | Validate model choice/pretrained weights and document torchvision-ViT vs DINOv2 checkpoint compatibility. | High / Medium | `models/dinov2_encoder.py`, YAML/docs |
| 8 | Decide multi-frame support and report-privileged learning approach after dataset validation. | Research-critical / High | `data/*`, preprocessing/model modules |

## 24. Development Workflow

From project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

For compressed DICOM only: `pip install -e ".[jpeg]"`. Model/preprocessing dataset use additionally requires compatible Torch/torchvision/scikit-learn packages, currently undeclared.

```powershell
python -m orthovision.cli --config configs/data.yaml inspect --manifest
python -m orthovision.cli --config configs/data.yaml study-summary --study STUDY_UID
python -m orthovision.cli --config configs/data.yaml visualize --study STUDY_UID --n-slices 7
python scripts/scan_dicom_headers.py --workers 4
python -m pytest tests/
```

Run `scan_dicom_headers.py` before Stage-1 audit scripts that consume `outputs/reports/dicom_headers.csv`. Notebook regeneration commands are `python scripts/build_eda_notebook.py`, `python scripts/build_2p5d_visualization_notebook.py`, and `python scripts/build_03_baseline_analysis_notebook.py`. No lint, build pipeline beyond setuptools, debugger config, CI, Docker, or deployment instructions are present. Raw DICOM data is read-only by convention and `.gitignore` excludes it.

## 25. AI Developer Guide

- Preserve the explicit separation between DICOM/header catalog (`data/`), derived model-ready samples (`preprocessing/`), model (`models/`) and training/eval (`training/`, `evaluation/`).
- Keep UIDs as identifiers; group by header UIDs. Do not infer anatomy from path names or SeriesDescription when geometry is available.
- Keep raw pixels, rescaled pixels, display previews and normalized model tensors distinct. Never use min-max display previews for model input.
- Preserve NaN labels as unknown. Never silently convert missing labels to negative or discard unlabeled study indices.
- Keep transformations configurable through `PreprocessConfig`; record provenance for any transformation/sampling decision. Raw DICOM is input-only.
- Put geometric/selection/normalization behavior in preprocessing modules, not notebook-only duplicate implementations. Put UI/analysis exploration in notebooks; make their builder scripts the durable source when applicable.
- Add tests alongside nontrivial algorithm branches using synthetic data; current tests establish module contracts. This is a repository convention, not evidence tests were run for this document.
- Naming: snake_case functions/modules, PascalCase classes, dataclasses for explicit record/config contracts, type hints, namespaced logging, constants for label/order vocabularies.
- No files are designated “never modify.” Treat generated outputs, raw MRI and generated notebook outputs carefully; modify builder source for generated notebooks. Avoid committing patient data, caches, or outputs.
- Pitfalls: README is stale; Torch/vision/sklearn undeclared; `orthovision.utils` import is broken; training YAML has no loader; patient-aware split may degrade to study-level; header/cache freshness not checked; multi-frame not expanded; reports must not be supplied at inference.
- Unknowns: full-corpus DICOM distribution, PatientID uniqueness across all studies, clinical validity of selection/normalization, actual pretrained-weight compatibility, training results and intended deployment platform.

## 26. AI Context Summary

```text
Project: OrthoVision, local Python research code for RSNA knee MRI inspection and
multi-abnormality classification. Research goal mentions report-privileged training;
inference constraint is MRI-only. No web app/API/database/auth/deployment exists.

Flow: data/raw CSV+DICOM → orthovision.data.discovery header scan → UID-grouped
Study/Series/Slice catalog → LPS geometry order + plane + metadata QC → optional
manifests/mosaics. For ML, preprocessing.discovery consumes a header-cache CSV plus
train_series.csv; preprocessing pipeline selects one candidate series per configured
plane, decodes/rescales, normalizes, samples previous/center/next 2.5D channels,
letterboxes, records provenance and caches NPZ. KneeStudyDataset returns samples and
NaN-preserving labels. collate_fn pads variable N and returns mask. DINOv2Baseline
encodes samples, pools (mean/attention/label-specific MIL), emits 12 logits. Trainer
uses NaN-masked BCE and AUC metrics; no integrated train runner exists.

Stack: Python >=3.10, NumPy, pydicom, PyYAML, pandas, matplotlib; source also needs
Torch, torchvision, scikit-learn which packaging omits. pytest/ipykernel dev extra;
pylibjpeg optional for compressed DICOM. Encoder actually constructs torchvision
ViT-S/14, supports only that variant, and random initializes without a local checkpoint.

Critical files: configs/data.yaml, configs/preprocessing.yaml; data/{discovery,
spatial,validate,catalog,pixels,manifest,tabular}.py; preprocessing/{discovery,
geometry,selection,qc,intensity,sampling,resize,cache,pipeline,dataset}.py;
models/{dinov2_encoder,pooling,attention_mil,baseline}.py; training/{split,losses,
metrics,trainer}.py; evaluation/evaluate.py; cli.py.

Conventions: group only by DICOM UIDs; geometry is authoritative; canonical sort is
IPP dot normalized IOP-row-cross-column in LPS, fallback InstanceNumber then SOP UID;
preserve audit/provenance; display normalization is never training normalization;
missing structured labels are unknown (NaN), not negative; raw DICOM read-only.

Important defects/limits: README is stale and claims no ML/preprocessing despite code;
data/raw currently has CSVs and train_series DICOM folder (actual availability varies).
utils/__init__.py imports missing utils/experiment.py. Dependencies undeclared. YAML
model/training configs are not wired to a runner. Patient-aware split falls back to
study UID if PatientID absent. Cache keys don't fingerprint file content and header
cache has no freshness check. Multi-frame DICOM unexpanded; no report model or clinical
validation. Docs report only 58 labeled studies and sparse labels; treat as dated
documented corpus facts, not independently rechecked full-corpus evidence.

Commands: `python -m orthovision.cli --config configs/data.yaml inspect --manifest`;
`python scripts/scan_dicom_headers.py --workers 4`; `python -m pytest tests/`.
For analysis scripts using cached headers, run the header scan first. No AGENTS.md,
lint config, CI, container or deployment flow found.
```
