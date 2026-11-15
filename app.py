"""Local OrthoVision MRI-only demonstration."""

from __future__ import annotations

import io
import hashlib
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from orthovision.data.discovery import discover_dicom_headers  # noqa: E402
from orthovision.infer import infer  # noqa: E402
from orthovision.preprocessing.discovery import build_series_info, ensure_header_cache  # noqa: E402

REPORTS = ROOT / "outputs" / "reports"
HEADER_CACHE = REPORTS / "dicom_headers.csv"
LABELS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
    "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture",
]


def _series_for_study(study_uid: str, headers: pd.DataFrame, raw_root: Path, out_csv: Path) -> Path:
    pieces = []
    study_rows = headers[headers.StudyInstanceUID.astype(str) == str(study_uid)]
    if "Modality" in study_rows:
        study_rows = study_rows[study_rows.Modality.astype(str).str.upper() == "MR"]
    series_uids = set(study_rows.SeriesInstanceUID.astype(str))
    for name in ("train_series.csv", "test_series.csv"):
        path = raw_root / name
        if path.exists():
            frame = pd.read_csv(path, dtype={"StudyInstanceUID": str, "SeriesInstanceUID": str})
            frame = frame[frame.SeriesInstanceUID.astype(str).isin(series_uids)]
            if not frame.empty:
                pieces.append(frame)
    if pieces:
        attrs = pd.concat(pieces, ignore_index=True).drop_duplicates("SeriesInstanceUID")
    else:
        attrs = _derived_series(headers, study_uid)
    attrs.to_csv(out_csv, index=False)
    return out_csv


def _derived_series(headers: pd.DataFrame, study_uid: str) -> pd.DataFrame:
    rows = []
    study_headers = headers[headers.StudyInstanceUID.astype(str) == str(study_uid)]
    if "Modality" in study_headers:
        study_headers = study_headers[study_headers.Modality.astype(str).str.upper() == "MR"]
    for (study, series), group in study_headers.groupby(
        ["StudyInstanceUID", "SeriesInstanceUID"], sort=True
    ):
        info = build_series_info(str(study), str(series), group)
        plane = {"sagittal": "Sagittal", "coronal": "Coronal", "axial": "Axial"}.get(info.plane_derived)
        rows.append({"StudyInstanceUID": str(study), "SeriesInstanceUID": str(series),
                     "Anatomical_Plane": plane, "Fluid_Sensitive": None, "Fat_Suppression": None})
    return pd.DataFrame(rows)


def _safe_extract(upload: bytes, destination: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(upload)) as archive:
        for member in archive.infolist():
            relative = Path(member.filename)
            target = (destination / relative).resolve()
            if relative.is_absolute() or not target.is_relative_to(destination.resolve()):
                raise ValueError("The ZIP contains a path outside the study folder.")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as sink:
                    sink.write(source.read())


def _checkpoint_details(path: Path) -> tuple[dict, str]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint.get("model_config", {})
    backbone = config.get("dinov2", {}).get("variant", "DINOv2 variant not recorded")
    pooling = config.get("pooling_type", "unknown pooling")
    return config, f"Meta DINOv2 {backbone} · {pooling} pooling · MRI-only"


def _show_result(result: dict, model_name: str, checkpoint_name: str, run_dir: Path) -> None:
    st.subheader("Study results")
    st.caption(f"{model_name} · checkpoint: `{checkpoint_name}` · study: `{result['study_uid']}`")
    st.dataframe(pd.DataFrame({"Abnormality": result["probabilities"].keys(),
                               "Probability": result["probabilities"].values()}),
                 hide_index=True, use_container_width=True)
    st.warning(result.get("explanation_note", "Attention is model evidence, not clinical localization."))
    labels = list(result.get("explanations", {})) or LABELS
    label = st.selectbox("Abnormality explanation", labels)
    items = result.get("explanations", {}).get(label, [])
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    image_path = run_dir / "visualizations" / result["study_uid"] / f"explanation_{slug}.png"
    if image_path.exists():
        st.image(str(image_path), caption=f"Top attended instances for {label}")
    elif not items:
        st.info("This checkpoint does not provide attention explanations (for example, mean pooling).")
    else:
        st.info("No slice montage was generated for this label.")
    if items:
        fields = ["attention_weight", "plane_derived", "plane_csv", "series_uid", "center_slice_index",
                  "slice_indices", "physical_positions_mm", "sop_instance_uids", "source_paths"]
        st.dataframe(pd.DataFrame([{key: item.get(key) for key in fields} for item in items]),
                     hide_index=True, use_container_width=True)


st.set_page_config(page_title="OrthoVision Demo", page_icon="🦿", layout="wide")
st.title("OrthoVision")
st.caption("Explainable knee MRI · local research demonstration")
st.info("MRI-only inference. Attention highlights model evidence and is not definitive clinical localization.")

checkpoint_files = sorted((ROOT / "experiments" / "checkpoints").rglob("*.pt")) if (ROOT / "experiments" / "checkpoints").exists() else []
local_checkpoint = st.text_input("Checkpoint file path", str(checkpoint_files[0]) if checkpoint_files else "")
uploaded_checkpoint = st.file_uploader("Or upload a checkpoint (.pt / .pth)", type=["pt", "pth"])
checkpoint_path = Path(local_checkpoint).expanduser() if local_checkpoint.strip() else None

source = st.radio("MRI study source", ["Local study", "Upload study ZIP"], horizontal=True)
study_uid = None
uploaded_zip = None
raw_root = ROOT / "data" / "raw"
if source == "Local study":
    try:
        ensure_header_cache(raw_root, HEADER_CACHE)
        local_headers = pd.read_csv(HEADER_CACHE, dtype={"StudyInstanceUID": str, "SeriesInstanceUID": str})
        local_mri = local_headers[local_headers.Modality.astype(str).str.upper() == "MR"] if "Modality" in local_headers else local_headers
        study_ids = sorted(local_mri.StudyInstanceUID.dropna().unique().tolist())
        if study_ids:
            study_uid = st.selectbox("Available local study", study_ids)
        else:
            st.warning("No local DICOM studies were found. Choose Upload study ZIP.")
    except Exception as exc:  # local data may not exist on a clean installation
        st.warning(f"Local study index unavailable: {exc}")
else:
    uploaded_zip = st.file_uploader("Study ZIP (DICOM files; a study may contain multiple series)", type=["zip"])
    if uploaded_zip:
        signature = hashlib.sha256(uploaded_zip.getvalue()).hexdigest()
        try:
            if st.session_state.get("upload_signature") != signature:
                with tempfile.TemporaryDirectory(prefix="orthovision_index_") as tmp:
                    upload_root = Path(tmp) / "study"
                    upload_root.mkdir()
                    _safe_extract(uploaded_zip.getvalue(), upload_root)
                    upload_headers = Path(tmp) / "headers.csv"
                    ensure_header_cache(upload_root, upload_headers, force=True)
                    frame = pd.read_csv(upload_headers, dtype={"StudyInstanceUID": str})
                    mr = frame[frame.Modality.astype(str).str.upper() == "MR"] if "Modality" in frame else frame
                    st.session_state["upload_study_choices"] = sorted(mr.StudyInstanceUID.dropna().astype(str).unique())
                st.session_state["upload_signature"] = signature
            choices = st.session_state.get("upload_study_choices", [])
            if choices:
                study_uid = st.selectbox("Study in uploaded ZIP", choices, key="uploaded_study_uid")
            else:
                st.warning("No readable MRI DICOM study was found in that ZIP.")
        except Exception as exc:
            st.error(f"Could not read study ZIP: {exc}")

if st.button("Run MRI-only inference", type="primary", disabled=not ((uploaded_checkpoint or (checkpoint_path and checkpoint_path.is_file())) and (uploaded_zip or study_uid))):
    try:
        with tempfile.TemporaryDirectory(prefix="orthovision_demo_") as tmp:
            tmp_root = Path(tmp)
            if uploaded_checkpoint:
                checkpoint_path = tmp_root / uploaded_checkpoint.name
                checkpoint_path.write_bytes(uploaded_checkpoint.getvalue())
            if not checkpoint_path or not checkpoint_path.is_file():
                raise FileNotFoundError("Select a valid trained checkpoint.")
            model_config, model_name = _checkpoint_details(checkpoint_path)

            if uploaded_zip:
                study_root = tmp_root / "study"
                study_root.mkdir()
                _safe_extract(uploaded_zip.getvalue(), study_root)
                headers_path = tmp_root / "headers.csv"
                ensure_header_cache(study_root, headers_path, force=True)
                hdr = pd.read_csv(headers_path, dtype={"StudyInstanceUID": str, "SeriesInstanceUID": str})
                choices = sorted(hdr.StudyInstanceUID.dropna().astype(str).unique())
                if not choices:
                    raise ValueError("No readable DICOM studies were found in that ZIP.")
                if not study_uid or study_uid not in choices:
                    raise ValueError("Select an MRI study from the uploaded ZIP.")
                series_csv = _series_for_study(study_uid, hdr, study_root, tmp_root / "series.csv")
                data_root, header_cache = study_root, headers_path
            else:
                if not study_uid:
                    raise ValueError("Select a local study or upload a DICOM ZIP.")
                data_root, header_cache = raw_root, HEADER_CACHE
                series_csv = _series_for_study(study_uid, local_headers, raw_root, tmp_root / "series.csv")

            run_dir = ROOT / "outputs" / "demo" / f"{study_uid[-12:]}_{checkpoint_path.stem}"
            run_dir.mkdir(parents=True, exist_ok=True)
            result_json = infer(checkpoint_path, [study_uid], run_dir / "prediction.json", series_csv,
                                run_dir / "visualizations", data_root, header_cache, tmp_root / "cache")
            results = json.loads(result_json.read_text(encoding="utf-8"))
        st.session_state["demo_result"] = (results[0], model_name, checkpoint_path.name, run_dir)
    except Exception as exc:
        st.error(f"Inference failed: {exc}")
        st.exception(exc)

if "demo_result" in st.session_state:
    _show_result(*st.session_state["demo_result"])
elif not checkpoint_path or not checkpoint_path.is_file():
    st.warning("Select a trained checkpoint to enable inference. No predictions are fabricated when a checkpoint is absent.")
