import re
import sys
import types
from types import SimpleNamespace

import torch
import torch.nn as nn

from orthovision.models import baseline
from orthovision.models.attention_mil import AttentionMILConfig
from orthovision.models.baseline import BaselineConfig, DINOv2Baseline
from orthovision.models.dinov2_encoder import DINOv2Config
from orthovision.training.losses import MultiLabelBCELoss
from orthovision.evaluation.visualize_inference import visualize_study
from orthovision.infer import format_prediction_table


class TinyVisualEncoder(nn.Module):
    def __init__(self, config, *, load_pretrained=True):
        super().__init__()

    def forward(self, images):
        value = images.mean(dim=(1, 2, 3), keepdim=False)
        return value[:, None].expand(-1, 384)


class TinyTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(8, 8)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class TinyTokenizer:
    calls = 0

    @classmethod
    def from_pretrained(cls, _):
        return cls()

    def __call__(self, texts, **kwargs):
        self.calls += 1
        ids = torch.tensor([[len(text) % 7 + 1, 1] for text in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class TinyAutoModel:
    @staticmethod
    def from_pretrained(_):
        return TinyTextEncoder()


def test_report_guidance_missing_reports_variable_planes_and_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(baseline, "DINOv2Encoder", TinyVisualEncoder)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModel=TinyAutoModel, AutoTokenizer=TinyTokenizer))
    cfg = BaselineConfig(
        dinov2=DINOv2Config(),
        pooling_type="label_specific_attention",
        attention_mil=AttentionMILConfig(use_plane_embeddings=True),
        report_guidance={"model_name": "test-only", "projection_dim": 8, "lambda_alignment": 0.1},
    )
    model = DINOv2Baseline(cfg)
    images = torch.randn(2, 3, 3, 16, 16)
    mask = torch.tensor([[True, False, False], [True, True, True]])
    metadata = [
        [{"plane_csv": "Axial"}, {}, {}],
        [{"plane_derived": "Coronal"}, {"plane_csv": "Sagittal"}, {"plane_derived": "Axial"}],
    ]

    logits, skipped = model.forward_with_alignment(images, mask, metadata, [None, ""])
    assert logits.shape == (2, 12) and skipped.item() == 0
    # All unknown targets remain ignored; reports alone can contribute alignment.
    targets = torch.full((2, 12), float("nan"))
    zero_classification = MultiLabelBCELoss()(logits, targets)
    assert zero_classification.item() == 0

    _, alignment = model.forward_with_alignment(images, mask, metadata, ["report a", "report b"])
    alignment.backward()
    assert torch.isfinite(alignment) and model.visual_projection.weight.grad is not None
    inference = model.inference(images, mask, metadata)
    assert inference["probs"].shape == (2, 12)
    assert torch.count_nonzero(inference["attention"][0, 1:]) == 0

    path = tmp_path / "state.pt"
    torch.save(model.state_dict(), path)
    restored = DINOv2Baseline(cfg)
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert torch.allclose(model.inference(images, mask, metadata)["probs"],
                          restored.inference(images, mask, metadata)["probs"])


def test_prediction_table_and_explanation_figures(tmp_path):
    probabilities = {label: 0.25 + i / 100 for i, label in enumerate(baseline.LABELS)}
    metadata = [
        {"series_uid": "sag", "center_slice_index": 12, "plane_csv": "Sagittal"},
        {"series_uid": "cor", "center_slice_index": 4, "plane_csv": "Coronal"},
    ]
    result = {
        "study_uid": "study",
        "probabilities": probabilities,
        "explanations": {
            label: [{**metadata[i % 2], "attention_weight": 0.8 - i * 0.01}]
            for i, label in enumerate(baseline.LABELS)
        },
    }
    sample = {"images": torch.rand(2, 3, 32, 32), "sample_metadata": metadata}
    table = format_prediction_table(result)
    figures = visualize_study(sample, result, tmp_path)
    assert all(label in table for label in baseline.LABELS)
    # ponytail: ultra top-label-only -> one montage per label (matches visualize_study/demo app)
    expected = {"predictions.png", "attention_overview.png"} | {
        f"explanation_{re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')}.png"
        for label in baseline.LABELS
    }
    assert {p.name for p in figures} == expected
    assert all(p.is_file() and p.stat().st_size > 0 for p in figures)
