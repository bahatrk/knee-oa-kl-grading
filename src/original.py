"""Original model: KneeOrdinalNet  (ConvNeXt-Tiny backbone + 4 components specific to this data).

Backbone: ConvNeXt-Tiny (ImageNet weights, timm `convnext_tiny.fb_in1k`, 4-stage feature extractor).
Components (each switched on/off with a flag, for the ablation):

 A  use_input_norm : per-image contrast standardization
      Data property: exposure/brightness differences (136 dark images in the audit, a wide brightness distribution).
 B  use_multiscale : fusion of average+max pooled features from 3 depths (stages 2, 3, 4)
      Data property: osteophytes are small/fine detail (shallow layer, max pooling); joint-space narrowing is a wide structure
      (deep layer). Looking only at the last stage loses fine findings.
 C  use_row_attn   : joint-line row attention (summarizes along the width and weights the rows)
      Data property: the diagnostic cue lies on the HORIZONTAL joint line between femur and tibia; the line's vertical position
      varies with patient positioning; horizontal summarizing is independent of the line's lateral position.
 D  ordinal loss (OrdinalLoss, loss='ordinal' in train.py): Gaussian soft labels + an expected-grade L1 term
      Data property: KL is ordinal; most errors are between adjacent grades, and distant-grade errors cost more.
"""
from __future__ import annotations

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C

BACKBONE = "convnext_tiny.fb_in1k"


def per_image_standardize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """(B,C,H,W): standardizes each image with its own mean/std. Dataset normalization is a per-channel affine map,
    so the result equals standardizing the raw image (invariant to brightness/contrast
    changes)."""
    m = x.mean(dim=(2, 3), keepdim=True)
    s = x.std(dim=(2, 3), keepdim=True)
    return (x - m) / (s + eps)


class RowAttention(nn.Module):
    """Joint-line row attention.

    Feature map (B,C,H,W) -> mean and max summary along the width for each row (B,2C,H) ->
    1D convolutions along the vertical axis (neighbouring-row context) -> one score per row -> gate 2*sigmoid(z).
    The last convolution is initialized to zero: the gate is 1 at the start of training (identity), so the pretrained backbone is not disturbed.
    """

    def __init__(self, channels: int, reduction: int = 8, kernel: int = 3):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.net = nn.Sequential(nn.Conv1d(2 * channels, mid, kernel, padding=kernel // 2), nn.GELU(),
                                 nn.Conv1d(mid, 1, kernel, padding=kernel // 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.last_gate: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = torch.cat([x.mean(dim=3), x.amax(dim=3)], dim=1)       # (B,2C,H)
        g = 2.0 * torch.sigmoid(self.net(r))                        # (B,1,H)
        self.last_gate = g.detach()                                 # for explainability
        return x * g.unsqueeze(-1)


class KneeOrdinalNet(nn.Module):
    def __init__(self, num_classes: int = C.NUM_CLASSES, pretrained: bool = True, drop: float = 0.3,
                 use_input_norm: bool = True, use_multiscale: bool = True, use_row_attn: bool = True,
                 backbone: str = BACKBONE):
        super().__init__()
        import timm
        self.use_input_norm, self.use_multiscale, self.use_row_attn = use_input_norm, use_multiscale, use_row_attn
        self.out_indices = (1, 2, 3) if use_multiscale else (3,)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                          out_indices=self.out_indices)       # backbone first (parameter order)
        chs = self.backbone.feature_info.channels()
        self.row_attn = nn.ModuleList([RowAttention(c) for c in chs]) if use_row_attn else None
        mult = 2 if use_multiscale else 1                      # average (+ max) pooling
        self.norms = nn.ModuleList([nn.LayerNorm(c * mult) for c in chs])
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(sum(c * mult for c in chs), num_classes)
        self.pretrained_cfg = getattr(self.backbone, "pretrained_cfg", {})

    def new_parameters(self):
        """All parameters outside the backbone (added in this work)."""
        bb = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_input_norm:
            x = per_image_standardize(x)
        feats = self.backbone(x)
        pooled = []
        for i, f in enumerate(feats):
            if self.use_row_attn:
                f = self.row_attn[i](f)
            p = f.mean(dim=(2, 3))
            if self.use_multiscale:
                p = torch.cat([p, f.amax(dim=(2, 3))], dim=1)
            pooled.append(self.norms[i](p))
        return self.head(self.drop(torch.cat(pooled, dim=1)))


class OrdinalLoss(nn.Module):
    """Component D: cross entropy with Gaussian soft labels + smooth-L1 on the expected grade.

    q_k ∝ exp(-(k-y)^2 / (2σ^2)): grades adjacent to the true grade get partial probability, distant grades get almost
    none -> distant errors are penalized more. The L1 term pulls E[k]=Σ k·p_k towards the true grade (consistent with MAE).
    """

    def __init__(self, sigma: float = 0.75, lam: float = 0.3, num_classes: int = C.NUM_CLASSES):
        super().__init__()
        self.sigma, self.lam = sigma, lam
        self.register_buffer("k", torch.arange(num_classes, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        q = torch.exp(-((self.k[None, :] - y[:, None].float()) ** 2) / (2 * self.sigma ** 2))
        q = q / q.sum(dim=1, keepdim=True)
        logp = F.log_softmax(logits, dim=1)
        ce = -(q * logp).sum(dim=1).mean()
        expected = (logp.exp() * self.k[None, :]).sum(dim=1)
        return ce + self.lam * F.smooth_l1_loss(expected, y.float())


# --------------------------------------------------------------------------- variants
# Design log (ordered versions) and ablations. Each variant: model flags + loss.
VARIANTS: dict[str, dict] = {
    "Orig_v1":   dict(model=dict(use_input_norm=False, use_multiscale=True, use_row_attn=False), loss="ce+sampler"),
    "Orig_v2":   dict(model=dict(use_input_norm=False, use_multiscale=True, use_row_attn=True), loss="ce+sampler"),
    "Orig_v3":   dict(model=dict(use_input_norm=False, use_multiscale=True, use_row_attn=True), loss="ordinal+sampler"),
    "Orig_full": dict(model=dict(use_input_norm=True, use_multiscale=True, use_row_attn=True), loss="ordinal+sampler"),
    # ablations: ONE component is removed from the full model / replaced by a simpler one
    "Orig_noMS":   dict(model=dict(use_input_norm=True, use_multiscale=False, use_row_attn=True), loss="ordinal+sampler"),
    "Orig_noRow":  dict(model=dict(use_input_norm=True, use_multiscale=True, use_row_attn=False), loss="ordinal+sampler"),
    "Orig_noOrd":  dict(model=dict(use_input_norm=True, use_multiscale=True, use_row_attn=True), loss="ce+sampler"),
    # control: no original component (last stage + average pooling + CE) = ConvNeXt-Tiny; with the original model's Optuna
    # hyperparameters -> separates "is the difference due to the design or to the hyperparameters?"
    "Orig_base": dict(model=dict(use_input_norm=False, use_multiscale=False, use_row_attn=False), loss="ce+sampler"),
    # the "contrast standardization removed" ablation = Orig_v3 (same configuration; no separate run)
}
DESIGN_LOG = ["Orig_v1", "Orig_v2", "Orig_v3", "Orig_full"]
ABLATIONS = {"full": "Orig_full", "- multi-scale fusion": "Orig_noMS", "- row attention": "Orig_noRow",
             "- ordinal loss (CE instead)": "Orig_noOrd", "- input contrast standardization": "Orig_v3"}


def convnext_hparams() -> dict:
    """Starting hyperparameters for the original model: the Optuna best of the same backbone (ConvNeXt-Tiny)."""
    import json
    return json.load(open(C.OUTPUT_DIR / "optuna" / "ConvNeXtTiny" / "search_summary.json"))["best_params"]


def original_hparams() -> dict:
    """The best hyperparameters Optuna found for the original model (incl. ordinal_sigma/lambda)."""
    import json
    return json.load(open(C.OUTPUT_DIR / "optuna" / "Original" / "search_summary.json"))["best_params"]


def train_variant(variant: str, seed: int = C.SEED, hp: dict | None = None, tuned: bool = False, **kw) -> dict:
    """tuned=False: design log (ConvNeXt's hyperparameters). tuned=True: the original model's Optuna result,
    run name `<variant>__opt`."""
    from .train import train_model
    spec = VARIANTS[variant]
    if hp is None:
        hp = original_hparams() if tuned else convnext_hparams()
    return train_model("Original", seed, loss=spec["loss"], name=variant + ("__opt" if tuned else ""),
                       model_kwargs=spec["model"], **hp, **kw)


# --------------------------------------------------------------------------- architecture summary (for the diagram)
def architecture_summary(model: nn.Module, input_size: int = 224) -> pd.DataFrame:
    """Layer type, output size and parameter count for the top-level blocks (architecture diagram table)."""
    rows, hooks = [], []

    def shape_of(o):
        o = o[0] if isinstance(o, (list, tuple)) else o
        return tuple(o.shape[1:])

    def add(name, mod):
        def hook(_m, _i, o):
            rows.append({"block": name, "type": type(mod).__name__, "output": shape_of(o),
                         "params": sum(p.numel() for p in mod.parameters())})
        hooks.append(mod.register_forward_hook(hook))

    for n, m in model.backbone.named_children():
        add(f"backbone.{n}", m)
    if model.row_attn is not None:
        for i, m in enumerate(model.row_attn):
            add(f"row_attn[{i}]", m)
    for i, m in enumerate(model.norms):
        add(f"pool+norm[{i}]", m)
    add("head (Linear)", model.head)
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.randn(2, 3, input_size, input_size))
    for h in hooks:
        h.remove()
    model.train(was)
    return pd.DataFrame(rows)
