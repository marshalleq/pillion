"""Inference-only RAM++ (Recognize Anything Plus) model.

Derived from https://github.com/xinyu1205/recognize-anything (Apache-2.0),
commit 7cb804a8609e9f4b1a50b7f31436d2df40bb9481. Changes from upstream:

* Only the inference path is kept. Training code, Tag2Text, the Chinese tag
  list and the BERT tokenizer are dropped (the tokenizer is never used at
  inference because RAM++ deletes the text embeddings of its tagging head).
* The two-layer Query2Label tagging head is re-implemented as a small,
  plain PyTorch module using scaled_dot_product_attention, removing the
  dependency on HuggingFace transformers internals that no longer exist in
  transformers 5.x. Parameter names match the upstream checkpoint.
* The Swin-L image encoder can be instantiated at any multiple of 384 px
  (384, 768, 1152, 1536). Swin's relative position bias is per window, so
  the same weights load at every resolution; only the shifted-window masks,
  which are not learned, change.
* ``predict`` returns per-tag probabilities rather than joined strings, so the
  caller can fuse several views and record confidences.
"""

from __future__ import annotations

import math
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .swin_transformer import SwinTransformer

HF_REPO = "xinyu1205/recognize-anything-plus-model"
HF_FILE = "ram_plus_swin_large_14m.pth"

NUM_DESCRIPTIONS = 51  # LLM tag descriptions per class baked into label_embed
EMBED_DIM = 512
HIDDEN = 768
HEADS = 4
FFN = 3072
LAYERS = 2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _data_file(name: str) -> Path:
    return Path(str(files("pillion").joinpath("data", name)))


def load_tag_list() -> list[str]:
    return _data_file("ram_tag_list.txt").read_text(encoding="utf-8").splitlines()


def load_class_thresholds() -> torch.Tensor:
    vals = [float(s) for s in _data_file("ram_tag_list_threshold.txt").read_text().split()]
    return torch.tensor(vals, dtype=torch.float32)


# --------------------------------------------------------------------------
# Tagging head (Query2Label style: cross-attention only, no self-attention)
# --------------------------------------------------------------------------



class _CrossSelf(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(HIDDEN, HIDDEN)
        self.key = nn.Linear(EMBED_DIM, HIDDEN)
        self.value = nn.Linear(EMBED_DIM, HIDDEN)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        b, nq, _ = q.shape
        nk = kv.shape[1]
        d = HIDDEN // HEADS
        qh = self.query(q).view(b, nq, HEADS, d).transpose(1, 2)
        kh = self.key(kv).view(b, nk, HEADS, d).transpose(1, 2)
        vh = self.value(kv).view(b, nk, HEADS, d).transpose(1, 2)
        out = F.scaled_dot_product_attention(qh, kh, vh)
        return out.transpose(1, 2).reshape(b, nq, HIDDEN)


class _DenseLN(nn.Module):
    def __init__(self, din: int) -> None:
        super().__init__()
        self.dense = nn.Linear(din, HIDDEN)
        self.LayerNorm = nn.LayerNorm(HIDDEN, eps=1e-12)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.LayerNorm(self.dense(x) + residual)


class _CrossAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self = _CrossSelf()
        self.output = _DenseLN(HIDDEN)

    def forward(self, x: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        return self.output(self.self(x, kv), x)


class _Intermediate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dense = nn.Linear(HIDDEN, FFN)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.dense(x))


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.crossattention = _CrossAttention()
        self.intermediate = _Intermediate()
        self.output = _DenseLN(FFN)

    def forward(self, x: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        a = self.crossattention(x, kv)
        return self.output(self.intermediate(a), a)


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.ModuleList([_Layer() for _ in range(LAYERS)])


class TaggingHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _Encoder()

    def forward(self, x: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        for layer in self.encoder.layer:
            x = layer(x, kv)
        return x


# --------------------------------------------------------------------------
# Full model
# --------------------------------------------------------------------------


def _swin_l(image_size: int) -> SwinTransformer:
    if image_size % 384:
        raise ValueError("image_size must be a multiple of 384 (384, 768, 1152, 1536)")
    return SwinTransformer(
        img_size=image_size,
        patch_size=4,
        in_chans=3,
        embed_dim=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        window_size=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        drop_path_rate=0.0,
        ape=False,
        patch_norm=True,
        use_checkpoint=False,
    )


class RAMPlus(nn.Module):
    def __init__(self, image_size: int = 384) -> None:
        super().__init__()
        self.tags = load_tag_list()
        self.num_class = len(self.tags)
        self.image_size = image_size
        self.visual_encoder = _swin_l(image_size)
        self.image_proj = nn.Linear(1536, EMBED_DIM)
        self.label_embed = nn.Parameter(torch.zeros(self.num_class * NUM_DESCRIPTIONS, EMBED_DIM))
        self.wordvec_proj = nn.Linear(EMBED_DIM, HIDDEN)
        self.tagging_head = TaggingHead()
        self.fc = nn.Linear(HIDDEN, 1)
        self.reweight_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))
        self.register_buffer("class_threshold", load_class_thresholds(), persistent=False)

    # ------------------------------------------------------------------
    def load_upstream_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        wanted = self.state_dict()
        clean = {}
        self.unused_checkpoint_keys = []
        for k, v in state.items():
            if "relative_position_index" in k or "attn_mask" in k:
                continue  # non-learned buffers, rebuilt for our resolution
            if k in wanted:
                clean[k] = v
            else:
                self.unused_checkpoint_keys.append(k)
        # reweight_scale is not stored in the released checkpoint; upstream
        # evaluates with its initial value log(1/0.07), as we do.
        missing = [k for k in wanted if k not in clean and "relative_position_index" not in k
                   and "attn_mask" not in k and k != "reweight_scale"]
        if missing:
            raise RuntimeError(f"checkpoint is missing {len(missing)} weights, e.g. {missing[:5]}")
        self.load_state_dict(clean, strict=False)

    def share_weights_from(self, other: "RAMPlus") -> None:
        """Re-use another instance's parameters (e.g. a different resolution)."""
        own = self.state_dict()
        for k, v in other.state_dict().items():
            if "relative_position_index" in k or "attn_mask" in k:
                continue
            if k in own and own[k].shape == v.shape:
                own[k] = v
        self.load_state_dict(own, strict=False)

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def logits(self, image: torch.Tensor) -> torch.Tensor:
        """image: (B, 3, S, S) normalised. Returns (B, num_class) logits."""
        image_embeds = self.image_proj(self.visual_encoder(image))  # B, 1+L, 512
        cls = image_embeds[:, 0, :]
        cls = cls / cls.norm(dim=-1, keepdim=True)
        b = image.shape[0]
        label_embed = self.label_embed.to(image_embeds.dtype)
        per_desc = (self.reweight_scale.exp() * cls @ label_embed.t()).view(b, self.num_class, NUM_DESCRIPTIONS)
        w = F.softmax(per_desc, dim=2)  # B, C, D
        reshaped = label_embed.view(self.num_class, NUM_DESCRIPTIONS, EMBED_DIM)
        # Vectorised replacement for the upstream per-sample loop.
        label_reweight = torch.einsum("bcd,cde->bce", w, reshaped)
        queries = F.relu(self.wordvec_proj(label_reweight))
        out = self.tagging_head(queries, image_embeds)
        return self.fc(out).squeeze(-1)

    def predict(self, image: torch.Tensor) -> torch.Tensor:
        """Per-tag probabilities, (B, num_class), float32."""
        return torch.sigmoid(self.logits(image).float())


def default_checkpoint() -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # no "unauthenticated requests" nag for a public model

    return Path(hf_hub_download(HF_REPO, HF_FILE))


def build(image_size: int = 384, device: str = "cuda", dtype: torch.dtype = torch.float16,
          checkpoint: str | Path | None = None) -> RAMPlus:
    model = RAMPlus(image_size)
    model.load_upstream_checkpoint(checkpoint or default_checkpoint())
    model.eval().to(device=device, dtype=dtype)
    model.class_threshold = model.class_threshold.float()
    return model


def threshold_tags(probs: np.ndarray, tags: list[str], class_threshold: np.ndarray,
                   scale: float = 1.0) -> list[tuple[str, float]]:
    """Apply RAM++'s per-class thresholds (optionally scaled). Returns (tag, p) sorted."""
    idx = np.nonzero(probs > class_threshold * scale)[0]
    out = [(tags[i], float(probs[i])) for i in idx]
    out.sort(key=lambda t: -t[1])
    return out
