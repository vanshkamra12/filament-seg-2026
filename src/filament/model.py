"""U-Net model, losses, checkpoint I/O and test-time-augmented inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


def build_model(encoder: str, encoder_weights: str | None = "imagenet", in_channels: int = 3) -> nn.Module:
    """U-Net with a pretrained encoder and scSE attention in the decoder."""
    return smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights,
                    in_channels=in_channels, classes=1, decoder_attention_type="scse")


class BceDiceLoss(nn.Module):
    """BCE on soft (annotator-mean) targets + soft Dice, which keeps thin structures."""

    def __init__(self, dice_weight: float = 0.5, lovasz_weight: float = 0.0):
        super().__init__()
        self.dice_weight, self.lovasz_weight = dice_weight, lovasz_weight
        if lovasz_weight:
            from segmentation_models_pytorch.losses import LovaszLoss
            self.lovasz = LovaszLoss("binary", per_image=True)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        inter = (p * target).sum(dim=(1, 2, 3))
        denom = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = 1 - (2 * inter + 1) / (denom + 1)
        loss = bce + self.dice_weight * dice.mean()
        if self.lovasz_weight:
            loss = loss + self.lovasz_weight * self.lovasz(logits, (target > 0.5).float())
        return loss


def save_checkpoint(model: nn.Module, path: Path, meta: dict) -> None:
    """Weights are stored in fp16 to keep files small enough for the repo (Git LFS)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save({"meta": meta, "state_dict": sd}, path)


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    model = build_model(meta["encoder"], encoder_weights=None, in_channels=meta.get("in_channels", 3))
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()})
    return model.to(device).eval(), meta


# --- test-time augmentation over the dihedral group ------------------------------------

def _views(n: int) -> list[tuple[int, bool]]:
    """(number of 90-degree rotations, horizontal flip) pairs."""
    allv = [(k, f) for f in (False, True) for k in range(4)]
    if n == 1:
        return [(0, False)]
    if n == 4:
        return [(k, False) for k in range(4)]
    return allv


def _fwd(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if flip:
        x = torch.flip(x, dims=[-1])
    return torch.rot90(x, k, dims=[-2, -1])


def _inv(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    x = torch.rot90(x, -k, dims=[-2, -1])
    if flip:
        x = torch.flip(x, dims=[-1])
    return x


@torch.no_grad()
def predict_prob(models: list[nn.Module], planes: np.ndarray, tta: int = 8,
                 device: str = "cpu") -> np.ndarray:
    """planes HxWxC -> mean sigmoid probability HxW over models and TTA views."""
    x = torch.from_numpy(np.ascontiguousarray(planes.transpose(2, 0, 1)))[None].float().to(device)
    acc = torch.zeros(x.shape[-2:], device=device)
    n = 0
    use_amp = device.startswith("cuda")
    for m in models:
        for k, flip in _views(tta):
            with torch.autocast(device_type="cuda", enabled=use_amp):
                y = m(_fwd(x, k, flip))
            acc += torch.sigmoid(_inv(y.float(), k, flip))[0, 0]
            n += 1
    return (acc / n).cpu().numpy().astype(np.float32)
