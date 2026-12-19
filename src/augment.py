import math

import torch
import math

import torch.nn as nn
import math

import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.transforms import v2


class CIFAR10RobustDataset(Dataset):
    """Wraps torchvision CIFAR-10 (PIL images) for baseline or 3-view AugMix training."""

    def __init__(self, base_dataset, mode: str = "robust", augmix_severity: int = 3):
        self.base_dataset = base_dataset
        self.mode = mode

        # Shared spatial anchor (runs once per sample on uint8 tensor)
        self.base_geo = v2.Compose([
            v2.PILToTensor(),
            v2.RandomCrop(32, padding=4, padding_mode="reflect"),
            v2.RandomHorizontalFlip(p=0.5),
        ])

        # all_ops=False keeps brightness/contrast/color disjoint from CIFAR-10-C test corruptions
        self.augmix = v2.AugMix(
            severity=augmix_severity,
            mixture_width=3,
            chain_depth=-1,
            alpha=1.0,
            all_ops=False,
        )
        self.to_float = v2.ToDtype(torch.float32, scale=True)

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, target = self.base_dataset[idx]
        x_base = self.base_geo(img)  # uint8 (3, 32, 32)
        x_clean = self.to_float(x_base)  # float32 in [0, 1]

        if self.mode == "baseline":
            return x_clean, target

        x_aug1 = self.to_float(self.augmix(x_base))
        x_aug2 = self.to_float(self.augmix(x_base))
        return x_clean, x_aug1, x_aug2, target


class BatchAPRSP(nn.Module):
    """GPU-batched paired Amplitude-Phase Recombination (APR-P, Chen et al., ICCV 2021).
    Applied on AugMix-perturbed views to preserve spatial phase while interpolating
    amplitude spectra with a random batch partner via real 2D FFT (rfft2).
    """

    def __init__(self, p: float = 0.5, alpha_max: float = 1.0):
        super().__init__()
        self.p = p
        self.alpha_max = alpha_max

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0 or self.alpha_max <= 0.0:
            return x

        bsz, _, h, w = x.shape
        x_f32 = x.float()
        fft = torch.fft.rfft2(x_f32, dim=(-2, -1))
        amp = torch.abs(fft)
        phase = torch.angle(fft)

        perm = torch.randperm(bsz, device=x.device)
        alpha = torch.rand(bsz, 1, 1, 1, device=x.device) * self.alpha_max
        mixed_amp = (1.0 - alpha) * amp + alpha * amp[perm]

        recombined = torch.polar(mixed_amp, phase)
        x_rec = torch.fft.irfft2(recombined, s=(h, w), dim=(-2, -1)).clamp(0.0, 1.0)

        apply_mask = (torch.rand(bsz, 1, 1, 1, device=x.device) < self.p).float()
        return (apply_mask * x_rec + (1.0 - apply_mask) * x_f32).to(x.dtype)


BatchAPRP = BatchAPRSP


class BatchPatchGaussian(nn.Module):
    """Vectorized GPU PatchGaussian (Lopes et al., 2019).
    Adds zero-mean Gaussian noise strictly inside a random square patch (up to full 32x32).
    """

    def __init__(
        self,
        p: float = 0.5,
        sigma_max: float = 0.15,
        min_patch: int = 8,
        max_patch: int = 32,
    ):
        super().__init__()
        self.p = p
        self.sigma_max = sigma_max
        self.min_patch = min_patch
        self.max_patch = max_patch

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0 or self.sigma_max <= 0.0:
            return x

        bsz, _, h, w = x.shape
        device = x.device

        patch_sz = torch.randint(self.min_patch, self.max_patch + 1, (bsz, 1, 1, 1), device=device)
        y0 = torch.floor(torch.rand(bsz, 1, 1, 1, device=device) * (h - patch_sz + 1)).long()
        x0 = torch.floor(torch.rand(bsz, 1, 1, 1, device=device) * (w - patch_sz + 1)).long()

        yy = torch.arange(h, device=device).view(1, 1, h, 1)
        xx = torch.arange(w, device=device).view(1, 1, 1, w)
        patch_mask = ((yy >= y0) & (yy < y0 + patch_sz) & (xx >= x0) & (xx < x0 + patch_sz)).float()

        sigma = torch.rand(bsz, 1, 1, 1, device=device) * self.sigma_max
        apply_mask = (torch.rand(bsz, 1, 1, 1, device=device) < self.p).float()
        noise = torch.randn_like(x) * sigma

        return (x + noise * patch_mask * apply_mask).clamp(0.0, 1.0)


def jsd_consistency_loss(
    logits_clean: torch.Tensor,
    logits_aug1: torch.Tensor,
    logits_aug2: torch.Tensor,
    targets: torch.Tensor,
    jsd_weight: float = 12.0,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes CE on clean logits + lambda * JSD across (clean, aug1, aug2) in float32.
    Uses log-space logsumexp and log_target=True to stay NaN-free under fp16/GradScaler.
    Returns (total_loss, ce_loss, jsd_loss).
    """
    lc = logits_clean.float()
    l1 = logits_aug1.float()
    l2 = logits_aug2.float()

    ce = F.cross_entropy(lc, targets, label_smoothing=label_smoothing)

    log_pc = F.log_softmax(lc, dim=1)
    log_p1 = F.log_softmax(l1, dim=1)
    log_p2 = F.log_softmax(l2, dim=1)

    log_m = torch.logsumexp(torch.stack([log_pc, log_p1, log_p2], dim=0), dim=0) - math.log(3.0)
    jsd = (
        F.kl_div(log_m, log_pc, reduction="batchmean", log_target=True)
        + F.kl_div(log_m, log_p1, reduction="batchmean", log_target=True)
        + F.kl_div(log_m, log_p2, reduction="batchmean", log_target=True)
    ) / 3.0

    total = ce + jsd_weight * jsd
    return total, ce, jsd