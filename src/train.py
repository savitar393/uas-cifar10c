import argparse
import csv
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.augment import (
    BatchAPRSP,
    BatchPatchGaussian,
    CIFAR10RobustDataset,
    jsd_consistency_loss,
)
from src.models import build_model


MODEL_PRESETS = {
    "wrn28_10": dict(opt="sgd", lr=0.1, wd=5e-4, epochs=200, warmup=0, apr_alpha=1.0, pg_sigma=0.15, ls=0.0, clip=0.0),
    "wrn28_4": dict(opt="sgd", lr=0.1, wd=5e-4, epochs=200, warmup=0, apr_alpha=1.0, pg_sigma=0.15, ls=0.0, clip=0.0),
    "wrn40_2": dict(opt="sgd", lr=0.1, wd=5e-4, epochs=200, warmup=0, apr_alpha=1.0, pg_sigma=0.15, ls=0.0, clip=0.0),
    "vit_spt_lsa": dict(opt="adamw", lr=8e-4, wd=0.05, epochs=250, warmup=15, apr_alpha=0.6, pg_sigma=0.10, ls=0.1, clip=1.0),
    "cct7_3x2": dict(opt="adamw", lr=6e-4, wd=0.05, epochs=250, warmup=10, apr_alpha=0.8, pg_sigma=0.12, ls=0.1, clip=1.0),
    "cct7_3x1": dict(opt="adamw", lr=6e-4, wd=0.05, epochs=250, warmup=10, apr_alpha=0.8, pg_sigma=0.12, ls=0.1, clip=1.0),
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_param_groups(model: nn.Module, weight_decay: float):
    """Excludes biases, normalization layers, positional/cls embeddings, and LSA scale from weight decay."""
    norm_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.GroupNorm)
    no_decay_ids = set()
    for mod in model.modules():
        if isinstance(mod, norm_types):
            for p in mod.parameters(recurse=False):
                no_decay_ids.add(id(p))

    no_decay_suffixes = (".bias", ".pos_embed", ".cls_token", ".scale")
    no_decay_exact = {"bias", "pos_embed", "cls_token", "scale"}

    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            id(p) in no_decay_ids
            or p.ndim <= 1
            or name in no_decay_exact
            or name.endswith(no_decay_suffixes)
        ):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def get_warmup_ema_multi_avg_fn(decay: float = 0.998):
    """EMA update with warmup decay; copies non-float buffers (int64/bool) directly."""

    @torch.no_grad()
    def ema_update(ema_param_list, current_param_list, num_averaged):
        n = num_averaged.item() if torch.is_tensor(num_averaged) else float(num_averaged)
        cur_decay = min(decay, (1.0 + n) / (10.0 + n))
        if torch.is_floating_point(ema_param_list[0]) or torch.is_complex(ema_param_list[0]):
            torch._foreach_lerp_(ema_param_list, current_param_list, 1.0 - cur_decay)
        else:
            for p_ema, p_model in zip(ema_param_list, current_param_list):
                p_ema.copy_(p_model)

    return ema_update


@torch.no_grad()
def evaluate_clean(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_PRESETS.keys()))
    parser.add_argument("--mode", type=str, default="robust", choices=["robust", "baseline"])
    parser.add_argument("--data-dir", type=str, default="/content/data")
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--jsd-weight", type=float, default=12.0)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--num-workers", type=int, default=-1, help="-1 auto-selects based on CPU count")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on training forward pass")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    preset = MODEL_PRESETS[args.model]
    epochs = args.epochs or preset["epochs"]
    lr = args.lr or preset["lr"]
    num_workers = args.num_workers if args.num_workers >= 0 else min(8, max(2, os.cpu_count() or 2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    torch.backends.cudnn.benchmark = True

    gpu_info = "CPU"
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        gpu_info = f"{props.name} ({props.total_memory / (1024 ** 3):.1f} GB)"

    # Datasets (raw [0, 1] tensors; normalization happens inside the model)
    raw_train = datasets.CIFAR10(args.data_dir, train=True, download=True)
    train_ds = CIFAR10RobustDataset(raw_train, mode=args.mode)
    test_ds = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=transforms.ToTensor())

    loader_kwargs = dict(num_workers=num_workers, pin_memory=(device.type == "cuda"))
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(args.model, num_classes=10).to(device)
    ema_model = AveragedModel(
        model,
        multi_avg_fn=get_warmup_ema_multi_avg_fn(args.ema_decay),
        use_buffers=True,
    )

    param_groups = build_param_groups(model, preset["wd"])
    if preset["opt"] == "sgd":
        optimizer = torch.optim.SGD(param_groups, lr=lr, momentum=0.9, nesterov=True)
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=lr)

    warmup = preset["warmup"]
    if warmup > 0 and epochs > warmup:
        sched_w = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup, eta_min=1e-6)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [sched_w, sched_c], milestones=[warmup])
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    apr_sp = BatchAPRSP(p=0.5, alpha_max=preset["apr_alpha"]).to(device)
    patch_gauss = BatchPatchGaussian(p=0.5, sigma_max=preset["pg_sigma"]).to(device)

    start_epoch = 1
    best_acc = 0.0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_acc = ckpt["best_acc"]
        print(f"Resumed {args.model} from epoch {ckpt['epoch']} (best EMA acc: {best_acc:.4f})")

    # Compile AFTER loading resume weights; EMA/checkpoints still use unwrapped `model`
    train_model = torch.compile(model) if (args.compile and device.type == "cuda") else model

    csv_path = os.path.join(args.save_dir, "history.csv")
    if start_epoch == 1 or not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow([
                "epoch", "lr", "train_loss", "ce_loss", "jsd_loss",
                "train_acc", "val_acc", "ema_val_acc", "sec",
            ])

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Training {args.model} ({n_params:.2f}M params) | mode={args.mode} | "
        f"gpu={gpu_info} | dtype={amp_dtype} | workers={num_workers} | "
        f"compile={args.compile} | epochs={epochs}"
    )

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, ce_sum, jsd_sum, correct, total = 0.0, 0.0, 0.0, 0, 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)

            if args.mode == "baseline":
                x_clean, targets = batch
                x_clean = x_clean.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits_clean = train_model(x_clean)
                ce_loss = F.cross_entropy(logits_clean.float(), targets, label_smoothing=preset["ls"])
                jsd_loss = logits_clean.new_zeros((), dtype=torch.float32)
                loss = ce_loss
            else:
                x_clean, x_aug1, x_aug2, targets = batch
                x_clean = x_clean.to(device, non_blocking=True)
                x_aug1 = x_aug1.to(device, non_blocking=True)
                x_aug2 = x_aug2.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                # Strict order: APR-P first, PatchGaussian second, augmented views ONLY
                with torch.no_grad():
                    x_aug1 = patch_gauss(apr_sp(x_aug1))
                    x_aug2 = patch_gauss(apr_sp(x_aug2))

                x_all = torch.cat([x_clean, x_aug1, x_aug2], dim=0)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits_all = train_model(x_all)
                logits_clean, logits_aug1, logits_aug2 = logits_all.chunk(3, dim=0)

                loss, ce_loss, jsd_loss = jsd_consistency_loss(
                    logits_clean, logits_aug1, logits_aug2, targets,
                    jsd_weight=args.jsd_weight, label_smoothing=preset["ls"],
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if preset["clip"] > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), preset["clip"])
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if preset["clip"] > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), preset["clip"])
                optimizer.step()

            ema_model.update_parameters(model)
            bsz = targets.size(0)
            loss_sum += loss.item() * bsz
            ce_sum += ce_loss.item() * bsz
            jsd_sum += jsd_loss.item() * bsz
            correct += (logits_clean.detach().argmax(dim=1) == targets).sum().item()
            total += bsz

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        train_loss = loss_sum / total
        avg_ce = ce_sum / total
        avg_jsd = jsd_sum / total
        train_acc = correct / total
        val_acc = evaluate_clean(model, test_loader, device, amp_dtype)
        ema_val_acc = evaluate_clean(ema_model, test_loader, device, amp_dtype)
        elapsed = time.time() - t0

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, f"{current_lr:.6f}", f"{train_loss:.4f}", f"{avg_ce:.4f}",
                f"{avg_jsd:.4f}", f"{train_acc:.4f}", f"{val_acc:.4f}",
                f"{ema_val_acc:.4f}", f"{elapsed:.1f}",
            ])

        ema_state = ema_model.module.state_dict()
        if ema_val_acc > best_acc:
            best_acc = ema_val_acc
            torch.save(ema_state, os.path.join(args.save_dir, "best.pt"))

        # Always keep an immediately evaluable latest EMA checkpoint + resumable training state
        torch.save(ema_state, os.path.join(args.save_dir, "ema_last.pt"))
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_acc": best_acc,
        }, os.path.join(args.save_dir, "last.pt"))

        if epoch == start_epoch or epoch == start_epoch + 1 or epoch % 10 == 0 or epoch == epochs:
            eta_min = elapsed * (epochs - epoch) / 60.0
            print(
                f"Ep {epoch:03d}/{epochs} | lr={current_lr:.5f} | loss={train_loss:.4f} "
                f"(ce={avg_ce:.3f}, jsd={avg_jsd:.4f}) | tr={train_acc:.4f} | "
                f"val={val_acc:.4f} | ema={ema_val_acc:.4f} | {elapsed:.1f}s (ETA {eta_min:.1f}m)"
            )


if __name__ == "__main__":
    main()
