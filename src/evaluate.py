import argparse
import gc
import json
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from robustbench.data import load_cifar10c

from src.models import build_model

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]

CATEGORIES = {
    "Noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "Blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "Weather": ["snow", "frost", "fog", "brightness"],
    "Digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}


def parse_model_spec(spec: str) -> tuple[str, str, float]:
    """Parses 'arch:ckpt_path' or 'arch:ckpt_path:weight'."""
    arch, rest = spec.split(":", 1)
    weight = 1.0
    if ":" in rest:
        maybe_path, maybe_weight = rest.rsplit(":", 1)
        try:
            weight = float(maybe_weight)
            rest = maybe_path
        except ValueError:
            pass
    if weight <= 0:
        raise ValueError(f"Ensemble weight must be positive, got {weight} in {spec}")
    return arch, rest, weight


@torch.no_grad()
def evaluate_loader(models, weights, loader, device, use_tta: bool = False) -> float:
    correct, total = 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long()
        probs = 0.0
        for m, w in zip(models, weights):
            logits = m(x)
            if use_tta:
                logits = 0.5 * (logits + m(torch.flip(x, dims=[-1])))
            probs = probs + w * F.softmax(logits.float(), dim=1)
        preds = probs.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return 1.0 - (correct / total)  # error = 1 - accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model specs: arch:ckpt_path[:weight], e.g. wrn28_4:best.pt:0.55 cct7_3x2:best.pt:0.45",
    )
    parser.add_argument("--data-dir", type=str, default="/content/data")
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tta", action="store_true", help="Enable horizontal flip TTA")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_models = []
    raw_weights = []
    parsed_specs = []

    for spec in args.models:
        arch, ckpt_path, weight = parse_model_spec(spec)
        m = build_model(arch, num_classes=10).to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        m.eval()
        loaded_models.append(m)
        raw_weights.append(weight)
        parsed_specs.append({"arch": arch, "ckpt": ckpt_path, "weight": weight})

    weight_sum = sum(raw_weights)
    weights = [w / weight_sum for w in raw_weights]
    for item, norm_w in zip(parsed_specs, weights):
        item["normalized_weight"] = round(norm_w, 4)

    results = {
        "models": parsed_specs,
        "severity": args.severity,
        "tta": args.tta,
        "errors": {},
    }

    num_workers = min(4, max(2, os.cpu_count() or 2))
    pin_memory = device.type == "cuda"

    # 1. Clean train & original test sets (raw [0, 1] tensors)
    train_ds = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=transforms.ToTensor())
    test_ds = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=transforms.ToTensor())
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    results["errors"]["train"] = evaluate_loader(loaded_models, weights, train_loader, device, args.tta)
    results["errors"]["original"] = evaluate_loader(loaded_models, weights, test_loader, device, args.tta)
    print(f"train error:    {results['errors']['train']:.4f}")
    print(f"original error: {results['errors']['original']:.4f}")
    print("-" * 40)

    # 2. All 15 CIFAR-10-C corruptions at SEVERITY=5 (one at a time to keep RAM low)
    c_errors = []
    for corr in CORRUPTIONS:
        x_c, y_c = load_cifar10c(10000, args.severity, args.data_dir, False, [corr])
        c_loader = DataLoader(TensorDataset(x_c, y_c), batch_size=args.batch_size, shuffle=False)
        err = evaluate_loader(loaded_models, weights, c_loader, device, args.tta)
        results["errors"][corr] = err
        c_errors.append(err)
        print(f"{corr:20s}: {err:.4f}")
        del x_c, y_c, c_loader
        gc.collect()

    avg_err = sum(c_errors) / len(c_errors)
    results["avg_cifar10c_error"] = avg_err
    results["category_errors"] = {
        cat: sum(results["errors"][c] for c in names) / len(names)
        for cat, names in CATEGORIES.items()
    }
    results["worst_3"] = sorted(
        [(corr, results["errors"][corr]) for corr in CORRUPTIONS],
        key=lambda kv: kv[1],
        reverse=True,
    )[:3]

    print("=" * 40)
    print(f"AVG CIFAR-10-C (Sev {args.severity}) ERROR: {avg_err:.4f}")
    for cat, val in results["category_errors"].items():
        print(f"  {cat:10s}: {val:.4f}")
    print("Worst 3 corruptions:")
    for corr, val in results["worst_3"]:
        print(f"  {corr:20s}: {val:.4f}")

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {args.out_json}")


if __name__ == "__main__":
    main()
