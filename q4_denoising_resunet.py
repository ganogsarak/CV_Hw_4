#!/usr/bin/env python3
"""Question 4: Deep image denoising with ResUNet on 300_dataset.

This script:
1) Builds noisy samples on-the-fly for all required noise types/parameters.
2) Trains a ResUNet denoiser.
3) Supports resume/fine-tuning from a checkpoint.
4) Evaluates PSNR/SSIM per noise setting and overall.
5) Saves metrics and sample visualizations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
from torch.utils.data import DataLoader, Dataset

NOISE_PARAMS: Dict[str, Sequence[float]] = {
    "gaussian": (0.3, 0.5, 0.7),
    "salt_pepper": (0.01, 0.03, 0.05),
    "poisson": (30.0, 50.0, 70.0),
    "speckle": (0.04, 0.1, 0.2),
}

NOISE_LABELS = {
    "gaussian": "Gaussian",
    "salt_pepper": "SaltPepper",
    "poisson": "Poisson",
    "speckle": "Speckle",
}


@dataclass(frozen=True)
class NoiseSpec:
    name: str
    param: float

    def key(self) -> str:
        return f"{self.name}:{self.param:g}"


def list_noise_specs() -> List[NoiseSpec]:
    specs: List[NoiseSpec] = []
    for ntype, params in NOISE_PARAMS.items():
        for p in params:
            specs.append(NoiseSpec(ntype, float(p)))
    return specs


def add_gaussian_noise(img: torch.Tensor, sigma: float, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    noise = torch.randn(img.shape, generator=generator, dtype=img.dtype) * sigma
    noisy = img + noise
    return torch.clamp(noisy, 0.0, 1.0)


def add_salt_pepper_noise(img: torch.Tensor, ratio: float, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    if ratio <= 0:
        return img
    mask = torch.rand((1, img.shape[1], img.shape[2]), generator=generator, dtype=img.dtype)
    salt = mask < (ratio / 2.0)
    pepper = (mask >= (ratio / 2.0)) & (mask < ratio)
    noisy = torch.where(salt, torch.ones_like(img), img)
    noisy = torch.where(pepper, torch.zeros_like(noisy), noisy)
    return noisy


def add_poisson_noise(img: torch.Tensor, lam: float, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    lam = max(lam, 1e-6)
    scaled = torch.clamp(img, 0.0, 1.0) * lam
    noisy = torch.poisson(scaled, generator=generator) / lam
    return torch.clamp(noisy, 0.0, 1.0)


def add_speckle_noise(img: torch.Tensor, var: float, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    std = math.sqrt(max(var, 0.0))
    noise = torch.randn(img.shape, generator=generator, dtype=img.dtype) * std
    noisy = img + img * noise
    return torch.clamp(noisy, 0.0, 1.0)


def apply_noise(img: torch.Tensor, spec: NoiseSpec, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    if spec.name == "gaussian":
        return add_gaussian_noise(img, sigma=spec.param, generator=generator)
    if spec.name == "salt_pepper":
        return add_salt_pepper_noise(img, ratio=spec.param, generator=generator)
    if spec.name == "poisson":
        return add_poisson_noise(img, lam=spec.param, generator=generator)
    if spec.name == "speckle":
        return add_speckle_noise(img, var=spec.param, generator=generator)
    raise ValueError(f"Unsupported noise type: {spec.name}")


def pil_to_tensor_resized(path: Path, image_size: int) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if image_size > 0:
            im = im.resize((image_size, image_size), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor


def split_paths(
    all_paths: Sequence[Path],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    max_images: Optional[int],
) -> Tuple[List[Path], List[Path], List[Path]]:
    if not all_paths:
        raise ValueError("No images found in dataset.")

    rng = random.Random(seed)
    paths = list(all_paths)
    rng.shuffle(paths)

    if max_images is not None and max_images > 0 and max_images < len(paths):
        paths = paths[:max_images]

    n_total = len(paths)
    n_test = max(1, int(n_total * test_ratio))
    n_val = max(1, int(n_total * val_ratio))
    n_train = n_total - n_val - n_test

    if n_train < 1:
        raise ValueError("Split is too aggressive. Increase max_images or lower val/test ratios.")

    train = paths[:n_train]
    val = paths[n_train : n_train + n_val]
    test = paths[n_train + n_val :]
    return train, val, test


class LeafDenoiseDataset(Dataset):
    def __init__(
        self,
        paths: Sequence[Path],
        image_size: int,
        mode: str,
        noise_specs: Sequence[NoiseSpec],
        fixed_noise: Optional[NoiseSpec] = None,
        seed: int = 42,
    ) -> None:
        self.paths = list(paths)
        self.image_size = image_size
        self.mode = mode
        self.noise_specs = list(noise_specs)
        self.fixed_noise = fixed_noise
        self.seed = seed

        if self.mode not in {"train", "cycle", "fixed"}:
            raise ValueError(f"Invalid mode: {self.mode}")

    def __len__(self) -> int:
        return len(self.paths)

    def _choose_noise(self, idx: int) -> NoiseSpec:
        if self.mode == "fixed":
            if self.fixed_noise is None:
                raise ValueError("fixed_noise must be provided when mode='fixed'.")
            return self.fixed_noise
        if self.mode == "cycle":
            return self.noise_specs[idx % len(self.noise_specs)]
        # train: random noise for robustness to unseen/noisy conditions
        return random.choice(self.noise_specs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, float]:
        path = self.paths[idx]
        clean = pil_to_tensor_resized(path, self.image_size)

        if self.mode == "train":
            if random.random() < 0.5:
                clean = torch.flip(clean, dims=[2])
            if random.random() < 0.5:
                clean = torch.flip(clean, dims=[1])

        spec = self._choose_noise(idx)

        # Deterministic generator for non-train modes to stabilize validation/evaluation.
        gen: Optional[torch.Generator] = None
        if self.mode != "train":
            gen = torch.Generator()
            gen.manual_seed(self.seed + idx * 1009 + int(spec.param * 100))

        noisy = apply_noise(clean, spec=spec, generator=gen)
        return noisy, clean, spec.name, spec.param


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + identity
        out = self.act(out)
        return out


class ResUNet(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 3, base: int = 32) -> None:
        super().__init__()

        self.enc1 = ResidualBlock(in_ch, base)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResidualBlock(base, base * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResidualBlock(base * 2, base * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ResidualBlock(base * 4, base * 8)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = ResidualBlock(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = ResidualBlock(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ResidualBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ResidualBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ResidualBlock(base * 2, base)

        self.out_conv = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b = self.bottleneck(self.pool4(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        out = torch.sigmoid(self.out_conv(d1))
        return out


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    losses: List[float] = []
    for noisy, clean, _, _ in loader:
        noisy = noisy.to(device)
        clean = clean.to(device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(noisy)
        loss = criterion(pred, clean)
        loss.backward()
        optimizer.step()

        losses.append(float(loss.detach().cpu().item()))
    return float(np.mean(losses)) if losses else float("inf")


@torch.no_grad()
def validate_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    losses: List[float] = []
    for noisy, clean, _, _ in loader:
        noisy = noisy.to(device)
        clean = clean.to(device)
        pred = model(noisy)
        loss = criterion(pred, clean)
        losses.append(float(loss.detach().cpu().item()))
    return float(np.mean(losses)) if losses else float("inf")


def to_numpy_image(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)


@torch.no_grad()
def evaluate_for_spec(
    model: nn.Module,
    paths: Sequence[Path],
    image_size: int,
    spec: NoiseSpec,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    seed: int,
) -> Dict[str, float]:
    dataset = LeafDenoiseDataset(
        paths=paths,
        image_size=image_size,
        mode="fixed",
        noise_specs=[spec],
        fixed_noise=spec,
        seed=seed,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

    model.eval()
    psnr_vals: List[float] = []
    ssim_vals: List[float] = []

    for noisy, clean, _, _ in loader:
        pred = model(noisy.to(device)).cpu()

        for i in range(pred.shape[0]):
            pred_np = to_numpy_image(torch.clamp(pred[i], 0.0, 1.0))
            clean_np = to_numpy_image(clean[i])
            p = compute_psnr(clean_np, pred_np, data_range=1.0)
            s = compute_ssim(clean_np, pred_np, data_range=1.0, channel_axis=-1)
            psnr_vals.append(float(p))
            ssim_vals.append(float(s))

    return {
        "noise_type": spec.name,
        "param": spec.param,
        "psnr": float(np.mean(psnr_vals)) if psnr_vals else float("nan"),
        "ssim": float(np.mean(ssim_vals)) if ssim_vals else float("nan"),
        "num_samples": len(psnr_vals),
    }


@torch.no_grad()
def save_preview_images(
    model: nn.Module,
    test_paths: Sequence[Path],
    image_size: int,
    out_dir: Path,
    device: torch.device,
    seed: int,
) -> None:
    if not test_paths:
        return

    # Lazy import so training/evaluation can run even when matplotlib is unavailable.
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    preview_specs = [NoiseSpec("gaussian", 0.5), NoiseSpec("salt_pepper", 0.03), NoiseSpec("poisson", 50.0), NoiseSpec("speckle", 0.1)]
    sample_path = test_paths[0]

    clean = pil_to_tensor_resized(sample_path, image_size)
    model.eval()

    for i, spec in enumerate(preview_specs):
        gen = torch.Generator().manual_seed(seed + i * 123)
        noisy = apply_noise(clean, spec, generator=gen)
        den = model(noisy.unsqueeze(0).to(device)).squeeze(0).cpu().clamp(0.0, 1.0)

        clean_np = to_numpy_image(clean)
        noisy_np = to_numpy_image(noisy)
        den_np = to_numpy_image(den)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(noisy_np)
        axes[0].set_title(f"Noisy ({NOISE_LABELS[spec.name]} {spec.param:g})")
        axes[1].imshow(den_np)
        axes[1].set_title("Denoised")
        axes[2].imshow(clean_np)
        axes[2].set_title("Clean")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"preview_{spec.name}_{spec.param:g}.png", dpi=140)
        plt.close(fig)


def save_metrics_csv(rows: Sequence[Dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["noise_type", "param", "psnr", "ssim", "num_samples"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Question 4: Denoising with ResUNet")
    parser.add_argument("--data-dir", type=str, default="300_dataset", help="Path to dataset root")
    parser.add_argument("--output-dir", type=str, default="q4_outputs", help="Directory for checkpoints/results")
    parser.add_argument("--image-size", type=int, default=256, help="Resize images to this square size")
    parser.add_argument("--max-images", type=int, default=1200, help="Use first N shuffled images (<=0 means all)")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume/fine-tune")
    parser.add_argument("--finetune", action="store_true", help="Load model weights but reset optimizer/epoch")
    parser.add_argument("--save-previews", action="store_true", help="Save noisy/denoised preview images")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    data_dir = Path(args.data_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    ckpt_dir = out_dir / "checkpoints"
    vis_dir = out_dir / "visuals"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_paths = sorted(data_dir.rglob("*.jpg"))
    if not all_paths:
        raise FileNotFoundError(f"No JPG files found in: {data_dir}")

    max_images = None if args.max_images <= 0 else args.max_images
    train_paths, val_paths, test_paths = split_paths(
        all_paths=all_paths,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        max_images=max_images,
    )

    specs = list_noise_specs()
    device = choose_device(args.device)

    print(f"Device: {device}")
    print(f"Images -> train: {len(train_paths)}, val: {len(val_paths)}, test: {len(test_paths)}")
    print(f"Image size: {args.image_size}x{args.image_size}")
    print(f"Noise specs: {len(specs)} settings")

    train_ds = LeafDenoiseDataset(
        paths=train_paths,
        image_size=args.image_size,
        mode="train",
        noise_specs=specs,
        seed=args.seed,
    )
    val_ds = LeafDenoiseDataset(
        paths=val_paths,
        image_size=args.image_size,
        mode="cycle",
        noise_specs=specs,
        seed=args.seed + 111,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    model = ResUNet(base=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.L1Loss()

    start_epoch = 0
    best_val = float("inf")

    if args.resume:
        ckpt_path = Path(args.resume).expanduser().resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded checkpoint model from: {ckpt_path}")

        if not args.finetune:
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            best_val = float(ckpt.get("best_val", float("inf")))
            print(f"Resuming training from epoch {start_epoch}")
        else:
            print("Fine-tune mode: optimizer state reset.")

    history: List[Dict[str, float]] = []
    train_start = time.time()

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate_loss(model, val_loader, criterion, device)

        epoch_time = time.time() - t0
        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"train_loss={train_loss:.5f} val_loss={val_loss:.5f} time={epoch_time:.1f}s"
        )

        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "epoch_sec": epoch_time,
        }
        history.append(row)

        last_ckpt = ckpt_dir / "last.pt"
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_val": best_val,
                "args": vars(args),
            },
            last_ckpt,
        )

        if val_loss < best_val:
            best_val = val_loss
            best_ckpt = ckpt_dir / "best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_val": best_val,
                    "args": vars(args),
                },
                best_ckpt,
            )
            print(f"  -> best checkpoint updated: {best_ckpt}")

    train_total = time.time() - train_start

    best_ckpt_path = ckpt_dir / "best.pt"
    if best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(best_ckpt["model"])
        print(f"Loaded best checkpoint for evaluation: {best_ckpt_path}")
    else:
        print("Best checkpoint not found, evaluating current model.")

    metrics_rows: List[Dict[str, float]] = []
    all_psnr: List[float] = []
    all_ssim: List[float] = []

    for spec in specs:
        res = evaluate_for_spec(
            model=model,
            paths=test_paths,
            image_size=args.image_size,
            spec=spec,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            seed=args.seed + 2026,
        )
        metrics_rows.append(res)
        all_psnr.append(res["psnr"])
        all_ssim.append(res["ssim"])
        print(
            f"Eval {spec.key():<20} "
            f"PSNR={res['psnr']:.3f} SSIM={res['ssim']:.4f} samples={int(res['num_samples'])}"
        )

    overall = {
        "overall_psnr": float(np.mean(all_psnr)) if all_psnr else float("nan"),
        "overall_ssim": float(np.mean(all_ssim)) if all_ssim else float("nan"),
    }

    save_metrics_csv(metrics_rows, out_dir / "metrics_per_noise.csv")
    if args.save_previews:
        save_preview_images(
            model=model,
            test_paths=test_paths,
            image_size=args.image_size,
            out_dir=vis_dir,
            device=device,
            seed=args.seed,
        )

    with (out_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    summary = {
        "train_time_sec": train_total,
        "best_val_loss": best_val,
        "overall": overall,
        "splits": {
            "train": len(train_paths),
            "val": len(val_paths),
            "test": len(test_paths),
        },
        "device": str(device),
    }

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n===== Final Summary =====")
    print(f"Overall PSNR: {overall['overall_psnr']:.3f}")
    print(f"Overall SSIM: {overall['overall_ssim']:.4f}")
    print(f"Best val loss: {best_val:.5f}")
    print(f"Outputs saved in: {out_dir}")


if __name__ == "__main__":
    main()
