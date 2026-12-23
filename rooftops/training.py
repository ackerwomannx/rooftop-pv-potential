"""
Training and fine-tuning. The same function covers both: fine-tuning is training that starts
from your own weights (`init`) instead of the public pre-trained ones, usually with a lower
learning rate.

Defaults reproduce the thesis protocol, shared by the three architectures: batch 4, AdamW,
fp32, up to 100 epochs with early stopping (patience 15), checkpoint chosen on validation.
Base training: imgsz 320, lr 0.002. Fine-tuning: imgsz 384, lr 0.0005.

Runs resume from their last checkpoint if interrupted: run the same command again.
"""
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import BinaryMaskDataset, load_data_yaml
from .models import DEVICE, build_unet, encoder_of


def set_seed(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def train_yolo(data: str, out_dir: str, seed: int, imgsz: int, lr: float, epochs: int, patience: int,
               batch: int, init: str | None, workers: int) -> str:
    """Returns the path of the best weights. `init`: weights to start from (default yolo26n-seg.pt)."""
    from ultralytics import YOLO

    project, name = os.path.split(os.path.abspath(out_dir))
    data = resolved_yaml(data, out_dir)
    last = os.path.join(out_dir, "weights", "last.pt")
    if os.path.exists(last) and not os.path.exists(os.path.join(out_dir, "weights", "done")):
        YOLO(last).train(resume=True)
    elif not os.path.exists(os.path.join(out_dir, "weights", "done")):
        YOLO(init or "yolo26n-seg.pt").train(
            data=os.path.abspath(data), epochs=epochs, patience=patience, amp=False, seed=seed, imgsz=imgsz,
            batch=batch, optimizer="AdamW", lr0=lr, workers=workers, project=project, name=name,
            exist_ok=True, plots=True, device=0 if DEVICE == "cuda" else "cpu")
    open(os.path.join(out_dir, "weights", "done"), "w").close()
    return os.path.join(out_dir, "weights", "best.pt")


def resolved_yaml(data: str, out_dir: str) -> str:
    """Copy of data.yaml with absolute split folders. Ultralytics resolves a relative `path`
    against the working directory, not against the file, so the original only works when run
    from the dataset folder."""
    import yaml

    cfg = load_data_yaml(data)
    out = {k: v for k, v in cfg["splits"].items()}
    out["names"] = cfg["names"] or ["rooftop"]
    out["nc"] = len(out["names"])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "data_resolved.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(out, f)
    return path


@torch.no_grad()
def pixel_scores(model, loader, threshold: float = 0.5) -> dict:
    model.eval()
    tp = fp = fn = 0.0
    for images, masks in loader:
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        pred = (torch.sigmoid(model(images)) > threshold).float()
        tp += (pred * masks).sum().item()
        fp += (pred * (1 - masks)).sum().item()
        fn += ((1 - pred) * masks).sum().item()
    return {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
            "dice": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0}


def train_unet(arch: str, data: str, out_dir: str, seed: int, imgsz: int, lr: float, epochs: int, patience: int,
               batch: int, init: str | None, workers: int) -> str:
    """Dice + BCE loss; the checkpoint with the best validation pixel IoU is kept."""
    import segmentation_models_pytorch as smp

    generator = set_seed(seed)
    train_ds = BinaryMaskDataset(data, "train", imgsz)
    val_ds = BinaryMaskDataset(data, "val", imgsz)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=workers)

    model = build_unet(encoder_of(arch), pretrained=init is None).to(DEVICE)
    if init:
        model.load_state_dict(torch.load(init, map_location=DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    dice, bce = smp.losses.DiceLoss(mode="binary", from_logits=True), torch.nn.BCEWithLogitsLoss()

    os.makedirs(os.path.join(out_dir, "weights"), exist_ok=True)
    best_path = os.path.join(out_dir, "weights", "best.pt")
    last_path = os.path.join(out_dir, "weights", "last.pt")
    log_path = os.path.join(out_dir, "results.csv")

    start, best_iou, stale, elapsed = 1, -1.0, 0, 0.0
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=DEVICE)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start, best_iou, stale, elapsed = ck["epoch"] + 1, ck["best_iou"], ck["stale"], ck["elapsed_s"]
        print(f"[{arch} seed {seed}] resuming after epoch {ck['epoch']} (best val IoU {best_iou:.3f})")
        if stale >= patience:
            start = epochs + 1

    with open(log_path, "a" if start > 1 else "w") as log:
        if start == 1:
            log.write("epoch,time_s,train_loss,val_precision,val_recall,val_iou,val_dice\n")
        for epoch in range(start, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            total = 0.0
            for images, masks in train_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                optimizer.zero_grad()
                logits = model(images)
                loss = dice(logits, masks) + bce(logits, masks)
                loss.backward()
                optimizer.step()
                total += loss.item() * images.size(0)
            m = pixel_scores(model, val_loader)
            elapsed += time.perf_counter() - t0
            print(f"[{arch} seed {seed}] epoch {epoch}/{epochs}  loss {total / len(train_ds):.4f}  "
                  f"val IoU {m['iou']:.3f}  Dice {m['dice']:.3f}")
            log.write(f"{epoch},{elapsed:.1f},{total / len(train_ds):.6f},{m['precision']:.6f},"
                      f"{m['recall']:.6f},{m['iou']:.6f},{m['dice']:.6f}\n")
            log.flush()
            if m["iou"] > best_iou:
                best_iou, stale = m["iou"], 0
                torch.save(model.state_dict(), best_path)
            else:
                stale += 1
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                        "best_iou": best_iou, "stale": stale, "elapsed_s": elapsed}, last_path)
            if stale >= patience:
                print(f"[{arch} seed {seed}] early stopping at epoch {epoch}")
                break
    plot_unet_log(log_path)
    return best_path


def plot_unet_log(log_path: str):
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(log_path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(df["epoch"], df["train_loss"])
    axes[0].set(xlabel="epoch", ylabel="train loss (Dice + BCE)")
    for col in ("val_iou", "val_dice", "val_precision", "val_recall"):
        axes[1].plot(df["epoch"], df[col], label=col.removeprefix("val_"))
    axes[1].set(xlabel="epoch", ylabel="validation (pixel)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(log_path), "results.png"), dpi=120)
    plt.close(fig)


def aggregate(runs: list[dict]) -> dict:
    """Mean and sample standard deviation of each metric over seeds."""
    out = {}
    for key in runs[0]:
        if isinstance(runs[0][key], (int, float)):
            v = [r[key] for r in runs]
            out[key] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                        "values": v}
    return out


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
