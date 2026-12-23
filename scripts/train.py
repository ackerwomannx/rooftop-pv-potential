"""
Train or fine-tune one architecture, with one or more seeds.

Base training (from public pre-trained weights):
    python scripts/train.py --arch yolo --data data/christchurch-rooftops/data.yaml --out runs/base/yolo

Fine-tuning on your own area (from your base weights, one run per seed: seed N starts from
the base weights of seed N, found as <base>/seed<N>/weights/best.pt):
    python scripts/train.py --arch yolo --data data/porto-alegre-rooftops-maxar/data.yaml \
        --init runs/base/yolo --finetune --out runs/finetune/yolo --seeds 0 1 2

Each seed writes to <out>/seed<N>/. With a test split in data.yaml, the best checkpoint is
then scored on it with the common protocol (scripts/evaluate.py) and <out>/metrics.json gets
the per-seed values and their mean and standard deviation.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rooftops.data import load_data_yaml, split_dirs  # noqa: E402
from rooftops.evaluation import evaluate  # noqa: E402
from rooftops.models import ARCHITECTURES, Segmenter  # noqa: E402
from rooftops.training import aggregate, save_json, train_unet, train_yolo  # noqa: E402


def init_weights(init: str | None, seed: int) -> str | None:
    """A .pt file is used as is; a folder is read as a run of this script: <init>/seed<N>/weights/best.pt."""
    if init is None or init.endswith(".pt"):
        return init
    path = os.path.join(init, f"seed{seed}", "weights", "best.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no base weights for seed {seed}: {path}")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True, choices=ARCHITECTURES)
    ap.add_argument("--data", required=True, help="data.yaml of the dataset")
    ap.add_argument("--out", required=True, help="output folder; each seed goes to <out>/seed<N>")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--init", help="weights to start from: a .pt file, or a folder of seed runs")
    ap.add_argument("--finetune", action="store_true", help="fine-tuning defaults: imgsz 384, lr 0.0005")
    ap.add_argument("--imgsz", type=int, help="input size (default 320, or 384 with --finetune)")
    ap.add_argument("--lr", type=float, help="initial learning rate (default 0.002, or 0.0005 with --finetune)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1, help="data loader processes (raise if you have the RAM)")
    a = ap.parse_args()

    imgsz = a.imgsz or (384 if a.finetune else 320)
    lr = a.lr or (0.0005 if a.finetune else 0.002)
    has_test = "test" in load_data_yaml(a.data)["splits"]

    runs = {}
    for seed in a.seeds:
        out = os.path.join(a.out, f"seed{seed}")
        kwargs = dict(data=a.data, out_dir=out, seed=seed, imgsz=imgsz, lr=lr, epochs=a.epochs, patience=a.patience,
                      batch=a.batch, init=init_weights(a.init, seed), workers=a.workers)
        print(f"\n=== {a.arch}, seed {seed}, imgsz {imgsz}, lr {lr}, init {kwargs['init'] or 'pre-trained'} ===")
        best = train_yolo(**kwargs) if a.arch == "yolo" else train_unet(a.arch, **kwargs)
        if has_test:
            image_dir, label_dir, _ = split_dirs(a.data, "test")
            runs[seed] = evaluate(Segmenter(a.arch, best, imgsz), image_dir, label_dir)
            print(f"[seed {seed}] test: " + "  ".join(f"{k} {v:.3f}" for k, v in runs[seed].items()
                                                     if isinstance(v, float)))
    if runs:
        result = {"arch": a.arch, "data": os.path.abspath(a.data), "imgsz": imgsz, "lr": lr, "split": "test",
                  "seeds": {str(s): m for s, m in runs.items()}, "summary": aggregate(list(runs.values()))}
        save_json(result, os.path.join(a.out, "metrics.json"))
        print("\nTest, mean +/- SD over seeds: " + "  ".join(
            f"{k} {v['mean']:.3f}+/-{v['std']:.3f}" for k, v in result["summary"].items()
            if k not in ("images", "instances")))


if __name__ == "__main__":
    main()
