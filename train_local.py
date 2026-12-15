"""Train a compact Spire Zero run-value model using the local CUDA device."""

import sys
import os
from pathlib import Path

import torch

import local_batches

MODEL_SIZES = {
    "small": (16, 48, 96),
    "medium": (32, 80, 160),
    "large": (48, 128, 256),
    "macro-12mb": (48, 128, 992),
}


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Run with the project's CUDA-enabled PyTorch environment.")
    print(f"CUDA training: {torch.cuda.get_device_name()}", flush=True)
    torch.set_num_threads(2)

    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "spire-zero" / "learn"))
    sys.modules.setdefault("sts2_batch", local_batches)

    from v import net, train

    size = os.environ.get("STS2_LOCAL_MODEL_SIZE", "small")
    if size not in MODEL_SIZES:
        raise SystemExit(f"STS2_LOCAL_MODEL_SIZE must be one of: {', '.join(MODEL_SIZES)}")
    net.Net.DIM, net.Net.HIDDEN, net.Net.BODY = MODEL_SIZES[size]
    print(f"Model size: {size} ({MODEL_SIZES[size]})", flush=True)
    train.script()


if __name__ == "__main__":
    main()
