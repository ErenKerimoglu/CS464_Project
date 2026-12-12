"""Compare escnn D4/C8 and SmallCNN on synthetic batches at their configured resolutions."""
from __future__ import annotations

import argparse
import json
from statistics import median

import torch
from torch.nn.functional import cross_entropy

from galaxy.constants import CONFIGS_DIR, NUM_CLASSES
from galaxy.evaluation.predict import model_from_config
from galaxy.models import list_models
from galaxy.models.utils import count_params
from galaxy.utils.config import load_config

MODELS = ("small_cnn", "escnn_d4", "escnn_c8")


def benchmark(model, images, targets, warmup: int, repeats: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    elapsed = []
    for iteration in range(warmup + repeats):
        model.zero_grad(set_to_none=True)
        start.record()
        cross_entropy(model(images), targets).backward()
        end.record()
        end.synchronize()
        if iteration >= warmup:
            elapsed.append(start.elapsed_time(end))
    return median(elapsed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--counts-only", action="store_true", help="count parameters on CPU without GPU timing")
    args = parser.parse_args()
    if args.batch_size < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("batch size and repeats must be positive, and warmup must be non-negative")
    unavailable = sorted(set(args.models) - set(list_models()))
    if unavailable:
        parser.error(f"Unavailable models: {', '.join(unavailable)}. Install the equivariant extra.")
    if not args.counts_only and not torch.cuda.is_available():
        parser.error("GPU timing requires a CUDA-enabled PyTorch environment")

    torch.manual_seed(464)
    device = "cpu" if args.counts_only else "cuda"
    results = []
    for name in args.models:
        cfg = load_config(CONFIGS_DIR / "models" / f"{name}.yaml")
        model = model_from_config(cfg).to(device).train()
        size = model.input_size
        row = {"model": name, "input_size": size, "parameters": count_params(model)}
        if not args.counts_only:
            images = torch.randn(args.batch_size, 3, size, size, device=device)
            targets = torch.randint(NUM_CLASSES, (args.batch_size,), device=device)
            row["median_forward_backward_ms"] = round(benchmark(model, images, targets, args.warmup, args.repeats), 3)
            del images, targets
        results.append(row)
        del model

    details = {"torch": torch.__version__, "models": results}
    if not args.counts_only:
        details.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, dtype="float32",
                       batch_size=args.batch_size, warmup=args.warmup, repeats=args.repeats)
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
