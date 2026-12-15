"""Export the most confident classification errors and a central-crop review grid."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from galaxy.analysis.plotting import save_fig, set_style
from galaxy.constants import CLASS_NAMES, CLASS_SHORT, PROCESSED_IMAGES
from galaxy.evaluation.results import load_preds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=PROCESSED_IMAGES)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    predictions = load_preds(args.run_dir, "test")
    probabilities = predictions["probs"]
    labels = predictions["y_true"]
    indices = predictions["orig_index"]
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    errors = np.flatnonzero(predicted != labels)
    order = np.lexsort((indices[errors], -confidence[errors]))
    selected = errors[order[:20]]
    if len(selected) != 20:
        parser.error("The selected run must have at least 20 test errors.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    images = np.load(args.images, mmap_mode="r")
    set_style()
    figure = Figure(figsize=(11, 9), layout="constrained")
    axes = figure.subplots(4, 5).ravel()
    with (args.out_dir / "confident_errors.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["rank", "orig_index", "true_class", "predicted_class", "confidence"])
        for rank, (ax, point) in enumerate(zip(axes, selected, strict=True), start=1):
            index = int(indices[point])
            truth, guess = int(labels[point]), int(predicted[point])
            writer.writerow([rank, index, CLASS_NAMES[truth], CLASS_NAMES[guess], f"{confidence[point]:.6f}"])
            ax.imshow(images[index, 38:218, 38:218])
            ax.set_title(
                f"{rank} · {confidence[point]:.1%}\n{CLASS_SHORT[truth]} → {CLASS_SHORT[guess]}",
                fontsize=8,
            )
            ax.set_axis_off()
    save_fig(figure, args.out_dir / "confident_errors")


if __name__ == "__main__":
    main()
