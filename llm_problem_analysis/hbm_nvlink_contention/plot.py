"""Recreate both panels of GPUWeaver Figure 3 from the bidirectional sweep."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIZES = [mib * 1024**2 for mib in (128, 256, 512, 1024, 2048, 4096)]


def read_sweep(path):
    """Require one measurement per cell so gaps never look like 0% loss."""
    cells = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            hbm = int(row["hbm_buf_bytes"])
            nvl = int(row["nvlink_buf_bytes"])
            if row["direction"] != "bidirectional" or hbm not in SIZES or nvl not in SIZES:
                continue
            if (hbm, nvl) in cells:
                raise ValueError(f"Duplicate size pair {(hbm, nvl)}")
            for metric in ("hbm", "nvlink"):
                isolated = float(row[f"{metric}_bw_isolated_GBs"])
                concurrent = float(row[f"{metric}_bw_contention_GBs"])
                loss = float(row[f"{metric}_degradation_pct"])
                if not (0 < isolated < math.inf and 0 < concurrent < math.inf):
                    raise ValueError(f"Invalid {metric} bandwidth at {(hbm, nvl)}")
                # Both bandwidths and percentages are rounded to two decimals.
                expected = 100 * (1 - concurrent / isolated)
                if not math.isclose(loss, expected, abs_tol=0.01):
                    raise ValueError(f"Inconsistent {metric} loss at {(hbm, nvl)}")
            cells[hbm, nvl] = row
    if len(cells) != len(SIZES) ** 2:
        raise ValueError(f"Expected a 6 x 6 bidirectional sweep, got {len(cells)} cells")
    return cells


def plot(cells, output):
    labels = [f"{size / 1024**3:g}" for size in SIZES]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, metric, cmap in [(ax1, "HBM", "Reds"), (ax2, "NVLink", "Oranges")]:
        # Use the recorded percentages to preserve Figure 3's integer labels.
        column = f"{metric.lower()}_degradation_pct"
        matrix = np.array([[float(cells[h, n][column]) for n in SIZES] for h in SIZES])
        peak = matrix.max()
        im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=max(peak, 1))
        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")
        ax.set_xticks(range(len(labels)), labels, fontsize=20)
        ax.set_yticks(range(len(labels)), labels, fontsize=20)
        ax.set_xlabel("NVLink Buffer Size (GB)", fontsize=22)
        ax.set_ylabel("HBM Buffer Size (GB)", fontsize=22)
        ax.set_title(f"{metric} Degradation %", fontsize=26, fontweight="bold", pad=55)
        for (i, j), value in np.ndenumerate(matrix):
            color = "white" if value > peak * 0.6 else "black"
            ax.text(j, i, f"{value:.0f}%", ha="center", va="center",
                    fontsize=16, fontweight="bold", color=color)
        fig.colorbar(im, ax=ax, shrink=0.85).ax.tick_params(labelsize=18)

    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Plotted {len(cells)} size pairs in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(read_sweep(args.csv), args.output)
