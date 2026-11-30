#!/usr/bin/env python3
"""Plot optimization losses and fitted lid speed from cavityDual's history.csv."""

import argparse
import csv
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "history", nargs="?", type=Path,
        default=Path(__file__).resolve().parent / "results/dualSim/history.csv",
        help="history CSV (default: this script's results/dualSim/history.csv)",
    )
    parser.add_argument("--output", type=Path, help="output image (default: beside history.csv)")
    parser.add_argument("--reference-speed", type=float, help="optional reference lid-speed line")
    parser.add_argument("--show", action="store_true", help="also open an interactive plot")
    args = parser.parse_args()

    columns = ("iteration", "lid_speed", "loss", "velocity_loss", "pressure_loss")
    try:
        with args.history.open(newline="") as stream:
            reader = csv.DictReader(stream)
            missing = set(columns) - set(reader.fieldnames or [])
            if missing:
                raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
            rows = [{key: float(row[key]) for key in columns} for row in reader]
        if not rows or not all(math.isfinite(value) for row in rows for value in row.values()):
            raise ValueError("History must contain finite numeric data")
        if any(row[key] < 0 for row in rows for key in columns[2:]):
            raise ValueError("Loss values must be nonnegative")
        if args.reference_speed is not None and not math.isfinite(args.reference_speed):
            raise ValueError("Reference speed must be finite")
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iterations = [row["iteration"] for row in rows]
    speeds = [row["lid_speed"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for key, label in (("loss", "Total"), ("velocity_loss", "Velocity"),
                       ("pressure_loss", "Pressure")):
        axes[0].plot(iterations, [row[key] for row in rows], marker="o", markersize=3, label=label)
    # Linear scaling preserves zero losses without clipping or log-scale warnings.
    if all(row[key] > 0 for row in rows for key in columns[2:]):
        axes[0].set_yscale("log")
    axes[0].set(title="Loss", xlabel="Optimization iteration", ylabel="Loss")
    axes[0].legend()

    axes[1].plot(iterations, speeds, "o-", markersize=4, label="Fitted lid speed")
    if args.reference_speed is not None:
        axes[1].axhline(args.reference_speed, color="black", linestyle="--", label="Reference speed")
    axes[1].set(title=f"Final fitted speed = {speeds[-1]:.6g}",
                xlabel="Optimization iteration", ylabel="Lid speed")
    axes[1].legend()
    for axis in axes:
        axis.grid(True, which="both", alpha=0.25)
    output = args.output or args.history.with_name("history.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    print(f"Saved {output.resolve()}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
