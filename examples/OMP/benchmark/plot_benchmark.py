#!/usr/bin/env python3
"""Plot the passive and active timings from benchmark.csv."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PHASES = ("assembly", "solve", "total")
PASSES = (("passive", "#17658a", "o"), ("active", "#b44b20", "s"))


def read_benchmark(path):
    columns = [f"{mode}_{phase}_ms" for mode, _, _ in PASSES for phase in PHASES]
    rows = {}
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        missing = [column for column in ("omp_threads", *columns) if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
        for line, row in enumerate(reader, start=2):
            try:
                threads = int(row["omp_threads"])
                timings = {column: float(row[column]) for column in columns}
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line}: invalid thread count or timing") from error
            if threads < 1 or threads in rows:
                raise ValueError(f"{path}:{line}: expected a unique positive thread count")
            if any(not math.isfinite(value) or value < 0 for value in timings.values()):
                raise ValueError(f"{path}:{line}: timings must be finite and nonnegative")
            rows[threads] = timings
    if not rows:
        raise ValueError(f"{path} contains no measurements")
    return rows


def plot_benchmark(rows, output):
    threads = sorted(rows)
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    try:
        figure.suptitle("Dual-value heat diffusion benchmark", fontsize=16)
        figure.subplots_adjust(left=0.07, right=0.98, bottom=0.19, top=0.74, wspace=0.38)
        for axis, phase in zip(axes, PHASES):
            for mode, color, marker in PASSES:
                times = [rows[count][f"{mode}_{phase}_ms"] for count in threads]
                axis.plot(threads, times, label=mode.capitalize(), color=color, marker=marker, linewidth=1.8)
            axis.set_title(phase.capitalize())
            axis.set_xticks(threads, [str(count) for count in threads])
            axis.set(xlabel="OpenMP threads", ylabel="Time (ms)", ylim=(0, None))
            axis.spines[["right", "top"]].set_visible(False)
            axis.grid(axis="y", alpha=0.25)

        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.9), ncol=2, frameon=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=160)
    finally:
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("benchmark.csv"))
    parser.add_argument("-o", "--output", type=Path, help="plot path (default: PNG next to the CSV)")
    args = parser.parse_args()
    output = args.output or args.csv.with_suffix(".png")
    try:
        plot_benchmark(read_benchmark(args.csv), output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not plot benchmark: {error}\n")
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
