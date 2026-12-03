"""Plot passive and active heat diffusion timings from benchmark.csv."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    results = Path(__file__).resolve().parent / "results"
    with (results / "benchmark.csv").open(newline="") as source:
        timings = sorted(csv.DictReader(source), key=lambda row: int(row["threads"]))

    threads = [int(row["threads"]) for row in timings]
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot(threads, [float(row["passive_ms"]) for row in timings], "o-", label="Passive")
    ax.plot(threads, [float(row["active_ms"]) for row in timings], "s-", label="Active (dual)")
    ax.set_xticks(threads)
    ax.set(xlabel="OpenMP threads", ylabel="Time per pass (ms)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    output = results / "benchmark.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
