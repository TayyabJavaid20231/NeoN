# SPDX-License-Identifier: MIT

"""Plot passive and dual heat diffusion times by MPI rank count."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    results = Path(__file__).resolve().parent / "results"
    source_path = results / "benchmark.csv"
    try:
        with source_path.open(newline="") as source:
            timings = sorted(
                (int(row["ranks"]), float(row["passive_ms"]), float(row["active_ms"]))
                for row in csv.DictReader(source)
            )
    except FileNotFoundError:
        raise SystemExit(f"Missing {source_path}. Run bash run.sh benchmark first.")
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Invalid timing data in {source_path}: {error}")
    if not timings:
        raise SystemExit(f"No timing rows in {source_path}. Run bash run.sh benchmark first.")

    ranks, passive_ms, active_ms = zip(*timings)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot(ranks, passive_ms, "o-", label="Passive")
    ax.plot(ranks, active_ms, "s-", label="Dual")
    ax.set_xticks(ranks)
    ax.set(xlabel="MPI ranks", ylabel="Time per pass (ms)", ylim=(0, None))
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    output = results / "benchmark.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
