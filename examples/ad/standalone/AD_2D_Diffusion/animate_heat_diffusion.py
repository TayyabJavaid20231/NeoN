#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""Animate steady reference/optimization temperatures from the heat example.

From this folder:
    python3 animate_heat_diffusion.py
    python3 animate_heat_diffusion.py --fps 1 --output results/heat_diffusion.mp4

Requires numpy, matplotlib, and Pillow. MP4 additionally requires ffmpeg.
The default input is this script's results/ directory; output defaults to
results/heat_diffusion.gif. Frames represent optimization iterates, not time.
"""

import argparse
import csv
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")  # Saving animations also works on cluster/login nodes without a display.
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter, writers
import numpy as np


def read_rows(path, required):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing required columns {sorted(required)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: CSV file has no data")
    return rows


def read_grid(path, temperature_column):
    """Reconstruct the complete uniform grid using i,j, independent of row order."""
    rows = read_rows(path, {"i", "j", "x", "y", temperature_column})
    try:
        indices = [(int(row["i"]), int(row["j"])) for row in rows]
        values = np.array(
            [(float(row["x"]), float(row["y"]), float(row[temperature_column])) for row in rows]
        )
    except (ValueError, TypeError) as error:
        raise ValueError(f"{path}: invalid grid indices or temperature data") from error
    if not np.isfinite(values).all() or any(i < 0 or j < 0 for i, j in indices):
        raise ValueError(f"{path}: non-finite data or negative grid indices")
    nx = max(i for i, _ in indices) + 1
    ny = max(j for _, j in indices) + 1
    if nx < 2 or ny < 2 or nx * ny != len(rows) or len(set(indices)) != len(rows):
        raise ValueError(f"{path}: expected a complete 2D grid with unique cells")
    grid = np.empty((ny, nx, 3))
    for (i, j), value in zip(indices, values):
        grid[j, i] = value
    x = grid[0, :, 0]
    y = grid[:, 0, 1]
    if not np.allclose(grid[:, :, 0], x[None, :]) or not np.allclose(
        grid[:, :, 1], y[:, None]
    ):
        raise ValueError(f"{path}: coordinates do not describe a Cartesian grid")
    dx, dy = x[1] - x[0], y[1] - y[0]
    if dx <= 0 or dy <= 0 or not np.allclose(np.diff(x), dx) or not np.allclose(np.diff(y), dy):
        raise ValueError(f"{path}: expected increasing, uniformly spaced cell centres")
    return x, y, grid[:, :, 2]


def load_case(directory):
    x, y, reference = read_grid(directory / "reference.csv", "T_reference")
    history_path = directory / "history.csv"
    history = {}
    for row in read_rows(history_path, {"iteration", "k", "loss"}):
        try:
            iteration, k, loss = int(row["iteration"]), float(row["k"]), float(row["loss"])
        except (ValueError, TypeError) as error:
            raise ValueError(f"{history_path}: invalid iteration, conductivity, or loss") from error
        if iteration < 0 or iteration in history or not math.isfinite(k) or k <= 0:
            raise ValueError(f"{history_path}: duplicate/invalid iteration or conductivity")
        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f"{history_path}: invalid loss")
        history[iteration] = (k, loss)

    files = {}
    for path in directory.glob("active_*.csv"):
        suffix = path.stem.removeprefix("active_")
        if not suffix.isdigit():
            raise ValueError(f"{path}: invalid active-frame filename")
        iteration = int(suffix)
        if iteration in files:
            raise ValueError(f"{directory}: duplicate active frame {iteration}")
        files[iteration] = path
    if set(files) != set(history):
        raise ValueError(f"{directory}: active CSV files and history iterations do not match")

    frames = []
    for iteration in sorted(files):
        fx, fy, temperature = read_grid(files[iteration], "T")
        if temperature.shape != reference.shape or not np.allclose(fx, x) or not np.allclose(fy, y):
            raise ValueError(f"{files[iteration]}: grid differs from the reference")
        k, loss = history[iteration]
        frames.append((iteration, k, loss, temperature))

    parameters_path = directory / "parameters.csv"
    parameters = {
        row["parameter"]: row["value"]
        for row in read_rows(parameters_path, {"parameter", "value"})
    }
    try:
        reference_k = float(parameters["reference_k"])
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(f"{parameters_path}: missing or invalid reference_k") from error
    if not math.isfinite(reference_k) or reference_k <= 0:
        raise ValueError(f"{parameters_path}: reference_k must be finite and positive")
    extent = (x[0] - (x[1] - x[0]) / 2, x[-1] + (x[1] - x[0]) / 2,
              y[0] - (y[1] - y[0]) / 2, y[-1] + (y[1] - y[0]) / 2)
    return reference, reference_k, extent, frames


def make_animation(reference, reference_k, extent, frames, fps):
    # One fixed temperature scale across both panels AND every iteration.
    vmin = min(reference.min(), *(frame[3].min() for frame in frames))
    vmax = max(reference.max(), *(frame[3].max() for frame in frames))
    if vmin == vmax:
        vmax = vmin + 1
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    # Fixed axes positions prevent changing titles from moving the reference panel.
    figure.subplots_adjust(left=0.065, right=0.88, bottom=0.12, top=0.80, wspace=0.30)
    settings = dict(origin="lower", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax,
                    interpolation="nearest", aspect="equal")
    reference_image = axes[0].imshow(reference, **settings)
    axes[0].set_title(f"Passive reference (fixed)\nk = {reference_k:.6g}")
    active_image = axes[1].imshow(frames[0][3], **settings)
    for axis in axes:
        axis.set_xlabel("x")
        axis.set_ylabel("y")
    title = axes[1].set_title("")
    figure.suptitle("Steady heat diffusion: conductivity optimization")
    colorbar_axis = figure.add_axes((0.91, 0.18, 0.018, 0.58))
    figure.colorbar(reference_image, cax=colorbar_axis, label="Temperature")

    def update(index):
        iteration, k, loss, temperature = frames[index]
        active_image.set_data(temperature)
        title.set_text(f"Active solution: iteration {iteration}\nk = {k:.6g}, loss = {loss:.2e}")
        # The reference image is never modified.
        return active_image, title

    animation = FuncAnimation(figure, update, frames=len(frames), interval=1000 / fps,
                              blit=False, repeat=True)
    return figure, animation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="?", type=Path, default=Path(__file__).resolve().parent / "results",
                        help="directory containing the simulation CSV files (default: script's results/)")
    parser.add_argument("--output", type=Path, help="output .gif or .mp4 (default: RESULTS/heat_diffusion.gif)")
    parser.add_argument("--fps", type=float, default=2, help="animation frames per second (default: 2)")
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and positive")
    output = args.output or args.results / "heat_diffusion.gif"
    extension = output.suffix.lower()
    if extension not in {".gif", ".mp4"}:
        parser.error("--output must end in .gif or .mp4")
    if extension == ".mp4" and not writers.is_available("ffmpeg"):
        parser.error("MP4 requires ffmpeg on PATH; install ffmpeg or choose a .gif output")
    try:
        reference, reference_k, extent, frames = load_case(args.results)
        figure, animation = make_animation(reference, reference_k, extent, frames, args.fps)
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            writer = PillowWriter(fps=args.fps) if extension == ".gif" else FFMpegWriter(fps=args.fps)
            animation.save(output, writer=writer, dpi=110)
        finally:
            plt.close(figure)
    except (OSError, ValueError, csv.Error, RuntimeError) as error:
        print(f"Animation failed: {error}", file=sys.stderr)
        return 1
    print(f"Saved {len(frames)} frames at {args.fps:g} fps: {output.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
