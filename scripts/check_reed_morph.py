#!/usr/bin/env python3
"""Measure how well the reed morph holds its pitch, point by point.

Calibrates the correction, then plays held notes across the whole bore and reed
plane with and without it, on the calibration grid and between its nodes. Every
reading goes into a CSV; the summary counts silent and unsteady notes rather
than leaving them out.

Usage::

    python scripts/check_reed_morph.py [--points 9] [--out reed-morph.csv]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trombolese import (  # noqa: E402
    Controls,
    Trombolese,
    Voice,
    compensate_reed_morph,
    pitch_neutral,
    sounding_pitch,
    tune_to_waveguide,
)
from trombolese.pitch import cents  # noqa: E402


def measure(job):
    instrument, correction, rate, pressure, lip, alpha, beta = job
    voice = Voice(instrument, sample_rate=rate, reed_compensation=correction)
    return sounding_pitch(
        voice,
        Controls(pressure=pressure, lip_frequency=lip, alpha=alpha, beta=beta),
        seconds=0.8,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=9, help="per axis")
    parser.add_argument("--sample-rate", type=float, default=48_000.0)
    parser.add_argument("--pressure", type=float, default=4200.0,
                        help="breath to check at; calibration stays at 4200 Pa")
    parser.add_argument("--embouchure", type=float, default=1.0,
                        help="multiple of the calibrated embouchure to check at")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--out", type=Path, help="write every reading to this CSV")
    args = parser.parse_args()

    instrument = tune_to_waveguide(
        pitch_neutral(Trombolese(), regime=3, n_alpha=9),
        regime=3, n_alpha=9, sample_rate=args.sample_rate,
    )
    lip = instrument.pitch_compensation.target_f1 * 0.97
    print("calibrating (a few minutes)...", flush=True)
    correction = compensate_reed_morph(
        instrument, embouchure=lip, sample_rate=args.sample_rate
    )
    target = correction.target_frequency
    print(f"target {target:.2f} Hz; worst grid residual "
          f"{np.nanmax(np.abs(correction.residual_cents)):.1f} cents, "
          f"{int(np.sum(np.isnan(correction.residual_cents)))} untuned")
    print("length trims, metres (rows alpha, columns beta):")
    print(np.array2string(correction.slide_offsets, precision=2, suppress_small=True))

    grid = np.linspace(0.0, 1.0, args.points)
    points = [(float(a), float(b)) for a in grid for b in grid]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, table in (("uncorrected", None), ("corrected", correction)):
            notes = list(pool.map(measure, [
                (instrument, table, args.sample_rate, args.pressure,
                 lip * args.embouchure, a, b) for a, b in points
            ]))
            errors = [abs(cents(n.frequency, target)) for n in notes if n.steady]
            silent = sum(n.status == "silent" for n in notes)
            print(f"{name}: {len(notes)} notes, {silent} silent, "
                  f"{len(notes) - silent - len(errors)} unsteady; cents off: "
                  f"median {np.median(errors):.1f}, "
                  f"95th percentile {np.percentile(errors, 95):.1f}, "
                  f"worst {max(errors):.1f}", flush=True)
            rows += [
                (name, a, b, args.sample_rate, args.pressure, lip * args.embouchure,
                 target, n.frequency, cents(n.frequency, target), n.clarity,
                 n.level, n.status)
                for (a, b), n in zip(points, notes)
            ]

    if args.out:
        with args.out.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("correction", "alpha", "beta", "sample_rate",
                             "pressure", "embouchure", "target", "frequency",
                             "cents", "clarity", "level", "status"))
            writer.writerows(rows)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
