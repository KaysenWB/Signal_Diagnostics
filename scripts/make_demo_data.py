"""Generate a small, deterministic vibration dataset for pipeline smoke tests.

The signals are illustrative and are not a substitute for a public bearing dataset.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np


CLASS_NAMES = ("normal", "inner_race", "rolling_element", "outer_race")
SPEED_FACTORS = (1.0, 1.35, 1.7)


def _ring_down(length, period, resonance, phase):
    impulses = np.zeros(length, dtype=np.float32)
    offset = int(phase * period) % max(1, period)
    impulses[offset:: max(1, period)] = 1.0
    kernel_x = np.arange(min(96, length), dtype=np.float32)
    kernel = np.exp(-kernel_x / 22.0) * np.sin(2.0 * np.pi * resonance * kernel_x)
    return np.convolve(impulses, kernel, mode="same").astype(np.float32)


def _make_fragment(class_index, speed, length, rng):
    samples = np.arange(length, dtype=np.float32)
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    base = 0.12 * np.sin(2.0 * np.pi * 0.028 * speed * samples + phase)
    base += 0.05 * np.sin(2.0 * np.pi * 0.071 * speed * samples + 0.3 * phase)
    load = 1.0 + 0.15 * np.sin(2.0 * np.pi * samples / max(1, length))
    signal = base * load

    if class_index == 1:  # inner-race fault: frequent, strong impacts
        signal += 0.55 * _ring_down(length, int(92 / speed), 0.17, rng.random())
    elif class_index == 2:  # rolling-element fault: modulated impacts
        modulation = 0.45 + 0.35 * np.sin(2.0 * np.pi * 0.006 * samples + phase)
        signal += modulation * _ring_down(length, int(128 / speed), 0.13, rng.random())
    elif class_index == 3:  # outer-race fault: stable lower-rate impacts
        signal += 0.48 * _ring_down(length, int(154 / speed), 0.11, rng.random())

    signal += rng.normal(0.0, 0.025, size=length)
    signal *= float(rng.uniform(0.9, 1.1))
    return signal.astype(np.float32)


def build_dataset(fragment_length, fragments_per_speed, seed):
    rng = np.random.default_rng(seed)
    classes = []
    for class_index in range(len(CLASS_NAMES)):
        speed_sections = []
        for speed in SPEED_FACTORS:
            fragments = [
                _make_fragment(class_index, speed, fragment_length, rng)
                for _ in range(fragments_per_speed)
            ]
            speed_sections.append(np.concatenate(fragments))
        classes.append(np.concatenate(speed_sections).astype(np.float32))
    return classes


def build_parser():
    parser = argparse.ArgumentParser(description="Create synthetic four-class vibration signals.")
    parser.add_argument("--output", type=Path, default=Path("data/raw_data.pkl"))
    parser.add_argument("--fragment_length", type=int, default=1024)
    parser.add_argument("--fragments_per_speed", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main():
    args = build_parser().parse_args()
    if args.fragment_length < 64:
        raise ValueError("fragment_length must be at least 64")
    if args.fragments_per_speed < 4:
        raise ValueError("fragments_per_speed must be at least 4")

    signals = build_dataset(args.fragment_length, args.fragments_per_speed, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        pickle.dump(signals, handle, protocol=pickle.HIGHEST_PROTOCOL)

    samples_per_class = len(signals[0])
    print(f"Wrote {args.output.resolve()}")
    print(f"Classes: {', '.join(CLASS_NAMES)}")
    print(f"Samples per class: {samples_per_class:,}")


if __name__ == "__main__":
    main()
