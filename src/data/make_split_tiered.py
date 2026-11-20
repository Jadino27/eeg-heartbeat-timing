"""
Cross-subject split stratified by clinical group AND by linear decodability.

The seed-42 split (src/data/preprocess.py) stratifies only by depressed/control
and happens to leave 2 decodable subjects in test and 3 in val -- too few to
measure a conditioning effect. This script re-splits 65/14/14 so that each
split holds a proportional share of each (group x tier) cell, where tier is
the Phase 1 within-subject ridge r:

    top  r >= 0.30   strong  0.20 <= r < 0.30   mid  0.05 <= r < 0.20   null  r < 0.05

(a separate "top" tier makes sure the best-decodable subjects are not all
dealt to train by chance; "strong" in the thesis means top + strong)

The tier uses ECG only to *assign* subjects to splits (disclosed in the
thesis); no model sees r_within. Output: split_tiered.json with the same
{"train": [...], "val": [...], "test": [...]} format as split.json, plus the
tier of every subject for stratified reporting.

Usage:
    python3 -m src.data.make_split_tiered --atlas eda_output/bcg_atlas/atlas.json \
        --data-dir data/WP2 --output data/split_tiered.json
"""

import argparse
import json

import numpy as np

from src.data.preprocess import get_subject_list, load_group_labels

TIERS = [("top", 0.30, np.inf), ("strong", 0.20, 0.30), ("mid", 0.05, 0.20), ("null", -np.inf, 0.05)]


def tier_of(r):
    for name, lo, hi in TIERS:
        if lo <= r < hi:
            return name
    raise ValueError(r)


def main():
    p = argparse.ArgumentParser(description="Tiered cross-subject split")
    p.add_argument("--atlas", required=True, help="atlas.json from bcg_function_atlas")
    p.add_argument("--data-dir", required=True, help="WP2 dir (for group labels)")
    p.add_argument("--output", default="data/split_tiered.json")
    p.add_argument("--val-size", type=int, default=14)
    p.add_argument("--test-size", type=int, default=14)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(args.atlas) as f:
        per_subject = json.load(f)["per_subject"]
    groups = load_group_labels(args.data_dir)
    subjects = [s for s in get_subject_list(args.data_dir) if s in per_subject]
    rng = np.random.RandomState(args.seed)

    # Build cells (group, tier), shuffle within each, then deal out proportionally
    cells = {}
    for s in subjects:
        key = (groups[s], tier_of(per_subject[s]["ridge_r"]))
        cells.setdefault(key, []).append(s)
    for key in cells:
        rng.shuffle(cells[key])

    N = len(subjects)
    val, test, train = [], [], []
    # Largest-remainder allocation so small cells still get represented
    for key, members in sorted(cells.items()):
        n = len(members)
        n_val = int(round(args.val_size * n / N))
        n_test = int(round(args.test_size * n / N))
        val += members[:n_val]
        test += members[n_val:n_val + n_test]
        train += members[n_val + n_test:]
    # Fix rounding drift by moving train subjects from the largest cells
    def move(dst, want):
        while len(dst) < want:
            s = train.pop()
            dst.append(s)
        while len(dst) > want:
            train.append(dst.pop())
    move(val, args.val_size)
    move(test, args.test_size)

    out = {"train": sorted(train), "val": sorted(val), "test": sorted(test),
           "tier": {s: tier_of(per_subject[s]["ridge_r"]) for s in subjects},
           "ridge_r": {s: per_subject[s]["ridge_r"] for s in subjects},
           "tiers": {name: [lo if np.isfinite(lo) else None, hi if np.isfinite(hi) else None]
                     for name, lo, hi in TIERS},
           "seed": args.seed}
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)

    for name in ("train", "val", "test"):
        ids = out[name]
        t = [out["tier"][s] for s in ids]
        g = [groups[s] for s in ids]
        print(f"{name:<6} n={len(ids):>2}  top={t.count('top'):>2} strong={t.count('strong'):>2} mid={t.count('mid'):>2} "
              f"null={t.count('null'):>2}  depressed={g.count(1):>2} control={g.count(0):>2}")
    for name in ("val", "test"):
        print(f"{name} top/strong: {[(s, round(out['ridge_r'][s], 2)) for s in out[name] if out['tier'][s] in ('top', 'strong')]}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
