import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import torch

from train_phone_audio import write_csv
from train_rec_classification import fit, metrics


def pooled_split(rows, seed):
    parts = ("train", "validation", "test")
    target = {"train": (306, 86), "validation": (66, 18), "test": (66, 19)}
    groups = {}
    for row in rows:
        category = row["source_category"]
        key = row["known_group"] or row["sample_id"]
        if category == "五台样机":
            key = "B3_五台样机_逐条设备不明"
        elif category.startswith("自定义不良"):
            key = "B3_人工不良_逐条波形来源不明"
        groups.setdefault(key, []).append(row)
    rng = random.Random(seed)
    special = sorted(key for key, members in groups.items()
                     if key.startswith("B1_SN_") and any(r["target_label"] == "1" for r in members))
    assert len(special) == 3
    rng.shuffle(special)
    assigned = {part: [] for part in parts}
    counts = {part: Counter() for part in parts}
    keys = {}
    def add(part, key):
        for row in groups[key]:
            assigned[part].append(row)
            counts[part][int(row["target_label"])] += 1
            keys[row["sample_id"]] = key if key != row["sample_id"] else ""
    for part, key in zip(parts, special):
        add(part, key)
    remaining = sorted(set(groups) - set(special))
    rng.shuffle(remaining)
    remaining.sort(key=lambda group: -len(groups[group]))
    for key in remaining:
        group_counts = Counter(int(r["target_label"]) for r in groups[key])
        def cost(part):
            return sum(((counts[part][k] + group_counts[k] - target[part][k]) ** 2
                        - (counts[part][k] - target[part][k]) ** 2) / target[part][k] for k in (0, 1))
        add(min(parts, key=cost), key)
    assert sum(map(len, assigned.values())) == 561
    assert all(len({r["batch"] for r in assigned[part]}) == 3 for part in parts)
    return assigned, keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.manifest.open(encoding="utf-8-sig", newline="") as file:
        dataset = list(csv.DictReader(file))
    fold, groups = pooled_split(dataset, args.seed)
    write_csv(args.out / "splits.csv", [
        dict(sample_id=r["sample_id"], split=part, label=r["target_label"], batch=r["batch"],
             source_category=r["source_category"], group=groups[r["sample_id"]])
        for part, rows in fold.items() for r in rows])
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)["features"]
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name() if device.type == 'cuda' else device}", flush=True)
    predictions, run = fit("reference", 1, fold, cache, args, device)
    write_csv(args.out / "predictions.csv", predictions)
    run["class_counts"] = {k: dict(Counter(r["target_label"] for r in rows)) for k, rows in fold.items()}
    run["results"] = {part: metrics([r for r in predictions if r["split"] == part], False)
                      for part in ("validation", "test")}
    (args.out / "metrics.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    (args.out / "reference_fold1.pt").replace(args.out / "REC_pooled.pt")
    (args.out / "reference_fold1_history.csv").replace(args.out / "training_history.csv")
    print(json.dumps(run, indent=2), flush=True)


if __name__ == "__main__":
    main()
