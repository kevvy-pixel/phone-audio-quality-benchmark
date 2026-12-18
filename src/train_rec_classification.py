import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_phone_audio import (
    BANDS, EOLMamba, HOP, RATE, WINDOW, band_stats, binary_metrics,
    operating_threshold, write_csv,
)


def make_splits(rows, seed):
    competitor = [r for r in rows if r["batch"].startswith("01_")]
    training = [r for r in rows if r["batch"].startswith("02_")]
    challenge = [r for r in rows if r["batch"].startswith("03_")]
    bad_groups = sorted({r["known_group"] for r in competitor if r["target_label"] == "1"})
    good_groups = sorted({r["known_group"] for r in competitor} - set(bad_groups))
    assert len(bad_groups) == 3 and len(good_groups) == 187 and "" not in good_groups
    rng = random.Random(seed)
    rng.shuffle(good_groups)
    rng.shuffle(bad_groups)
    folds = [good_groups[i::3] + [bad_groups[i]] for i in range(3)]
    splits = []
    for i in range(3):
        test = set(folds[i])
        calib = folds[(i + 1) % 3]
        val = set(calib[:28] + [calib[-1]])
        assert not test & val
        splits.append({
            "train": training + [r for r in competitor if r["known_group"] not in test | val],
            "validation": [r for r in competitor if r["known_group"] in val],
            "test": [r for r in competitor if r["known_group"] in test],
            "challenge": challenge,
        })
    assert sorted(r["sample_id"] for fold in splits for r in fold["test"]) == sorted(
        r["sample_id"] for r in competitor)
    return splits


def data_batches(rows, cached, stats, batch_size, device, weights=None, rng=None, gain=0.0):
    mean, std = stats
    order = list(range(len(rows)))
    if rng is not None:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        tensors = []
        for i in idx:
            x = cached[rows[i]["sample_id"]]
            shift = rng.uniform(-gain, gain) / 10 if gain else 0
            tensors.append(((x + shift - mean[:, None]) / std[:, None]).T)
        features = nn.utils.rnn.pad_sequence(tensors, batch_first=True).transpose(1, 2).unsqueeze(1)
        lens = torch.tensor([len(t) for t in tensors], device=device)
        labels = torch.tensor([int(rows[i]["target_label"]) for i in idx], dtype=torch.float32, device=device)
        sample_weight = None if weights is None else torch.tensor(
            [weights[i] for i in idx], dtype=torch.float32, device=device)
        yield features.to(device), lens, labels, sample_weight


def sample_weights(rows, adjusted):
    weights = []
    repeat_groups = {}
    for row in rows:
        if row["known_group"]:
            key = (row["known_group"], row["target_label"])
            repeat_groups[key] = repeat_groups.get(key, 0) + 1
    for row in rows:
        key = (row["known_group"], row["target_label"])
        weight = 1.0
        if adjusted:
            weight /= math.sqrt(repeat_groups.get(key, 1))
            if row["batch"].startswith("01_") and row["target_label"] == "1":
                weight *= 12
        weights.append(weight)
    labels = [r["target_label"] for r in rows]
    totals = {label: sum(w for w, y in zip(weights, labels) if y == label) for label in ("0", "1")}
    return weights, totals["0"] / totals["1"]


@torch.inference_mode()
def evaluate(model, rows, cache, stats, args, device, class_weight):
    model.eval()
    logits = []
    loss_total = 0.0
    for x, lens, target, _ in data_batches(rows, cache, stats, args.batch, device):
        output = model(x, lens)
        logits.extend(output.cpu().tolist())
        loss_total += F.binary_cross_entropy_with_logits(output, target, pos_weight=class_weight,
                                                          reduction="sum").item()
    labels = np.array([int(r["target_label"]) for r in rows], dtype=bool)
    return labels, torch.tensor(logits, dtype=torch.float64).sigmoid().numpy(), loss_total / len(rows)


def fit(recipe, fold_index, fold, cache, args, device):
    torch.manual_seed(args.seed + fold_index)
    sample_rng = random.Random(args.seed + fold_index)
    stats = band_stats(fold["train"], cache)
    adjusted = recipe == "source_aware"
    weights, ratio = sample_weights(fold["train"], adjusted)
    class_weight = torch.tensor(ratio, device=device)
    model = EOLMamba().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    path = args.out / f"{recipe}_fold{fold_index}.pt"
    best = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        loader = data_batches(fold["train"], cache, stats, args.batch, device, weights,
                              sample_rng, gain=3.0 if adjusted else 0.0)
        for x, lens, target, weight in loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(x, lens)
            losses = F.binary_cross_entropy_with_logits(output, target, pos_weight=class_weight,
                                                        reduction="none")
            loss = (losses * weight).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total += loss.item() * len(target)
        _, _, validation_loss = evaluate(model, fold["validation"], cache, stats, args, device, class_weight)
        history.append(dict(epoch=epoch, training_loss=total / len(fold["train"]), validation_loss=validation_loss))
        print(f"{recipe} fold {fold_index} epoch {epoch}: val_loss={validation_loss:.6f}", flush=True)
        if validation_loss < best:
            best, best_epoch = validation_loss, epoch
            torch.save(dict(model=model.state_dict(), mean=stats[0], std=stats[1], epoch=epoch,
                            recipe=recipe, fold=fold_index, width=192, sample_rate=RATE, n_fft=WINDOW,
                            hop=HOP, mel_bands=BANDS), path)
        elif epoch - best_epoch >= args.patience:
            break

    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    val_y, val_p, _ = evaluate(model, fold["validation"], cache, stats, args, device, class_weight)
    threshold = operating_threshold(val_y, val_p)
    state["threshold"] = threshold
    torch.save(state, path)
    print(f"{recipe} fold {fold_index}: best epoch {best_epoch}, threshold {threshold:.6g}", flush=True)
    write_csv(args.out / f"{recipe}_fold{fold_index}_history.csv", history)

    result_rows = []
    for split in (key for key in ("validation", "test", "challenge") if key in fold):
        rows = fold[split]
        actual, pred, _ = evaluate(model, rows, cache, stats, args, device, class_weight)
        for row, y, p in zip(rows, actual, pred):
            result_rows.append(dict(recipe=recipe, fold=fold_index, split=split,
                                    sample_id=row["sample_id"], known_group=row["known_group"],
                                    source_category=row["source_category"],
                                    actual=int(y), score=float(p), threshold=threshold,
                                    predicted_ng=int(p >= threshold)))
    return result_rows, dict(fold=fold_index, best_epoch=best_epoch, epochs_run=len(history),
                             threshold=threshold, counts={k:len(v) for k,v in fold.items()})


def metrics(rows, test):
    actual = [r["actual"] for r in rows]
    predicted = [r["predicted_ng"] for r in rows]
    totals = binary_metrics(actual, predicted)
    if test:
        bad_groups = {r["known_group"] for r in rows if r["actual"]}
        detected_groups = {r["known_group"] for r in rows if r["actual"] and r["predicted_ng"]}
        totals.update(bad_device_total=len(bad_groups), bad_device_detected=len(detected_groups))
    return totals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=77)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 561 and sum(r["target_label"] == "1" for r in rows) == 123
    splits = make_splits(rows, args.seed)
    write_csv(args.out / "splits.csv", [dict(fold=i, split=split, sample_id=r["sample_id"],
                                            batch=r["batch"], known_group=r["known_group"],
                                            label=r["target_label"])
                                        for i, fold in enumerate(splits, 1)
                                        for split, group in fold.items() for r in group])
    cached = torch.load(args.cache, map_location="cpu", weights_only=True)["features"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name() if device.type == 'cuda' else device}", flush=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    summary = {}
    all_predictions = []
    for recipe in ("reference", "source_aware"):
        predictions, fold_info = [], []
        for i, fold in enumerate(splits, 1):
            rows, info = fit(recipe, i, fold, cached, args, device)
            predictions.extend(rows)
            fold_info.append(info)
        all_predictions.extend(predictions)
        test = [r for r in predictions if r["split"] == "test"]
        assert len(test) == len({r["sample_id"] for r in test}) == 193
        votes = {}
        for r in predictions:
            if r["split"] == "challenge":
                votes.setdefault(r["sample_id"], []).append(r)
        ensemble = [dict(sample_id=sid, actual=group[0]["actual"],
                         source_category=group[0]["source_category"],
                         votes=sum(r["predicted_ng"] for r in group),
                         predicted_ng=int(sum(r["predicted_ng"] for r in group) >= 2))
                    for sid, group in sorted(votes.items())]
        assert len(ensemble) == 164 and all(len(g) == 3 for g in votes.values())
        write_csv(args.out / f"{recipe}_challenge_vote.csv", ensemble)
        summary[recipe] = dict(test=metrics(test, True), challenge=metrics(ensemble, False), folds=fold_info)
        (args.out / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        write_csv(args.out / "predictions.csv", all_predictions)
        print(f"{recipe}: {summary[recipe]['test']}, {summary[recipe]['challenge']}", flush=True)


if __name__ == "__main__":
    main()
