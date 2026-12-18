import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train_phone_audio import EOLMamba, band_stats, operating_threshold, write_csv
from train_rec_baselines import batches, labels, partition, predict, prior, score_metrics


def run_trial(config, data, stats, split, args, device):
    trial, width, lr, weighting = config
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)
    model = EOLMamba(width).to(device)
    train_y = labels(split["train"])
    positive_weight = float((train_y == 0).sum() / (train_y == 1).sum()) if weighting == "balanced" else 1.0
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def loader(part, training=False):
        return batches(split[part], data, stats, args.batch, device, False, rng if training else None)

    best_loss, best_epoch, history, best_state, best_scores = float("inf"), 0, [], None, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, lengths, y in loader("train", True):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, lengths), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in trial {trial}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(y)
        val_scores, val_loss = predict(model, loader("validation"), loss_fn)
        history.append(dict(trial=trial, epoch=epoch, train_loss=train_loss / len(train_y),
                            validation_loss=val_loss))
        if val_loss < best_loss:
            best_loss, best_epoch, best_scores = val_loss, epoch, val_scores
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            break
    val_y = labels(split["validation"])
    threshold = operating_threshold(val_y, best_scores)
    metrics = score_metrics(val_y, best_scores, threshold)
    report = dict(trial=trial, width=width, learning_rate=lr, weighting=weighting,
                  positive_weight=positive_weight, best_epoch=best_epoch, epochs_run=len(history),
                  threshold=threshold, validation_loss=best_loss, **metrics)
    print(f"Trial {trial}: width={width}, lr={lr}, {weighting}, epoch={best_epoch}/{len(history)}, "
          f"validation detected={metrics['tp']}/18, false alarms={metrics['fp']}/66, "
          f"AUC={metrics['auc']:.3f}", flush=True)
    return report, best_state, history, best_scores


def main():
    parser = argparse.ArgumentParser()
    for key in ("splits", "cache", "prior", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name() if device.type == 'cuda' else device}", flush=True)
    split = partition(args.splits)
    data = torch.load(args.cache, map_location="cpu", weights_only=True)["features"]
    stats = band_stats(split["train"], data)
    grid = [(width, lr, "balanced") for width in (96, 192) for lr in (1e-4, 3e-4, 6e-4)]
    grid += [(width, 3e-4, "unweighted") for width in (96, 192)]
    trials, all_history, selected = [], [], None
    for i, params in enumerate(grid, 1):
        trial, state, history, val_scores = run_trial((i, *params), data, stats, split, args, device)
        assert trial["fp"] <= 3
        trials.append(trial)
        all_history.extend(history)
        rank = (trial["tp"], -trial["fp"], trial["auc"], -trial["trial"])
        if selected is None or rank > selected[0]:
            selected = (rank, trial, state, val_scores)
        write_csv(args.out / "validation_trials.csv", trials)
        write_csv(args.out / "training_history.csv", all_history)

    _, winner, state, val_scores = selected
    print(f"Selected trial {winner['trial']} using validation only", flush=True)
    model = EOLMamba(winner["width"]).to(device)
    model.load_state_dict(state)
    test_loader = batches(split["test"], data, stats, args.batch, device, False)
    test_scores, _ = predict(model, test_loader, nn.BCEWithLogitsLoss())
    summary = {"selected_trial": winner, "new": {}, "original": {}}
    old_scores, old_threshold, _ = prior(split, args.prior)
    paired = []
    for part, new_scores in (("validation", val_scores), ("test", test_scores)):
        rows = split[part]
        y = labels(rows)
        summary["new"][part] = score_metrics(y, new_scores, winner["threshold"])
        summary["original"][part] = score_metrics(y, old_scores[part], old_threshold)
        for row, label, a, b in zip(rows, y, old_scores[part], new_scores):
            paired.append(dict(sample_id=row["sample_id"], split=part, actual=int(label),
                               old_score=float(a), old_predicted_ng=int(a >= old_threshold),
                               new_score=float(b), new_predicted_ng=int(b >= winner["threshold"])))
    assert summary["original"]["test"]["tp"] == 5 and summary["original"]["test"]["fp"] == 0
    assert len({r["sample_id"] for r in paired}) == 169
    torch.save(dict(model=state, mean=stats[0], std=stats[1], width=winner["width"],
                    threshold=winner["threshold"], epoch=winner["best_epoch"],
                    sample_rate=44100, n_fft=2048, hop=441, mel_bands=128), args.out / "REC_CNN_Mamba_tuned.pt")
    write_csv(args.out / "paired_predictions.csv", paired)
    shutil.copyfile(args.splits, args.out / "splits.csv")
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
