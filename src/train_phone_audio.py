import argparse
import csv
import hashlib
import json
import math
import random
import time
import wave
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RATE, WINDOW, HOP, BANDS = 44100, 2048, 441, 128
LIMITS = {"REC": (200000, 1500000), "SPK": (2000000, 15000000)}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_tasks(folder):
    tasks = {}
    for kind in LIMITS:
        for task in ("classification", "regression"):
            name = f"{kind}_{task}"
            with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as file:
                tasks[name] = list(csv.DictReader(file))
    return tasks


def fixed_splits(tasks, seed):
    rows = {row["sample_id"]: row for subset in tasks.values() for row in subset}
    groups = sorted({row["known_group"] for row in rows.values() if row["batch"].startswith("01_")})
    assert len(groups) == 190 and "" not in groups
    bad_groups = sorted({
        row["known_group"] for row in tasks["REC_classification"]
        if row["batch"].startswith("01_") and row["target_label"] == "1"
    })
    assert len(bad_groups) == 3
    rng = random.Random(seed)
    ordinary = sorted(set(groups) - set(bad_groups))
    rng.shuffle(ordinary)
    rng.shuffle(bad_groups)
    allocations = {
        "train": ordinary[56:] + bad_groups[:1],
        "validation": ordinary[:28] + bad_groups[1:2],
        "test": ordinary[28:56] + bad_groups[2:],
    }
    by_group = {group: split for split, members in allocations.items() for group in members}
    splits = {}
    for sid, row in rows.items():
        if row["batch"].startswith("01_"):
            splits[sid] = by_group[row["known_group"]]
        elif row["batch"].startswith("02_"):
            splits[sid] = "train"
        elif row["batch"].startswith("03_"):
            splits[sid] = "challenge"
        else:
            raise ValueError(f"Unknown batch for {sid}")
    return splits


def waveform(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != RATE or wav.getcomptype() != "NONE":
            raise ValueError(f"Unexpected WAV format: {path}")
        width = wav.getsampwidth()
        channels = wav.getnchannels()
        raw = wav.readframes(wav.getnframes())
    if width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif width == 3:
        triplets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
        samples = ((values ^ (1 << 23)) - (1 << 23)).astype(np.float32) / 8388608
    else:
        raise ValueError(f"Unsupported sample width {width}: {path}")
    return torch.from_numpy(samples.reshape(-1, channels).T.copy())


def mel_filter(device):
    hz = torch.linspace(0, RATE / 2, WINDOW // 2 + 1, device=device)
    maximum = 2595 * math.log10(1 + RATE / 1400)
    centers = 700 * (10 ** (torch.linspace(0, maximum, BANDS + 2, device=device) / 2595) - 1)
    rise = (hz - centers[:-2, None]) / (centers[1:-1] - centers[:-2])[:, None]
    fall = (centers[2:, None] - hz) / (centers[2:] - centers[1:-1])[:, None]
    return torch.minimum(rise, fall).clamp(min=0)


@torch.no_grad()
def features(tasks, root, cache, device):
    rows = {row["sample_id"]: row["audio_path"] for subset in tasks.values() for row in subset}
    fingerprint = hashlib.sha256(
        json.dumps(sorted(rows.items()), ensure_ascii=False).encode()
    ).hexdigest()
    if cache.exists():
        stored = torch.load(cache, map_location="cpu", weights_only=True)
        if stored["fingerprint"] == fingerprint:
            return stored["features"]
    bank = mel_filter(device)
    window = torch.hann_window(WINDOW, device=device)
    data = {}
    for index, (sid, path) in enumerate(sorted(rows.items()), 1):
        x = waveform(root / path).to(device)
        spectrum = torch.stft(x, WINDOW, HOP, window=window, center=False, return_complex=True)
        power = spectrum.abs().square().mean(dim=0)
        data[sid] = (bank @ power).clamp_min(1e-12).log10().cpu().contiguous()
        if index % 250 == 0 or index == len(rows):
            print(f"Log-Mel {index}/{len(rows)}", flush=True)
    torch.save({"fingerprint": fingerprint, "features": data}, cache)
    return data


def selective_scan(decay, drive):
    """Compute every state for s[t] = decay[t] * s[t-1] + drive[t]."""
    steps = drive.shape[1]
    if steps == 1:
        return drive
    pairs = steps // 2
    even_decay, odd_decay = decay[:, :2 * pairs:2], decay[:, 1:2 * pairs:2]
    even_drive, odd_drive = drive[:, :2 * pairs:2], drive[:, 1:2 * pairs:2]
    odd_state = selective_scan(odd_decay * even_decay, odd_drive + odd_decay * even_drive)
    even_state = drive[:, 2::2] + decay[:, 2::2] * odd_state[:, :(steps - 1) // 2]
    even_state = torch.cat((drive[:, :1], even_state), dim=1)
    paired = torch.stack((even_state[:, :pairs], odd_state), dim=2).flatten(1, 2)
    return torch.cat((paired, even_state[:, pairs:]), dim=1)


class ResidualMamba(nn.Module):
    """Mamba-1 mixer with the selective recurrence evaluated by a parallel prefix scan."""

    def __init__(self, width, state=16):
        super().__init__()
        inner = width * 2
        step_rank = math.ceil(width / 16)
        self.state = state
        self.norm = nn.LayerNorm(width)
        self.input = nn.Linear(width, 2 * inner, bias=False)
        self.conv = nn.Conv1d(inner, inner, 3, groups=inner, padding=2)
        self.selection = nn.Linear(inner, step_rank + 2 * state, bias=False)
        self.step = nn.Linear(step_rank, inner)
        nn.init.uniform_(self.step.weight, -step_rank ** -0.5, step_rank ** -0.5)
        with torch.no_grad():
            step = torch.empty(inner).uniform_(math.log(0.001), math.log(0.1)).exp()
            self.step.bias.copy_(step + torch.log(-torch.expm1(-step)))
        self.log_decay = nn.Parameter(torch.arange(1, state + 1).float().log().repeat(inner, 1))
        self.skip = nn.Parameter(torch.ones(inner))
        self.output = nn.Linear(inner, width, bias=False)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        signal, gate = self.input(self.norm(x)).chunk(2, dim=-1)
        steps = x.shape[1]
        signal = F.silu(self.conv(signal.transpose(1, 2))[..., :steps].transpose(1, 2))
        step, b, c = self.selection(signal).split([self.step.in_features, self.state, self.state], dim=-1)
        delta = F.softplus(self.step(step))
        decay = torch.exp(-delta.unsqueeze(-1) * self.log_decay.exp())
        drive = (delta * signal).unsqueeze(-1) * b.unsqueeze(-2)
        state = selective_scan(decay, drive)
        mixed = (state * c.unsqueeze(-2)).sum(dim=-1) + self.skip * signal
        return x + self.dropout(self.output(mixed * F.silu(gate)))


class EOLMamba(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.GELU())
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.GELU())
        self.projection = nn.Linear(64 * 8, width)
        self.temporal = nn.Sequential(ResidualMamba(width), ResidualMamba(width))
        self.head = nn.Sequential(nn.LayerNorm(width))
        self.output = nn.Sequential(nn.Dropout(0.1), nn.Linear(width, 1))

    def forward(self, x, lengths):
        lengths = (lengths + 1) // 2
        x = self.conv1(x)
        valid = torch.arange(x.shape[-1], device=x.device) < lengths[:, None]
        x = self.conv2(x * valid[:, None, None, :])
        lengths = (lengths + 1) // 2
        x = F.avg_pool2d(x, (4, 1))
        tokens = self.projection(x.permute(0, 3, 1, 2).flatten(2))
        tokens = self.head(self.temporal(tokens))
        valid = torch.arange(tokens.shape[1], device=x.device) < lengths[:, None]
        pooled = (tokens * valid.unsqueeze(-1)).sum(dim=1) / lengths[:, None]
        return self.output(pooled).squeeze(-1)


def band_stats(training, cache):
    total = torch.zeros(BANDS, dtype=torch.float64)
    squares = torch.zeros_like(total)
    count = 0
    for row in training:
        x = cache[row["sample_id"]].double()
        count += x.shape[-1]
        total += x.sum(dim=1)
        squares += x.square().sum(dim=1)
    mean = total / count
    std = (squares / count - mean.square()).clamp_min(1e-12).sqrt()
    return mean.float(), std.float()


def batches(rows, labels, cache, mean, std, size, device, rng=None):
    indexes = list(range(len(rows)))
    if rng is not None:
        rng.shuffle(indexes)
    for start in range(0, len(indexes), size):
        idx = indexes[start:start + size]
        items = [cache[rows[i]["sample_id"]] for i in idx]
        lengths = torch.tensor([t.shape[-1] for t in items], device=device)
        x = torch.nn.utils.rnn.pad_sequence(
            [((t - mean[:, None]) / std[:, None]).T for t in items], batch_first=True
        ).transpose(1, 2).unsqueeze(1)
        yield x.to(device), lengths, torch.tensor([labels[i] for i in idx], device=device)


def labels_for(rows, classification, center):
    if classification:
        return [float(row["target_label"]) for row in rows]
    return [math.log(int(row["target_rs_raw"])) - center for row in rows]


@torch.inference_mode()
def predict(model, loader, loss_fn):
    model.eval()
    values, loss = [], 0.0
    for x, lengths, labels in loader:
        prediction = model(x, lengths)
        values.extend(prediction.cpu().tolist())
        loss += loss_fn(prediction, labels).item() * labels.numel()
    return values, loss / len(values)


def binary_metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=bool), np.asarray(predicted, dtype=bool)
    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())
    def ratio(num, den):
        return num / den if den else None
    f1pos = ratio(2 * tp, 2 * tp + fp + fn)
    f1neg = ratio(2 * tn, 2 * tn + fp + fn)
    return dict(tp=tp, fn=fn, tn=tn, fp=fp, ng_recall=ratio(tp, tp + fn),
                false_alarm_rate=ratio(fp, fp + tn),
                macro_f1=(f1pos + f1neg) / 2 if f1pos is not None and f1neg is not None else None)


def operating_threshold(y, p):
    actual, scores = np.asarray(y, dtype=bool), np.asarray(p)
    candidates = np.r_[np.unique(scores), np.nextafter(scores.max(), np.inf)]
    def rank(threshold):
        decision = scores >= threshold
        return ((actual & decision).sum(), -(~actual & decision).sum(), threshold)
    # For a validation set with no NG, retain the lowest threshold satisfying the OK false-alarm cap.
    allowed = [t for t in candidates if ((~actual) & (scores >= t)).sum() <= 0.05 * (~actual).sum()]
    return float(max(allowed, key=rank) if actual.any() else min(allowed))


def fit(name, rows, splits, cache, out, args, device):
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    kind, task = name.split("_")
    classification = task == "classification"
    partitions = {key: [r for r in rows if splits[r["sample_id"]] == key]
                  for key in ("train", "validation", "test", "challenge")}
    train = partitions["train"]
    mean, std = band_stats(train, cache)
    baseline = None if classification else float(np.median([int(r["target_rs_raw"]) for r in train]))
    center = 0.0 if classification else math.log(baseline)
    y = {key: labels_for(subset, classification, center) for key, subset in partitions.items()}
    pos = sum(y["train"])
    weight = (len(train) - pos) / pos if classification else None
    model = EOLMamba(args.width).to(device)
    loss_fn = (nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device)) if classification
               else nn.HuberLoss(delta=0.25))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    checkpoint = out / f"{name}.pt"
    best = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        started = time.perf_counter()
        for x, lengths, target in batches(train, y["train"], cache, mean, std, args.batch, device, rng):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, lengths), target)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss for {name}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total += loss.item() * target.numel()
        _, validation_loss = predict(model, batches(partitions["validation"], y["validation"],
                                                     cache, mean, std, args.batch, device), loss_fn)
        history.append(dict(epoch=epoch, train_loss=total / len(train), val_loss=validation_loss))
        print(f"{name} epoch {epoch}: train {total / len(train):.5f} val {validation_loss:.5f}"
              f" ({time.perf_counter() - started:.1f}s)", flush=True)
        if validation_loss < best:
            best, best_epoch = validation_loss, epoch
            torch.save(dict(model=model.state_dict(), mean=mean, std=std, center=center,
                            sample_rate=RATE, n_fft=WINDOW, hop=HOP, mel_bands=BANDS,
                            kind=kind, task=task, width=args.width, epoch=epoch), checkpoint)
        elif epoch - best_epoch >= args.patience:
            break
    write_csv(out / f"{name}_history.csv", history)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    print(f"{name}: best epoch {best_epoch}", flush=True)
    prediction_rows = []
    per_split = {}
    threshold = None
    low, high = LIMITS[kind]
    for key in ("validation", "test", "challenge"):
        subset = partitions[key]
        logits, _ = predict(model, batches(subset, y[key], cache, mean, std, args.batch, device), loss_fn)
        if classification:
            scores = torch.tensor(logits, dtype=torch.float64).sigmoid().numpy()
            truth = np.array(y[key], dtype=int)
            if key == "validation":
                threshold = operating_threshold(truth, scores)
            decisions = scores >= threshold
        else:
            scores = np.exp(np.array(logits) + center)
            truth = np.array([int(row["target_rs_raw"]) for row in subset])
            decisions = (scores < low) | (scores > high)
        for row, actual, estimate, decision in zip(subset, truth, scores, decisions):
            prediction_rows.append(dict(sample_id=row["sample_id"], split=key,
                                        source_category=row["source_category"], actual=int(actual),
                                        prediction=float(estimate), predicted_ng=int(decision)))
        subgroups = {"all": np.ones(len(subset), dtype=bool)}
        if key == "challenge":
            synthetic = np.array([r["source_category"].startswith("自定义不良") for r in subset])
            subgroups.update(real=~synthetic, synthetic=synthetic)
        for label, indexes in subgroups.items():
            if not indexes.any():
                continue
            target, pred = truth[indexes], scores[indexes]
            if classification:
                metrics = binary_metrics(target, decisions[indexes])
            else:
                error = pred - target
                metrics = dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt((error ** 2).mean())),
                               median_baseline_mae=float(np.abs(baseline - target).mean()),
                               **binary_metrics((target < low) | (target > high), decisions[indexes]))
            per_split[f"{key}_{label}"] = dict(n=int(indexes.sum()), **metrics)
    state["threshold"] = threshold
    torch.save(state, checkpoint)
    write_csv(out / f"{name}_predictions.csv", prediction_rows)
    return dict(best_epoch=best_epoch, epochs_run=len(history), width=args.width, threshold=threshold, pos_weight=weight,
                counts={key: len(subset) for key, subset in partitions.items()}, metrics=per_split)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name() if device.type == 'cuda' else device}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args.manifests)
    splits = fixed_splits(tasks, args.seed)
    cache = features(tasks, args.audio, args.cache, device)
    if args.prepare_only:
        return
    summary_file = args.out / "metrics.json"
    summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}
    split_rows = {row["sample_id"]: row for rows in tasks.values() for row in rows}
    write_csv(args.out / "splits.csv", [
        dict(sample_id=sid, batch=split_rows[sid]["batch"], known_group=split_rows[sid]["known_group"], split=split)
        for sid, split in sorted(splits.items())
    ])
    for name in args.tasks or tasks:
        summary[name] = fit(name, tasks[name], splits, cache, args.out, args, device)
        summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
