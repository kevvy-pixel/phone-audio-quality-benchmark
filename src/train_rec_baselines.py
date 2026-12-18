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

from train_phone_audio import (BANDS, HOP, RATE, WINDOW, EOLMamba, ResidualMamba,
                               band_stats, binary_metrics, operating_threshold, waveform, write_csv)

MODELS = ["CNN", "CNN+GRU", "CNN+BiGRU", "CNN+Transformer", "Log-Mel+Mamba",
          "ResNet-18", "MobileNetV2", "1D-CNN", "1D-CNN+Mamba", "Raw Audio+Mamba", "RBF-SVM"]
WAVE = {"1D-CNN", "1D-CNN+Mamba", "Raw Audio+Mamba"}


def slug(name):
    return name.lower().replace("+", "_").replace(" ", "_")


def mask(lengths, n):
    return torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]


class SequenceModel(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name.startswith("CNN"):
            base = EOLMamba()
            self.conv1, self.conv2, self.projection = base.conv1, base.conv2, base.projection
        elif name == "Log-Mel+Mamba":
            self.projection = nn.Linear(4 * BANDS, 192)
        elif name == "Raw Audio+Mamba":
            self.projection = nn.Linear(3528, 192)
        else:
            self.wave_layers = nn.ModuleList()
            for a, b, kernel, stride in zip((1, 16, 32, 64), (16, 32, 64, 96), (14, 13, 11, 11), (7, 7, 6, 6)):
                self.wave_layers.append(nn.Sequential(nn.Conv1d(a, b, kernel, stride), nn.BatchNorm1d(b), nn.GELU()))
            self.projection = nn.Linear(96, 192)
        if name.endswith("+Mamba"):
            self.temporal = nn.Sequential(ResidualMamba(192), ResidualMamba(192))
        elif name in {"CNN+GRU", "CNN+BiGRU"}:
            bi = name == "CNN+BiGRU"
            self.temporal = nn.GRU(192, 96 if bi else 192, num_layers=2, batch_first=True,
                                   bidirectional=bi, dropout=0.1)
        elif name == "CNN+Transformer":
            self.position = nn.Parameter(torch.empty(512, 192))
            nn.init.normal_(self.position, std=0.02)
            layer = nn.TransformerEncoderLayer(192, 4, 256, 0.1, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.temporal = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(192)
        self.output = nn.Sequential(nn.Dropout(0.1), nn.Linear(192, 1))

    def forward(self, x, lengths):
        if self.name.startswith("CNN"):
            lengths = (lengths + 1) // 2
            x = self.conv1(x)
            x = self.conv2(x * mask(lengths, x.shape[-1])[:, None, None, :])
            lengths = (lengths + 1) // 2
            x = F.avg_pool2d(x, (4, 1)).permute(0, 3, 1, 2).flatten(2)
        elif self.name == "Log-Mel+Mamba":
            lengths = lengths // 4
            x = x[:, 0].transpose(1, 2).unfold(1, 4, 4).flatten(2)
        elif self.name == "Raw Audio+Mamba":
            lengths = (lengths - 3528) // 1764 + 1
            x = x.unfold(1, 3528, 1764)
        else:
            x = x.unsqueeze(1)
            for block in self.wave_layers:
                conv = block[0]
                lengths = (lengths - conv.kernel_size[0]) // conv.stride[0] + 1
                x = block(x)
                x = x * mask(lengths, x.shape[-1])[:, None, :]
            x = x.transpose(1, 2)
        x = self.projection(x)
        valid = mask(lengths, x.shape[1])
        if self.name.endswith("+Mamba"):
            x = self.temporal(x)
        elif self.name in {"CNN+GRU", "CNN+BiGRU"}:
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed, _ = self.temporal(packed)
            x, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True, total_length=x.shape[1])
        elif self.name == "CNN+Transformer":
            x = self.temporal(x + self.position[:x.shape[1]], src_key_padding_mask=~valid)
        pooled = (self.norm(x) * valid.unsqueeze(-1)).sum(1) / lengths[:, None]
        return self.output(pooled).squeeze(-1)


class ImageModel(nn.Module):
    def __init__(self, name):
        super().__init__()
        from torchvision.models import mobilenet_v2, resnet18
        if name == "ResNet-18":
            net = resnet18(weights=None)
            net.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
            self.features = nn.Sequential(*list(net.children())[:-2])
            self.output = nn.Linear(512, 1)
        else:
            net = mobilenet_v2(weights=None)
            net.features[0][0] = nn.Conv2d(1, 32, 3, 2, 1, bias=False)
            self.features = net.features
            self.output = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 1))

    def forward(self, x, lengths):
        x = self.features(x)
        lengths = (lengths + 31) // 32
        valid = mask(lengths, x.shape[-1])
        pooled = (x * valid[:, None, None, :]).sum((2, 3)) / (lengths[:, None] * x.shape[2])
        return self.output(pooled).squeeze(-1)


def partition(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {key: [r for r in rows if r["split"] == key] for key in ("train", "validation", "test")}
    assert list(map(len, out.values())) == [392, 84, 85]
    assert len({r["sample_id"] for r in rows}) == 561
    return out


def labels(rows):
    return np.array([int(r["label"]) for r in rows])


def load_wave(args, split):
    rows = [r for part in split.values() for r in part]
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        paths = {r["sample_id"]: r["audio_path"] for r in csv.DictReader(f)}
    raw = {r["sample_id"]: waveform(args.audio / paths[r["sample_id"]]).mean(dim=0) for r in rows}
    train = [raw[r["sample_id"]] for r in split["train"]]
    points = sum(x.numel() for x in train)
    mean = sum(x.sum(dtype=torch.float64).item() for x in train) / points
    second = sum(x.square().sum(dtype=torch.float64).item() for x in train) / points
    return raw, (mean, max(math.sqrt(max(second - mean * mean, 0)), 1e-6))


def batches(rows, data, stats, batch, device, is_wave, rng=None):
    order = list(range(len(rows)))
    if rng:
        rng.shuffle(order)
    for start in range(0, len(order), batch):
        subset = [rows[i] for i in order[start:start + batch]]
        items = [data[r["sample_id"]] for r in subset]
        mean, std = stats
        if is_wave:
            items = [(x - mean) / std for x in items]
        else:
            items = [((x - mean[:, None]) / std[:, None]).T for x in items]
        lengths = torch.tensor([x.shape[0] for x in items], device=device)
        x = nn.utils.rnn.pad_sequence(items, batch_first=True)
        if not is_wave:
            x = x.transpose(1, 2).unsqueeze(1)
        target = torch.tensor(labels(subset), dtype=torch.float32, device=device)
        yield x.to(device), lengths, target


@torch.inference_mode()
def predict(model, loader, loss_fn):
    model.eval()
    scores, loss_sum = [], 0.0
    for x, lengths, y in loader:
        logits = model(x, lengths)
        scores.extend(logits.detach().cpu().double().sigmoid().tolist())
        loss_sum += loss_fn(logits, y).item() * len(y)
    return np.asarray(scores), loss_sum / len(scores)


def score_metrics(y, p, threshold):
    verdict = p >= threshold
    result = binary_metrics(y, verdict)
    pos, neg = p[y == 1], p[y == 0]
    larger = pos[:, None] > neg
    equal = pos[:, None] == neg
    result.update(accuracy=float((y == verdict).mean()), auc=float((larger + 0.5 * equal).mean()))
    return result


def neural(name, data, stats, split, args, device):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)
    is_wave = name in WAVE
    model = (ImageModel(name) if name in {"ResNet-18", "MobileNetV2"} else SequenceModel(name)).to(device)
    train_y = labels(split["train"])
    weight = torch.tensor((train_y == 0).sum() / (train_y == 1).sum(), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    checkpoint = args.out / f"{slug(name)}.pt"
    def loader(part, shuffled=False):
        return batches(split[part], data, stats, args.batch, device, is_wave, rng if shuffled else None)
    best, best_epoch, history = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, lengths, y in loader("train", True):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, lengths), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss: {name}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(y)
        _, val_loss = predict(model, loader("validation"), loss_fn)
        history.append(dict(epoch=epoch, training_loss=train_loss / len(train_y), validation_loss=val_loss))
        print(f"{name} epoch {epoch}: val_loss={val_loss:.5f}", flush=True)
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save({"name": name, "model": model.state_dict(), "stats": stats, "epoch": epoch,
                        "rate": RATE, "window": WINDOW, "hop": HOP, "mel_bands": BANDS}, checkpoint)
        elif epoch - best_epoch >= args.patience:
            break
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    scores = {part: predict(model, loader(part), loss_fn)[0] for part in ("validation", "test")}
    threshold = operating_threshold(labels(split["validation"]), scores["validation"])
    state["threshold"] = threshold
    torch.save(state, checkpoint)
    write_csv(args.out / f"{slug(name)}_history.csv", history)
    return scores, threshold, {"best_epoch": best_epoch, "epochs_run": len(history)}


def svm(data, split, args):
    import joblib
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    def vectors(rows):
        output = []
        for row in rows:
            x = data[row["sample_id"]]
            output.append(torch.cat((x.mean(-1), x.std(-1, unbiased=False))).numpy())
        return np.stack(output)
    train, val, test = [vectors(split[k]) for k in ("train", "validation", "test")]
    train_y, val_y = [labels(split[k]) for k in ("train", "validation")]
    scaler = StandardScaler().fit(train)
    train, val, test = [scaler.transform(x) for x in (train, val, test)]
    best, selected, audits = None, None, []
    for c in (0.3, 1, 3, 10):
        for gamma in (0.25 / 256, 1 / 256, 4 / 256):
            model = SVC(C=c, gamma=gamma, kernel="rbf", probability=True, random_state=args.seed)
            model.fit(train, train_y)
            val_scores = model.predict_proba(val)[:, 1]
            threshold = operating_threshold(val_y, val_scores)
            m = score_metrics(val_y, val_scores, threshold)
            key = (m["tp"], m["auc"], -m["fp"], -c, -gamma)
            audits.append(dict(C=c, gamma=gamma, threshold=threshold, **m))
            if best is None or key > best:
                best, selected = key, (model, val_scores, threshold, c, gamma)
    model, val_scores, threshold, c, gamma = selected
    joblib.dump({"scaler": scaler, "model": model, "threshold": threshold}, args.out / "rbf-svm.joblib")
    write_csv(args.out / "rbf-svm_grid.csv", audits)
    return {"validation": val_scores, "test": model.predict_proba(test)[:, 1]}, threshold, {"C": c, "gamma": gamma}


def prior(split, path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {r["sample_id"]: r for r in csv.DictReader(f)}
    scores = {}
    for part in ("validation", "test"):
        subset = split[part]
        assert all(rows[r["sample_id"]]["split"] == part and rows[r["sample_id"]]["actual"] == r["label"]
                   for r in subset)
        scores[part] = np.asarray([float(rows[r["sample_id"]]["score"]) for r in subset])
    thresholds = {float(r["threshold"]) for r in rows.values()}
    assert len(thresholds) == 1
    return scores, thresholds.pop(), {"best_epoch": 7, "epochs_run": 12, "prior_run": True}


def main():
    p = argparse.ArgumentParser()
    for key in ("splits", "manifest", "audio", "cache", "prior", "out"):
        p.add_argument(f"--{key}", required=True, type=Path)
    p.add_argument("--models", nargs="+", choices=MODELS)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    split = partition(args.splits)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name() if device.type == 'cuda' else device}", flush=True)
    data = torch.load(args.cache, map_location="cpu", weights_only=True)["features"]
    stats = band_stats(split["train"], data)
    names = args.models or MODELS
    if set(names) & WAVE:
        wave_data, wave_stats = load_wave(args, split)
    summary_file = args.out / "metrics.json"
    summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}
    for name in (["CNN+Mamba"] if "CNN+Mamba" not in summary else []) + names:
        if name in summary:
            continue
        if name == "CNN+Mamba":
            scores, threshold, detail = prior(split, args.prior)
        elif name == "RBF-SVM":
            scores, threshold, detail = svm(data, split, args)
        else:
            d, s = (wave_data, wave_stats) if name in WAVE else (data, stats)
            scores, threshold, detail = neural(name, d, s, split, args, device)
        predictions = []
        summary[name] = dict(threshold=threshold, **detail)
        for part, p in scores.items():
            y = labels(split[part])
            summary[name][part] = score_metrics(y, p, threshold)
            predictions.extend(dict(sample_id=r["sample_id"], split=part, actual=int(a), score=float(value),
                                    predicted_ng=int(value >= threshold)) for r, a, value in zip(split[part], y, p))
        write_csv(args.out / f"{slug(name)}_predictions.csv", predictions)
        summary_file.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        print(f"{name}: {summary[name]['test']}", flush=True)


if __name__ == "__main__":
    main()
