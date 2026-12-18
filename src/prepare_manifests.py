"""Build private experiment manifests from the local phone audio corpus."""
import argparse
import csv
from pathlib import Path

from train_phone_audio import write_csv


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = read(args.audio / "评分与分类.csv")
    devices = {r["样本编号"]: r["设备SN"]
               for r in read(args.audio / "01_友商机台" / "评分与分类.csv")}
    assert len(source) == len({r["样本编号"] for r in source}) == 1122
    args.out.mkdir(exist_ok=True, parents=True)
    for kind in ("REC", "SPK"):
        for task in ("classification", "regression"):
            records = []
            target, source_target = ("target_label", "标签") if task == "classification" else (
                "target_rs_raw", "实测评分_原始值")
            for row in source:
                if row["类型"] != kind or not row[source_target]:
                    continue
                sample = row["样本编号"]
                serial = devices.get(sample)
                group = f"B1_SN_{serial}" if serial else ""
                if kind == "REC" and row["批次"].startswith("02_") and row["样本类别"] == "金机":
                    group = "B2_REC_金机"
                assert (args.audio / row["波形路径"]).is_file()
                records.append({
                    "sample_id": sample, "audio_path": row["波形路径"], "audio_type": kind,
                    target: row[source_target], "batch": row["批次"], "source_category": row["样本类别"],
                    "known_group": group, "note": row["备注"],
                })
            write_csv(args.out / f"{kind}_{task}.csv", records)


if __name__ == "__main__":
    main()
