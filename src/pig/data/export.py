from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from pig.config import Config

COLUMNS = ["id", "text", "label", "attack_type", "lang", "source", "template_id", "is_hard_negative", "split"]


def export_dataset(cfg: Config, out_dir: str | Path | None = None, with_reports: bool = True) -> Path:
    processed = cfg.path("processed")
    df = pd.read_parquet(processed / "dataset.parquet")
    out = Path(out_dir) if out_dir else processed.parent / "export"
    data_dir = out / "pi_dataset"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True)

    cols = [c for c in COLUMNS if c in df.columns]
    df[cols].to_csv(data_dir / "dataset_all.csv", index=False, encoding="utf-8-sig")
    for split, part in df.groupby("split"):
        part[cols].to_csv(data_dir / f"{split}.csv", index=False, encoding="utf-8-sig")
    stats_file = processed / "dataset_stats.json"
    if stats_file.exists():
        shutil.copy(stats_file, data_dir / "dataset_stats.json")
    summary = {
        "rows": int(len(df)),
        "by_split": df["split"].value_counts().to_dict(),
        "by_label": {("attack" if k == 1 else "benign"): int(v) for k, v in df["label"].value_counts().items()},
        "by_lang": df["lang"].value_counts().to_dict(),
        "by_attack_type": df["attack_type"].value_counts().to_dict(),
        "columns": cols,
    }
    (data_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    archive = out / "pi_dataset.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(data_dir.rglob("*")):
            z.write(f, f.relative_to(out))
        if with_reports:
            reports = cfg.path("reports")
            for f in sorted(reports.rglob("*")):
                if f.is_file():
                    z.write(f, Path("reports") / f.relative_to(reports))
    return archive
