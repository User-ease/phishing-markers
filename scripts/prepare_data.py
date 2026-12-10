"""Скачивание набора, подсчёт маркеров, сохранение в data/.

Запуск из корня репозитория:  python -m scripts.prepare_data
Работает и в Colab (там набор скачивается с Hugging Face).
"""

import json
from pathlib import Path

from datasets import load_dataset

from src.markers import has_sender, mask_links

DATASET = "amrithanandini/phishing-email-rich-dataset-v2"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def prepare_split(df, split_name):
    df = df.copy()
    df["text_masked"] = [mask_links(t, u) for t, u in zip(df["combined_text"], df["urls"])]
    df["has_links"] = df["url_count"] > 0
    df["has_sender"] = df["sender"].map(has_sender)
    df["split"] = split_name
    return df


def main():
    DATA_DIR.mkdir(exist_ok=True)
    ds = load_dataset(DATASET)
    manifest = {"dataset": DATASET, "splits": {}}
    for split_name in ("train", "test"):
        df = prepare_split(ds[split_name].to_pandas(), split_name)
        out = DATA_DIR / f"{split_name}_prepared.parquet"
        df.to_parquet(out, index=False)
        manifest["splits"][split_name] = {
            "rows": int(len(df)),
            "with_links": int(df["has_links"].sum()),
            "with_sender": int(df["has_sender"].sum()),
        }
        print(split_name, manifest["splits"][split_name], "->", out.name)
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("manifest saved")


if __name__ == "__main__":
    main()