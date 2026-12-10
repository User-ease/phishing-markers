"""Серия экспериментов: все модели x три сида. Сводка в results/grid_summary.json."""

import json
from pathlib import Path

from src.train import ALL_MODELS, train_one

SEEDS = [0, 1, 2]


def main():
    summary = {}
    for kind in ALL_MODELS:
        rows = []
        for seed in SEEDS:
            res = train_one(kind, seed)
            rows.append(res["metrics"])
            print(kind, seed, rows[-1])
        summary[kind] = rows
    Path("results").mkdir(exist_ok=True)
    Path("results/grid_summary.json").write_text(json.dumps(summary, indent=2))
    print("grid summary saved")


if __name__ == "__main__":
    main()