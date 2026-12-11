# Link, Text or Sender? Which Markers Detect Phishing Emails Best?

Course project for Deep Learning in Cybersecurity at Astana IT University, 2026–2027. Team members are Arsen Aitayev, Alan Ekhlakov and Aidos Suyundik.

We measure how much email text, URL features and sender features contribute when all markers are present, when some are missing and when the source corpus changes. The current public corpus provides binary source labels for a mixture of spam and phishing. Benchmark scores refer to those labels.

The full Colab run is complete. See the [results and model-use notes](docs/FULL_RUN_RESULTS.md) for the comparison, error analysis and verification command.

## Documentation

- [Final report (PDF)](docs/REPORT.pdf) · [source](docs/REPORT.md)
- [Defence slides](docs/DEFENCE_SLIDES.pdf) · [live demo and individual questions](docs/DEFENCE.md)
- [Model card](docs/MODEL_CARD.md)
- [Reviewer checks](docs/REVIEW_CHECKS.md)
- [Submission checklist](docs/SUBMISSION_CHECKLIST.md) — course milestones, individual assignments, AI disclosure and contributions
- [Research handoff](docs/RESEARCH_HANDOFF.md) — protocol, label semantics, related-work matrix

Verified evidence committed for reviewers: `data/verified/manifest.json` and
`results/verified/colab_full/` (full-run JSON reports + structural verification
record; these paths are normally git-ignored and were force-added). Large
parquet/model artifacts stay local and regenerable. Legacy random-split
results under `results/*.json` and `results/robustness_summary.txt` are kept
only as an audit reference for the original pipeline — use the verified
`results/verified/` reports for all course comparisons.

## Run in Google Colab

Open the portable `Phishing_Markers_Colab.ipynb` using **File → Upload notebook**. Use a standard CPU runtime. **Runtime → Run all** prepares the pinned corpus, runs the tests, evaluates the classical models and source holdouts, trains the PyTorch models on three seeds, and exports the JSON reports in a ZIP.

The notebook carries the project source. It uses the PyTorch that comes with Colab and installs the other pinned dependencies in a project-local package directory in the runtime. Keep `MODE = "full"` for the experiment or set `MODE = "smoke"` for an integration check. Completed suites can be reused in the same runtime.

Build a fresh copy after edits by running:

```bash
python -m scripts.build_colab Phishing_Markers_Colab.ipynb
```

## Local checks

Install the project requirements into a Python environment. PyTorch is needed for the neural suite and can be installed using the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m scripts.prepare_data
python -m scripts.run_grid --quick --only classical
python -m scripts.run_grid --quick --only transfer
python -m scripts.demo --models results/verified/smoke/classical_models.joblib
python -m scripts.demo   # uses results/verified/classical_models.joblib if present, else falls back to the smoke artifact with a warning
```

The preparation script uses the [pinned dataset revision](https://huggingface.co/datasets/amrithanandini/phishing-email-rich-dataset-v2/tree/8063e4a0f6f5d6ebffcbdc339e2e3001cf9b71b1). For an offline run, enable `HF_HUB_OFFLINE=1` after caching that revision. `--legacy-cache` reads the original columns from the two local prepared Parquets and records that input choice separately.

`scripts.run_grid --only neural --quick` checks the PyTorch path on the small sample. Omitting `--quick` enables full experiments. Metrics and model artifacts are local to `results/verified/`. See the [research and review handoff](docs/RESEARCH_HANDOFF.md) for the protocol, label semantics, literature and review tasks.
