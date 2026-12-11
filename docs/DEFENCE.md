# Project defence in English

## Six-minute demonstration with one minute in reserve

Open the seven-slide PDF and a terminal in the project directory. The first two commands below use the full model prepared on the project machine. The original Colab JSON reports are in `results/verified/colab_full/`. Preparation and training are done ahead of the timed demonstration. On a fresh checkout, the portable notebook reproduces the experiment. To build the demo model locally, prepare the benchmark and run `python -m scripts.run_grid --only classical`.

| Time | Slide or action | Speaking cue |
|---|---|---|
| 0:00–0:40 | 1 · Question | Could a reader rank the same emails more accurately by adding links and sender information? Our outcome is the source's mixed spam/phishing label. |
| 0:40–1:20 | 2 · Data | Show the three split sizes. Related templates stay together. Explain why the common cohort contains fewer messages. |
| 1:20–2:00 | 3 · Methods | Compare identical test rows. Explain the two validation roles and what a threshold controls. |
| 2:00–2:50 | 4 · Common cohort | Read the specialist ranking and the 51 versus 35 false alarms. Point out the extra five misses. |
| 2:50–3:30 | 5 · Source shift | Compare CEAS and Enron. The effect of stacking changes direction. |
| 3:30–4:10 | 6 · Neural comparison | Fusion wins on one paired seed. State the small mean improvement and its limits. |
| 4:10–5:30 | Live demo | Run both commands below. Read the link specialist's abstention for the first email and the presence of a score for the second. |
| 5:30–6:00 | 7 · Interpretation | Distinguish held-out-source evaluation and a real deployment. Give one limitation and one next experiment. |

Run from the repository root using the local project interpreter.

```bash
.venv/bin/python -m scripts.demo --models results/verified/classical_models.joblib
.venv/bin/python -m scripts.demo --models results/verified/classical_models.joblib --message docs/demo_with_link.json
```

Both inputs describe the same benign study group. The second supplies an example.org URL. In the packaged full model, text scores 0.36849 on both examples. The link score changes from null to 0.73764. A finite score means the specialist received an input. A flag uses the model's frozen threshold. These invented messages illustrate program behaviour and have no role in reported accuracy.

## Individual questions (up to three minutes per student)

- **Why can AP approach one?** The assembled sources contain repeated styles and templates, and their labels include ordinary spam. Grouping removes exact overlaps across the main splits. Source holdouts show that transfer is harder.
- **Why compare on 5,188 emails?** Every model sees the same labels and messages there. Scoring each specialist only where its input exists would otherwise mix model quality and cohort selection.
- **How does a missing marker differ from an ablation?** Withholding removes input after training while preserving thresholds. The ablation fits another classifier and selects its own threshold using validation data.
- **What did adding both markers buy?** On the common cohort the general model produced 35 false alarms and 14 misses. Text produced 51 and nine. The preferred operating point depends on the cost of each error.
- **What exactly was replicated?** Local classical predictions give 92 AP and 92 ROC-AUC comparisons. Colab neural and transfer summaries were checked against the benchmark and archive. Original per-message predictions for those suites are unavailable.
- **What did you do personally?** Name one action actually taken, show its evidence and explain its result and limitation. Record it in the contribution statement after completing it.
