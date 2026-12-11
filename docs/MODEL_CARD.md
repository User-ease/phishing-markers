# Model card — Link, Text or Sender? (verified pipeline)

## Model summary

Offline research prototype comparing three email-marker families — message
text, links and sender — as specialists, as one combined logistic-regression
model, as fixed-mean/stacked fusions, and as a compact PyTorch MLP
(text-only vs. text+link+sender, seeds 0–2).

## Intended use

- Inspecting how much each marker family contributes to detection of the
  corpus's binary source label, on identical message subsets, under
  withheld-marker and held-out-source conditions.
- Course research and error inspection.

Out of scope: production phishing filtering, real-time scoring, decisions
about real senders, and any claim about phishing specifically (see
Limitations).

## Data

- Corpus: `amrithanandini/phishing-email-rich-dataset-v2`, pinned revision
  `8063e4a0f6f5d6ebffcbdc339e2e3001cf9b71b1` (Hugging Face).
- 79,154 records read; 79,143 retained (2 empty after strict redaction,
  9 conflicting-label duplicates excluded). 69,648 groups.
- Grouped partitions: train 47,485 / validation 15,829 / test 15,829.
  Groups (exact/normalized text, long bodies, numeric templates, SimHash
  over word trigrams) never cross partitions; the verifier found 0 exact
  canonical-text overlaps across the main splits.
- Target: binary source label mixing phishing and other unwanted mail.
  Every Nazario message is positive; Enron/Ling have no sender field.

## Features

- **Text:** subject + body after strict redaction of recognized URLs,
  addresses, sender headers/names; TF-IDF (1–2 grams) for classical models.
- **Links:** counts, lengths, host counts, IP-host and www-host flags from
  supplied links plus links extracted from the text.
- **Sender:** presence, lengths, digit/hyphen counts, domain entropy,
  popular-domain flag. Specialists abstain when their input is absent.

## Performance (full grouped test; see docs/FULL_RUN_RESULTS.md)

Common cohort (5,188 test emails with both optional markers), AP:

| Model | AP | ROC-AUC |
|---|---:|---:|
| Text specialist | 0.999226 | 0.999445 |
| Link specialist | 0.832058 | 0.869182 |
| Sender specialist | 0.710718 | 0.760160 |
| General logistic regression | 0.998788 | 0.998937 |
| Fixed mean | 0.993182 | 0.994927 |
| Stacking | 0.999134 | 0.999363 |

On all 15,829 test emails, general logistic regression AP 0.998833 vs.
text 0.998690. PyTorch fusion minus text AP by seed: −0.000453, +0.001502,
−0.000021 (mean +0.000343) — small and inconsistent. Thresholds maximize
F1 on a validation slice and are fixed before test; the local classical refit differed in AP by at most 0.000059 on the two clean
headline cohorts and 0.001237 across all classical slices.

## Limitations and risks

- The benchmark label is a source label for a spam/phishing mixture, on a
  near-balanced corpus. Results describe this benchmark, not deployed
  phishing prevalence on representative benign mail.
- Scores are close to ceiling on the main test; the meaningful differences
  appear under source holdout (AP ≈ 0.89–0.97) and at fixed thresholds
  (withholding both optional markers moved general-model FPR from 1.66%
  to 3.13% on affected messages while AP barely moved).
- One ceas template group contributes 1,344 rows (17% of test positives);
  see docs/REVIEW_CHECKS.md.
- Strict redaction can retain semantic cues or miss obfuscated URL forms;
  marker availability is corpus-dependent (e.g. no sender for Enron/Ling).
- The structural verifier checks stored reports and cohorts; it does not
  refit models. The classical refit check above partially closes that gap
  for the classical suite only.

## Reproduction

```bash
python -m scripts.prepare_data                      # pinned corpus -> data/verified
python -m scripts.run_grid --only classical         # full classical suite + demo artifact
python -m scripts.run_grid --only transfer          # five source holdouts
python -m scripts.run_grid --only neural            # PyTorch, seeds 0-2, CPU
python -m scripts.verify_full_run <export.zip>      # structural verification
python -m scripts.demo                              # score the built-in example
```

Portable Colab notebook: `Phishing_Markers_Colab.ipynb` (regenerate with
`python -m scripts.build_colab Phishing_Markers_Colab.ipynb`).

## AI disclosure

AI coding assistance (ChatGPT/Codex and OpenCode) was used to audit and
revise code, generate the portable notebook and draft documentation.
Team members must record which results and sources they independently
checked before submission; see `docs/SUBMISSION_CHECKLIST.md`.
