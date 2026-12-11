---
title: "Link, Text or Sender? Which Markers Detect Phishing Emails Best"
subtitle: "Combining a URL model with email-text and sender markers — grouped benchmark study"
author: "Arsen Aitayev, Alan Ekhlakov, Aidos Suyundik"
date: "Astana IT University, Deep Learning in Cybersecurity, 2026-2027"
---

# Abstract

We ask whether adding link and sender features improves Average Precision
(AP) over strictly redacted email text when all models are evaluated on
exactly the same messages, and whether any gain survives transfer to a
held-out source or withholding an optional marker. On a grouped,
leakage-controlled benchmark of 79,143 emails, the text specialist achieves
the highest AP on the common both-markers cohort (0.999226), ahead of the
general logistic regression (0.998788) and stacking (0.999134); link
(AP 0.832) and sender (0.711) specialists are far weaker alone. On all test
emails the ordering flips by a negligible margin (general 0.998833 vs.
text 0.998690), classical ablations that drop a feature family change AP by
at most 0.0003, and a PyTorch fusion beats its text-only twin on one of
three seeds (mean ΔAP +0.0003). The defensible gains of links and sender
appear not in the headline ranking score but at fixed operating thresholds
and under corpus shift, where they are also inconsistent. We therefore
report the result as conditional: on this benchmark, text dominates;
optional markers help or hurt depending on cohort, threshold and source.

# 1. Introduction and hypothesis

Phishing detectors commonly combine three evidence families: what the
message says, where its links point, and who sent it. Prior work often
reports a single combined model, which hides whether the extra families
actually help once the text is properly isolated from them.

**Research question.** Does adding link and sender features improve
Average Precision over strictly redacted text when evaluated on the same
messages? As a secondary question, does any gain hold on sources excluded
from fitting, or when an optional input is withheld?

**Hypothesis.** The three marker groups differ less in strength on average
than in robustness: their contribution changes across sources and when a
marker is missing or distorted. We test this by comparing three
single-marker specialists, one combined model, two fusions and a neural
pair, on (i) a common cohort where every marker is present, (ii) all test
emails, (iii) five leave-one-source-out folds, and (iv) missing-marker
scenarios at fixed thresholds.

# 2. Related work

- **Fette, Sadeh and Tomasic, *Learning to Detect Phishing Emails***
  combined email-level indicators early on and reported false-positive
  rates; we follow that precedent with a feature-based baseline and
  threshold-level reporting. https://doi.org/10.1145/1242572.1242660
- ***In-Depth Analysis of Phishing Email Detection*** compares classical
  and neural models across corpora, motivating both a classical and a
  neural reference point here. https://doi.org/10.3390/app15063396
- ***MeAJOR Corpus*** directly compares text with text plus URL features;
  its model-dependent differences are the closest precedent for our
  ablations. https://arxiv.org/abs/2507.17978
- ***The Fragility of Phishing Detection Models*** studies cross-corpus
  transfer and artifacts, motivating the held-out-source condition.
  https://www.mdpi.com/2504-2289/10/7/211
- ***Reassessing Machine Learning for Phishing Email Detection*** examines
  train/test text overlap and false positives, motivating duplicate
  grouping and error inspection. https://www.mdpi.com/1999-5903/18/12/653
- ***PhishSigma++*** studies structured relationships in malicious email
  and bounds robustness claims to evaluated conditions.
  https://arxiv.org/abs/2605.11619
- ***A Large-Scale Empirical Study of Modern Phishing Email Content***
  bounds what an older text/link/sender benchmark can represent.
  https://arxiv.org/abs/2609.30683

# 3. Data and target semantics

The pinned Hugging Face revision of
`amrithanandini/phishing-email-rich-dataset-v2`
(`8063e4a0f6f5d6ebffcbdc339e2e3001cf9b71b1`) supplies CEAS, Enron, Ling,
Nazario and SpamAssassin rows. Preparation read 79,154 records and retained
79,143 (2 empty after strict redaction; 9 conflicting-label duplicates).
The retained corpus has 69,648 groups; 202 groups span sources.

**Target warning.** The binary positive label mixes phishing with other
unwanted mail; the release provides no per-message phishing subtype, and
every Nazario message is positive. We therefore report results as a
*source-label benchmark* throughout. Operationally, sender availability is
a corpus property (Enron and Ling have no sender in any split), and link
coverage varies strongly by source, e.g. in the test split: CEAS
4,341/7,831 with links and 7,708 with sender; Enron 1,235/5,951 and 0;
Ling 224/572 and 0; Nazario 41/313 and 305 (all 313 positive);
SpamAssassin 931/1,162 and 1,158.

# 4. Protocol

**Marker isolation.** Text receives subject and body after removal of
recognized URL/address strings, sender headers and matched sender names,
which limits direct access to recognized marker strings. Links use
both corpus-supplied URLs and links extracted from the text (including
spaced forms); a local audit found all 1,010 supplied URLs in a 500-row
sample verbatim in the text, while 33/500 rows contained additional
URL-like strings absent from the supplied list. Sender features are parsed
address statistics (presence, lengths, digit/hyphen counts, domain entropy,
popular-domain flag). A specialist abstains when its input is absent.

**Grouping before splitting.** Groups join exact normalized raw and strict
text, long normalized bodies, numeric templates and similar SimHash
fingerprints over word trigrams (an approximate heuristic that can merge
close families). The main split (train 47,485 / validation 15,829 / test
15,829) stratifies source and label while keeping groups whole; the
largest group has 1,344 messages. The transfer suite holds out one source
and purges overlapping groups from every fitting partition (Enron purge
251 rows; SpamAssassin 216; others 0).

**Fitting roles.** Vectorizers and scalers fit on training input only.
Stacking and neural epoch selection use one group-disjoint validation
slice; operating-point thresholds maximize F1 on a second validation slice
and are then frozen for test and missing-marker scenarios. This separation
is what makes the fixed- and stacked-fusion numbers comparable.

**Comparisons.** Classical ablations *refit* the general model without one
feature family (learning effect), while missing-marker evaluation
*withholds columns* from already fitted models (deployment effect) and
reports affected rows against their unchanged clean reference. Primary
metrics are AP and ROC-AUC, plus precision/recall/F1/FPR at the frozen
threshold and scored coverage. AP/ROC-AUC are undefined (blank) for
one-class slices such as Nazario.

# 5. Models

Classical suite: TF-IDF (1–2 grams) + logistic regression for text; logistic
regression on six link features and seven sender features for the
specialists; a general logistic regression over TF-IDF plus scaled tabular
features; fixed-mean fusion of available specialist scores; and stacking
(logistic regression on specialist probabilities plus availability flags).
Neural suite: a compact PyTorch MLP trained on text embeddings alone and
on text plus link/sender features. A TF-IDF-weighted sum of learned
32-dimensional vectors feeds a 32-unit ReLU layer with dropout 0.2.
AdamW (learning rate 0.004, batches of 256) trains for six epochs per
seed. Validation AP selects the checkpoint for seeds 0, 1 and 2.

# 6. Results

## 6.1 Main test, common cohort

All rows use the same 5,188 test emails that have both optional markers.

| Model | AP | ROC-AUC | F1 | FPR |
|---|---:|---:|---:|---:|
| Text specialist | 0.999226 | 0.999445 | 0.985955 | 1.66% |
| Link specialist | 0.832058 | 0.869182 | 0.740239 | 34.07% |
| Sender specialist | 0.710718 | 0.760160 | 0.609202 | 78.72% |
| General logistic regression | 0.998788 | 0.998937 | 0.988473 | 1.14% |
| Fixed mean | 0.993182 | 0.994927 | 0.969711 | 2.02% |
| Stacking | 0.999134 | 0.999363 | 0.984112 | 1.92% |

The text specialist has the highest AP here. At each model's own
validation threshold, general logistic regression makes fewer false alarms
(35 FP, 14 FN) than text (51 FP, 9 FN) in this cohort: the threshold trades
false alarms against missed positives, so "which is best" already depends
on the operating criterion. Fixed-mean fusion is worse than text alone —
weak specialists dilute a strong one — while stacking essentially ties
text (ΔAP −0.00009).

A paired bootstrap using the **local refit** resampled the common cohort's
5,042 groups with replacement 1,000 times (seed 41). The general-minus-text
AP difference was −0.000454, with a percentile 95% interval from −0.001004
to +0.000017. The interval includes zero. It describes test-group sampling
variation conditional on the two fitted models and the observed corpus.

## 6.2 All test emails and ablations

On all 15,829 test emails, general logistic regression (AP 0.998833)
edges out text (0.998690) by 0.00014 — the reverse ordering of the common
cohort, at negligible magnitude. Refitting without a family barely moves
AP: without links 0.998807, without sender 0.998810 (all emails); on the
common cohort both ablations are marginally *above* the full general model
(0.999059 and 0.998898 vs. 0.998788). Standalone specialists on their own
available rows (different denominators, reported for coverage only):
links score 6,772 emails at AP 0.807882; sender scores 9,171 at AP
0.798608 — notably higher than sender's 0.710718 on the common cohort,
a cohort-composition effect rather than a model improvement.

## 6.3 Neural comparison

AP on all 15,829 test emails, seeds 0–2: text MLP 0.997494 / 0.997107 /
0.998586 (mean 0.997729); fusion MLP 0.997041 / 0.998609 / 0.998565
(mean 0.998072). Fusion wins on one of three paired seeds; the mean gain
(+0.000343) is within seed variability and establishes neither significance
nor transfer.

## 6.4 Transfer to held-out sources

| Held-out source | Text AP | General AP | Stacking AP |
|---|---:|---:|---:|
| CEAS | 0.963775 | 0.951124 | 0.973479 |
| Enron | 0.912968 | 0.904763 | 0.893421 |
| Ling | 0.934932 | 0.929405 | 0.929253 |
| Nazario | undefined | undefined | undefined |
| SpamAssassin | 0.974606 | 0.931853 | 0.974051 |

Stacking gains ≈0.0097 AP on held-out CEAS but loses ≈0.0195 on held-out
Enron relative to text; the general model never beats text under transfer
in this table. All 1,565 held-out Nazario messages are positive (text
recall 70.35%), so no two-class metric exists there. Transfer within this
assembled benchmark is not transfer to a new corpus.

## 6.5 Missing markers at fixed thresholds

On the 10,755 test emails that had at least one optional marker to remove,
withholding both families moves the general model from a clean-reference
FPR of 1.66% to 3.13% at its frozen threshold, while AP changes only from
0.999190 to 0.999025. Withholding links alone: FPR 1.49% → 2.56%;
sender alone: 1.43% → 2.41%. A near-constant ranking metric thus coexists
with a material threshold-level change — the clearest sense in which
marker *availability*, not marker *strength*, drives deployment behaviour.

# 7. Error analysis

On the grouped test, text alone misses 89 positives and raises 149 false
alarms; Enron accounts for 51 missed positives and 66 false alarms. In the
held-out Enron fold the text FPR is 26.45%, versus 2.09% on Enron's slice
of the main test — separate deployment conditions that must not be
averaged away. AI-assisted review of the ten most confident errors of each type per model
(`docs/REVIEW_CHECKS.md`) found examples of missed positives in long
discussion/forward threads (median 2,074 chars in the text sample) and by
bulk-newsletter templates that read as benign after redaction, and false
alarms on forwards, news snippets and account notifications. The selection
by confidence limits what these examples say about typical errors.
One CEAS template group contributes 1,344 test positives (17% of test
positives); all belong to the test split. Excluding this group from the local classical
refit leaves 14,485 test emails. Text AP falls from 0.998715 to 0.998229
and general AP from 0.998829 to 0.998321. Their ordering persists. The
5,188-message common cohort contains no member of this group.

# 8. Limitations

1. **Label semantics.** The target is a corpus source label for a
   spam/phishing mixture on a near-balanced corpus, not verified phishing
   on representative benign mail. A phishing-specific study needs confirmed
   annotations and an independent corpus.
2. **Ceiling and cohort dependence.** Main-test APs sit at 0.998–0.999;
   ordering flips between cohorts at the 1e-4 level. Claims must name the
   cohort, threshold and source condition.
3. **Redaction residue.** Strict redaction can retain semantic context
   (quoted names, partly obfuscated forms) and supplied link lists are not
   exhaustive (33/500 sampled rows), so isolation is strong but not perfect.
4. **Verification scope.** The structural verifier checks stored reports,
   cohorts, confusion-derived metrics and consistency relations; it does
   not refit models or recompute rank metrics from scores. Scores from a local classical refit yield 92 defined AP and
   ROC-AUC comparisons across 110 rows. Maximum absolute AP difference is
   0.000059 on the two clean headline cohorts and 0.001237 across all rows
   (stacking on Ling). Maximum ROC-AUC difference is 0.000267. Neural and
   source-holdout rank metrics still rely on the archived Colab reports.
5. **Seed variability.** Three seeds measure training variance only; they
   do not establish statistical significance.

# 9. Conclusion

Text ranks the mixed source labels most accurately among the three
single-marker models on the same 5,188 messages. Adding both marker
families to a logistic model changes AP by −0.000438 on this cohort and
+0.000143 on the full test. At their selected thresholds the combined and
text models make different trade-offs. The combined model produces 16
fewer false alarms and misses five more positives on the common cohort.
Source holdouts and three paired neural runs give no consistent advantage
to fusion. A phishing-specific conclusion needs independently annotated
messages and evaluation on a new corpus.

# Appendix A. Reproducibility

Pinned data revision and full protocol: `docs/RESEARCH_HANDOFF.md`.
Full numeric tables: `docs/FULL_RUN_RESULTS.md`. Reviewer audit trail:
`docs/REVIEW_CHECKS.md`. Model card: `docs/MODEL_CARD.md`.
Portable Colab notebook: `Phishing_Markers_Colab.ipynb`
(regenerate with `python -m scripts.build_colab Phishing_Markers_Colab.ipynb`).

```bash
python -m pytest -q
python -m scripts.prepare_data
python -m scripts.run_grid --only classical
python -m scripts.run_grid --only transfer
python -m scripts.run_grid --only neural
python -m scripts.verify_full_run /path/to/phishing-markers-results-full.zip
python -m scripts.check_classical_scores
python -m scripts.demo
```

The full Colab export was verified against the byte-identical local
benchmark: 200 metric rows (110 classical + 60 transfer + 30 neural),
partition sizes 47,485/15,829/15,829, zero exact canonical-text overlaps
across main splits, six neural training runs. Export SHA-256
`7854aae41978a1a9585fd8c634da686a2c8d7eed1291323b2a75faf70be7b0cc`;
benchmark SHA-256
`4af3061dea592a41f8b68c2182e6b7074169f911851f42ca55a4db033b42fe41`.

# Appendix B. Disclosure and contributions

AI coding assistance (ChatGPT/Codex and OpenCode) was used to audit and
revise code, generate the portable notebook and draft documentation. The
team lead reports that the instructor approved the topic. Members can
record individually checked items in `docs/SUBMISSION_CHECKLIST.md`; individual
contributions are tracked with Git commits and that checklist.

# Appendix C. Thresholds and per-source detail

Frozen validation thresholds and common-cohort confusion counts
(5,188 test emails; positives 2,115):

| Model | Threshold | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|
| Text | 0.508938 | 2106 | 51 | 3022 | 9 |
| Links | 0.461425 | 1858 | 1047 | 2026 | 257 |
| Sender | 0.311734 | 1986 | 2419 | 654 | 129 |
| General | 0.497240 | 2101 | 35 | 3038 | 14 |
| Fixed mean | 0.515117 | 2049 | 62 | 3011 | 66 |
| Stacking | 0.327902 | 2106 | 59 | 3014 | 9 |
| General w/o links | 0.533799 | 2097 | 38 | 3035 | 18 |
| General w/o sender | 0.495801 | 2105 | 42 | 3031 | 10 |

The sender specialist's low threshold (0.312) with 2,419 false positives on
3,073 negatives illustrates why its AP (0.711) cannot be read as deployment
readiness: ranking above chance is compatible with an unusable operating
point. Conversely, the selected thresholds produce 35 versus 51 false alarms and 14
versus nine missed positives for general and text respectively. The
comparison does not isolate the effect of threshold choice from the scores.

Per-source AP on the main test (clean scenario; Nazario omitted because
AP is undefined for a single-class slice):

| Source | Text | General | Stacking |
|---|---:|---:|---:|
| CEAS | 0.999531 | 0.999681 | 0.999309 |
| Enron | 0.997804 | 0.998158 | 0.997875 |
| Ling | 0.981390 | 0.989013 | 0.978372 |
| SpamAssassin | 0.991156 | 0.989936 | 0.990659 |

Within-source ordering is again inconsistent (general best on CEAS/Enron,
text best on SpamAssassin, stacked never best), reinforcing the
conditional conclusion of Section 9. Note these are *within-source* main
test slices with source-matched training data, unlike the held-out-source
transfer results of Section 6.4, where APs drop to 0.89–0.97.
