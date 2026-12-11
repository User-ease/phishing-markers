# Reviewer checks (executed locally, 2026-12-11)

These checks were run on this machine against the pinned benchmark
(`data/verified/benchmark.parquet`, 79,143 rows) and the full Colab export.
They are AI-assisted executions; team members should spot-check the excerpts
in the workspace and confirm each item before defending it.

## 1. Largest template group

- Group 8 contains **1,344 messages (17.0% of the 7,911 positive test
  messages)**, all in the **test** split, all from **ceas**, all label 1.
- Texts are a single template family ("My Custom Alert" alerts differing by
  headline and timestamp): length 514–573 chars (median 535),
  `has_sender` ≈ 99.9%, `has_links` = 0%.
- Top-5 group sizes: 1344, 987, 979, 961, 449.
- Interpretation: the whole group sits in one partition, so there is no
  cross-split leakage (the verifier confirmed 0 exact canonical-text
  overlaps and group-disjoint splits). However, one ceas template family
  contributes a sixth of all test positives, which can skew the ceas slice
  of the main test. Removing that group from local classical predictions leaves 14,485
  rows. Text AP changes from 0.998715 to 0.998229, general from 0.998829
  to 0.998321 and stacking from 0.998494 to 0.998010. The group contains
  no common-cohort rows. See `docs/CLASSICAL_SCORE_AUDIT.json`.


## 2. Flag and link-availability consistency

- In the benchmark, `has_links` vs `url_n > 0`: **0 mismatches** (79,143 rows).
  `has_sender` vs `snd_missing == 0`: **0 mismatches**.
- In the legacy prepared files (79,154 rows), `url_count > 0` vs non-empty
  `urls` list: **0 mismatches**.
- Random sample of 500 legacy rows (seed 0): all **1,010 / 1,010 supplied
  URLs occur verbatim** in the message text. In **33 / 500 rows** the text
  also contains URL-like strings that are absent from the supplied list —
  the supplied list is therefore not exhaustive, which is why the pipeline
  additionally extracts links from the text (including spaced forms).
  Residual risk: obfuscated forms the rules miss can still leak semantic
  context into the text path after redaction.

## 3. Split and coverage extremes (from `data/verified/manifest.json`)

- Enron and Ling have `has_sender = 0` in every split; sender coverage is a
  corpus property, not a model property.
- Every Nazario row is positive in every split, so ROC-AUC/AP/FPR are
  undefined there by design (coverage and recall only).
- Link coverage ranges from ~13% (Nazario test: 41/313) to ~80%
  (SpamAssassin test: 931/1,162). Specialist comparisons use the common
  both-markers cohort (5,188 test emails) to keep denominators equal.

## 4. Manual look at stored error samples (10 FP + 10 FN per model)

Test-set reference (median text length 572 chars; `has_links` 0.428;
`has_sender` 0.579). Samples are the highest-confidence errors per class from
`results/verified/colab_full/classical.json`; texts below are the strictly
redacted model input, truncated.

| Model | Kind | Sources | has_links | has_sender | Median len |
|---|---|---|---:|---:|---:|
| text | FP | ceas 6, spamassassin 2, enron 2 | 0.20 | 0.80 | 393 |
| text | FN | enron 4, ceas 4, spamassassin 2 | 0.40 | 0.60 | 2074 |
| general | FP | enron 5, ceas 3, spamassassin 2 | 0.30 | 0.50 | 538 |
| general | FN | ceas 4, spamassassin 3, nazario 2, enron 1 | 0.40 | 0.90 | 552 |
| stacked | FP | ceas 4, enron 4, spamassassin 1, ling 1 | 0.90 | 0.50 | 1136 |
| stacked | FN | ceas 5, nazario 2, spamassassin 2, enron 1 | 0.20 | 0.90 | 492 |

Examples examined (redacted text, truncated):

- text FP, ceas, score 0.937: a forwarded message ("Fwd: … Good: Your wife
  is pregnant. Bad: It's triplets…") — forwarded/news-style benign mail
  resembles malicious templates.
- text FP, spamassassin, score 0.936: a celebrity-news snippet ("Quitting
  Music… Britney 'wants to quit music'") — tabloid/news wording.
- text/general FN, enron, score ≈0.02: a long paper-review discussion
  thread in informal/abbreviated style — this selected text FN sample has long messages (median 2,074 chars).
- general FN, spamassassin, score 0.015: a mailing-list digest header block
  with no persuasive body text left after redaction.
- stacked FP, ceas, score 0.978: an account-notification message ("Your
  Verizon Wireless Account Number ending with…") — legitimate notifications
  share the "account alert" evidence pattern.
- stacked FN, ceas, scores ≈0.003: bulk newsletter templates ("… SALE 47%
  OFF Food Network Newsletter … click here … Subscribe | Unsubscribe")
  with a gibberish prefix — promotional bulk mail labelled positive that
  reads as a benign newsletter.

Shared-evidence summary (10 samples per cell; treat as qualitative):

- The inspected false negatives include long discussion/forward threads and in
  bulk-newsletter templates whose visible text is benign after redaction.
- The inspected false positives include forwards, news snippets and account
  notifications — messages whose legitimate function mimics alert templates.
- With n=10 per cell, rate differences (e.g. stacked FP `has_links` 0.90)
  are descriptive only.

## 5. Independent local refit of the classical suite

The classical suite was retrained locally (Python 3.15.2, scikit-learn
1.10.0; Colab used Python 3.13.18) into a temporary directory and its AP
values compared with `results/verified/colab_full/classical.json`:

- A fresh `python -m scripts.check_classical_scores` compared local per-message
  predictions to all 110 archived classical rows. Each rank metric is
  defined on 92 rows. The other 18 agree on undefined status.
- Across the two clean headline cohorts, maximum |ΔAP| is 0.000059.
  Across all slices the maximum is **0.001237** (stacking on Ling).
  Maximum |ΔROC-AUC| is **0.000267** (fixed mean on SpamAssassin).
  These are differences between fits. Original Colab scores are unavailable.
- Across 1,000 paired resamples of the 5,042 common-cohort groups, the
  local general-minus-text AP difference was −0.000454 (95% percentile
  interval −0.001004 to +0.000017). This interval conditions on the fitted
  models. It does not account for retraining or shifts to new sources.
- The locally trained artifact was copied to
  `results/verified/classical_models.joblib` (git-ignored; regenerate with
  `python -m scripts.run_grid --only classical`), which makes
  `python -m scripts.demo` work without flags. If the full artifact is
  absent, the demo now falls back to the smoke artifact and says so on
  stderr.

## 6. Still open for human sign-off

- [ ] Spot-check the excerpts above in the workspace and confirm the notes.
- [ ] Confirm the source-label documentation wording (spam/phishing mix).
- [ ] Record each member's checked items in the contribution statement.
