# Full run results

The CPU run completed in Google Colab with Python 3.13.18, scikit-learn 1.10.0 and PyTorch 2.14.1+cpu. It retained 79,143 messages and used 47,485 for training, 15,829 for validation and 15,829 for the main test. The target is the corpus's binary source label for a mixture of spam and phishing.

The export was checked against the byte-identical local benchmark. The checks covered all 200 metric rows, cohort sizes and label counts, operating metrics derived from the confusion counts, five source holdouts, and six neural fits across three seeds. Exact canonical text had zero intersections between the main partitions. The validator checks stored outputs and does not refit models or recalculate the rank metrics from per-message scores.

## Main test

The table uses the same 5,188 test emails for each row. Every message in this subset had both optional markers.

| Model | Average Precision | ROC-AUC | F1 | False-positive rate |
| --- | ---: | ---: | ---: | ---: |
| Text specialist | 0.999226 | 0.999445 | 0.985955 | 1.66% |
| Link specialist | 0.832058 | 0.869182 | 0.740239 | 34.07% |
| Sender specialist | 0.710718 | 0.760160 | 0.609202 | 78.72% |
| General logistic regression | 0.998788 | 0.998937 | 0.988473 | 1.14% |
| Fixed mean | 0.993182 | 0.994927 | 0.969711 | 2.02% |
| Stacking | 0.999134 | 0.999363 | 0.984112 | 1.92% |

The text specialist had the highest AP on the common cohort. At each model's validation-selected threshold, general logistic regression produced 35 false positives and 14 false negatives in this cohort. Text produced 51 false positives and nine false negatives. The different thresholds trade false alarms against missed positives.

On all 15,829 test emails, general logistic regression had AP 0.998833 and text had AP 0.998690. This small difference and the reverse ordering on the common cohort make the benefit conditional on the evaluation cohort.

## PyTorch comparison

Both models were trained on seeds 0, 1 and 2. AP is shown on all 15,829 test emails.

| Seed | Text MLP | Text plus link and sender MLP | Fusion minus text |
| --- | ---: | ---: | ---: |
| 0 | 0.997494 | 0.997041 | −0.000453 |
| 1 | 0.997107 | 0.998609 | +0.001502 |
| 2 | 0.998586 | 0.998565 | −0.000021 |
| Mean | 0.997729 | 0.998072 | +0.000343 |
| Sample SD | 0.000767 | 0.000893 | |

Fusion improved AP on one of three paired seeds. The experiment supports, at most, a small and inconsistent mean gain on the grouped test. The three seeds measure training variability and do not establish statistical significance or transfer to another email corpus.

## Transfer and missing markers

| Held-out source | Text AP | General logistic AP | Stacking AP |
| --- | ---: | ---: | ---: |
| CEAS | 0.963775 | 0.951124 | 0.973479 |
| Enron | 0.912968 | 0.904763 | 0.893421 |
| Ling | 0.934932 | 0.929405 | 0.929253 |
| Nazario | Undefined | Undefined | Undefined |
| SpamAssassin | 0.974606 | 0.931853 | 0.974051 |

Stacking gained about 0.0097 AP on held-out CEAS and lost about 0.0195 on held-out Enron relative to text. All 1,565 held-out Nazario messages were positive. Text recall there was 70.35%, and an ROC-AUC, AP or false-positive rate would provide no two-class comparison under this protocol.

On the same 10,755 test emails that had at least one optional marker to remove, withholding both marker families moved general logistic regression from 1.66% to 3.13% FPR at its fixed validation threshold. AP on that affected cohort changed from 0.999190 to 0.999025. This illustrates why a near-constant ranking metric can coexist with a material threshold-level change.

## Error analysis and use

On the grouped test, text alone missed 89 positive messages and raised 149 false alarms. Enron accounted for 51 of those missed positives and 66 false alarms. In the held-out Enron fold, the false-positive rate for text was 26.45%, compared with 2.09% on Enron's slice of the main test. Treat the held-out and main-test figures as separate deployment conditions.

This is an offline research prototype for inspecting marker behavior on the supplied source labels. Its thresholds were chosen for F1 on validation data. The benchmark is close to class-balanced, sender coverage varies by source, and strict text redaction can retain semantic cues or miss some formats. A new release intended to measure phishing specifically needs confirmed phishing annotations, representative benign mail and an independent evaluation. Report the results as a source-label benchmark until then.

## Evidence

The Colab ZIP contains the dataset manifest and the three full JSON reports. The reviewer archive includes those original outputs and a separate structural verification report. Run the following from the repository after preparing the pinned corpus:

```bash
python -m scripts.verify_full_run /path/to/phishing-markers-results-full.zip
```
