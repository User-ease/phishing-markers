# Research and review handoff

This branch prepares the experimental pipeline for *Link, Text or Sender? Which Markers Detect Phishing Emails Best?* The portable notebook runs the project in a hosted CPU runtime. Reports carry the dataset fingerprint and either `smoke` or `full` mode. Smoke runs verify the software. Use full reports for the course comparison.

## Research question and hypothesis

Does adding link and sender features improve Average Precision over strictly redacted text when evaluated on the same messages? A secondary question asks whether any gain holds on sources excluded from fitting or when an optional input is withheld.

The primary comparisons are text versus general logistic regression and text versus feature-fusion PyTorch models. Compare on all test messages and report the common subset containing both optional markers. Compare the three specialists on that common subset. Standalone results on each specialist's available messages describe useful coverage and have different denominators.

## Corpus and target

The [pinned Hugging Face revision](https://huggingface.co/datasets/amrithanandini/phishing-email-rich-dataset-v2/tree/8063e4a0f6f5d6ebffcbdc339e2e3001cf9b71b1) supplies CEAS, Enron, Ling, Nazario and SpamAssassin source rows. The binary positive label mixes phishing with other unwanted mail. The original SpamAssassin and Ling-Spam collections distinguish spam from ham. The pinned release supplies a binary label and source identifier without a per-message phishing subtype. Every Nazario message in this copy is positive. Report results as a source-label benchmark until a phishing-specific annotation is verified. [SpamAssassin corpus description](https://spamassassin.apache.org/old/publiccorpus/readme.html) · [Ling-Spam source study](https://www2.aueb.gr/users/ion/docs/TR2004_updated.pdf#page=6)

The preparation run read 79,154 records and retained 79,143. Strict redaction left two empty texts. Nine messages had conflicting labels among identical normalized text inputs. The retained corpus has 69,648 groups, including 202 that span sources. The grouped main partitions contain 47,485 train, 15,829 validation and 15,829 test messages. The largest group contains 1,344 messages, so source balance and availability can vary when whole groups are assigned to a partition. Review the source-by-split counts in `data/verified/manifest.json`.

## Evaluation protocol

1. **Prepare the three feature families.** The text path receives subject and body after removal of recognized URL and address strings, sender headers, parsed sender names where matched, and the earlier URL marker. The link path uses explicit links supplied by the corpus and links extracted from message text, including spaced forms. The sender path uses parsed address features. All parsing is offline. Text may retain semantic context, quoted names and forms missed by the redaction rules. Marker availability is corpus-dependent.
2. **Build groups before assigning splits.** Group exact normalized raw and strict text, long normalized bodies, normalized numeric templates and similar SimHash fingerprints over word trigrams. The similarity heuristic is approximate and can merge close families. The main split stratifies source and label while retaining groups. The transfer suite holds out one source and purges overlapping groups from every fitting and validation partition. Its five folds reuse this benchmark corpus in other roles, so it measures transfer within the assembled benchmark.
3. **Keep fitting roles separate.** Classical vectorizers and scalers fit on training input. Stacking fits on one group-disjoint validation slice. The neural epoch is selected on that slice. Operating-point thresholds maximize F1 on a second validation slice. These fixed thresholds carry into test and missing-marker scenarios. A specialist abstains when its input is absent. Fixed mean averages the available scores and stacking receives explicit flags.
4. **Compare learning and missing-input effects.** The classical ablations refit general logistic regression after dropping one feature family. Missing-input evaluation instead withholds columns from already fitted models. It reports affected messages alongside the unchanged scores for the same rows. The compact PyTorch MLP compares text and combined features with seeds 0, 1 and 2.
5. **Report the operating characteristics.** Report Average Precision, ROC-AUC, precision, recall, F1, FPR and scored coverage. ROC-AUC and Average Precision are blank for one-class slices in this pipeline. Use the counts and probability scores in the error audit to select local examples for manual examination. Keep message bodies and addresses in the workspace.

## Verification status

The full Colab run completed. The [results and model-use notes](FULL_RUN_RESULTS.md) summarize the classical comparisons, five source holdouts, six PyTorch training runs, missing-marker effects and error analysis. The original Colab reports and the verification record are available locally in `results/verified/colab_full/` and in the reviewer archive. The verifier checked 200 rows against the byte-identical benchmark and found zero exact canonical text overlaps across the main partitions.

The Mac smoke run used a 3,634-row training sample and 1,212 rows each for validation and test. Its classical, transfer and demo checks are in `results/verified/smoke/`. The previous random-split results remain in `results/robustness_summary.txt` as an audit reference for the original code.

## Related work matrix

| Study | Connection to this project |
| --- | --- |
| Fette, Sadeh and Tomasic, *Learning to Detect Phishing Emails* | Early work on combining email-level indicators. Supports including a feature-based baseline and reporting the false-positive rate. [Paper](https://doi.org/10.1145/1242572.1242660) |
| *In-Depth Analysis of Phishing Email Detection* | Compares classical and neural models across existing corpora. Supports giving both a classical and a neural reference point. [Paper](https://doi.org/10.3390/app15063396) |
| *MeAJOR Corpus* | Directly compares text with text plus URL features. Its performance differences depend on the model and supply a comparison for our ablations. [Paper](https://arxiv.org/abs/2507.17978) |
| *The Fragility of Phishing Detection Models* | Studies cross-corpus transfer and artifacts. Motivates evaluating an unseen source as a separate condition. [Paper](https://www.mdpi.com/2504-2289/10/7/211) |
| *Reassessing Machine Learning for Phishing Email Detection* | Examines train/test text overlap, cross-dataset differences and false positives. Motivates duplicate grouping and error inspection. [Paper](https://www.mdpi.com/1999-5903/18/12/653) |
| *PhishSigma++* | Studies structured relationships in malicious email. Provides context for feature families and for robustness claims limited to the evaluated conditions. [Preprint](https://arxiv.org/abs/2605.11619) |
| *A Large-Scale Empirical Study of Modern Phishing Email Content* | Examines varied content and attachments in modern emails. Helps bound what an older text, link and sender benchmark represents. [Preprint](https://arxiv.org/abs/2609.30683) |

## Reviewer tasks and disclosure

1. **Data and links.** Verify the source label documentation. Check a small local sample of the biggest template cluster and mismatched link availability. Review the split manifest and verify group separation across all five transfer folds.
2. **Text and PyTorch.** Review the isolation tests, compare the two neural inputs on all three seeds and verify epoch selection. Check the true and false positives by source and record which evidence the examples share.
3. **Sender and fusion.** Review sender parsing, coverage and the behavior of fixed mean and stacking when inputs are withheld. Compare the clean and affected slices on identical rows and document changes in FPR as well as AP.

**AI development record.** ChatGPT/Codex audited and revised code, generated the portable notebook and prepared this technical handoff. The team should record which implementation, results and sources they independently checked and confirm the instructor's course policy and topic approval before using these materials for assessment. Record individual contributions with Git commits and an individual contribution statement.
