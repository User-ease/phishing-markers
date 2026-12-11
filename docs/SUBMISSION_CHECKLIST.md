# Course deliverables and evidence

The team lead, Arsen Aitayev, reports that the instructor approved the project topic via Moodle. The course syllabus distinguishes the following assessments. This checklist describes evidence in the project repository. It has no submission or grading status.

| Assessment | Week | Evidence in this repository |
|---|---:|---|
| A1 · Data preparation and MLP-based intrusion detection | 2 | The project has an email MLP; the A1 network experiment is completed in `assignments/a1/A1_Aitayev_Ekhlakov_Suyundik.ipynb` (executed end to end, Restart & Run All, no errors), and the same notebook plus an HTML export is submitted on Moodle. |
| A2 · CNN for phishing URLs and LSTM/GRU for logs | 4 | Separate URL and log sequence experiments, classical comparisons and their error analysis are unverified. |
| Midterm · Project milestone 1 | 5 | Research question, seven-paper matrix, data, grouped splits and classical baseline in the [handoff](RESEARCH_HANDOFF.md) and [report](REPORT.md). |
| A3 · Autoencoder, Transformer and model explainability | 7 | Network anomaly detection, URL Transformer, calibration and the separate A3 report are unverified. |
| A4 · Robustness evaluation and deployment prototype | 9 | The project includes marker withholding, source shift, offline inference and a model card. A separately evaluated mitigation, monitoring prototype and A4 submission are unverified. |
| Endterm · Project milestone 2 | 10 | Three paired neural seeds, classical refit ablations, robustness, source holdouts and [paper-style report](REPORT.pdf). |
| Final exam · Defence of the project | Exam session | [Report](REPORT.pdf), [seven slides](DEFENCE_SLIDES.pdf), [model card](MODEL_CARD.md), [demo and questions](DEFENCE.md), reproducible notebook and code. Each student answers in English. |

Source: *Deep Learning in Cybersecurity* syllabus, §§3–4 and final assessment description, pp. 6–10. Actual submission dates and grades are recorded by the course.

## Contributions

The full run was executed in Colab. The archive, local classical comparison and limitations are documented in [reviewer checks](REVIEW_CHECKS.md). Company or model names in Git author fields do not establish who personally checked an experiment.

| Member | Evidence attributable to date | Personal review to record |
|---|---|---|
| Arsen Aitayev | Repository commits in his name and team-lead confirmation of topic approval | Identify the checks personally performed and link evidence. |
| Alan Ekhlakov | Member listed in the project. Individual work has not been verified here. | Record actual work and an artifact or reproducible check. Suggested preparation covers link extraction and coverage. |
| Aidos Suyundik | Member listed in the project. Individual work has not been verified here. | Record actual work and an artifact or reproducible check. Suggested preparation covers sender parsing and fusion. |

Each member can add the date, action, result and a commit, section or notebook cell when their review is complete. An independent peer's replication and the team's spoken rehearsal remain unconfirmed.
