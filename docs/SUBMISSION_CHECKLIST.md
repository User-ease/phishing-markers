# Submission checklist

## 1. Topic approval (record)

**Status: confirmed by the instructor via Moodle** (reported by the team
lead, Arsen Aitayev, 2026-12-11). No approval e-mail needs to be sent; the
draft below is kept only as a record of topic, hypothesis and data.

- [x] Topic approved (Moodle, per team lead, 2026-12-11)
- [ ] Team lead: paste the Moodle approval reference here when uploading:
      ________

**Subject:** Project topic approval — Link, Text or Sender? Which Markers Detect Phishing Emails Best

Dear instructor,

Our team of three (Arsen Aitayev, Alan Ekhlakov, Aidos Suyundik) would like
to propose the following topic for the course project.

**Topic:** Link, Text or Sender? Which markers detect phishing emails
best — combining a URL model with email-text and sender markers.

**Hypothesis:** the three marker groups differ not in which is strongest on
average, but in robustness: their contribution changes when moving across
email sources and when a marker is missing or distorted (links redacted
from the text, missing sender field). We compare three single-marker
specialists, one combined model and two fusions on identical message
subsets, under source holdout and withheld-marker conditions. Preliminary
full-benchmark results (grouped splits, strict text redaction) suggest text
dominates headline Average Precision, while link/sender effects appear
mainly at fixed operating thresholds and vary by source — exactly the
conditional behaviour the hypothesis predicts.

**Data:** pinned revision of
`amrithanandini/phishing-email-rich-dataset-v2` on Hugging Face (79,143
retained emails from CEAS, Enron, Ling, Nazario, SpamAssassin), grouped
train/validation/test splits. We report results as a source-label benchmark
because the binary label mixes phishing with other unwanted mail.

**AI disclosure:** we used AI coding assistants (ChatGPT/Codex, OpenCode)
to audit and revise code, generate the portable Colab notebook and draft
documentation. Experimental results were executed and verified by running
the pipeline; each member checks and defends their own part.

Please let us know if the topic is approved.

## 2. AI disclosure statement (for the report / Moodle upload)

"AI coding assistants (ChatGPT/Codex and OpenCode) were used for code
audit and revision, notebook generation and documentation drafting. All
reported metrics come from executed pipeline runs archived in this
repository (`results/verified/colab_full/`, verification record included).
Each team member verified the parts listed in the contribution statement
below and can explain them individually."

## 3. Contribution statement (factual; update as teammates commit)

Repository: https://github.com/User-ease/phishing-markers

Git authors recorded up to commit `fc7b630`: Arsen Aitayev (5 commits),
Codex AI assistant (3 commits). Alan Ekhlakov and Aidos Suyundik have no
commits yet — add GitHub usernames and let each member push their own
review/fix commits so individual contributions are visible:

- [ ] Alan Ekhlakov — GitHub username: ________  Defence area (to confirm
  with the team): link features, link-availability audit
  (`docs/REVIEW_CHECKS.md` §2), spot-check of error excerpts (§4).
- [ ] Aidos Suyundik — GitHub username: ________  Defence area (to confirm
  with the team): sender features and coverage, fusion behaviour under
  withheld markers, transfer-fold spot-checks.
- [x] Arsen Aitayev — pipeline, grouped splits, full Colab run,
  verification, reviewer checks, report/model-card drafts.

Each member must be able to explain their defence area and the linked
commits without assistance.

## 4. Deliverables checklist

- [x] Grouped data/splits + manifest (`data/verified/manifest.json`,
  force-added to git for reviewers; large parquet stays regenerable and
  git-ignored).
- [x] Baseline + specialists + general model + fusions, 3 seeds (neural).
- [x] Ablations (refit without family) and missing-marker scenarios.
- [x] Source-holdout transfer suite (5 folds).
- [x] Error analysis (`docs/REVIEW_CHECKS.md`, `docs/FULL_RUN_RESULTS.md`).
- [x] Final report source `docs/REPORT.md` (+ HTML rendering) — convert to
  the required submission format/length if Moodle specifies one.
- [x] Model card `docs/MODEL_CARD.md`.
- [x] Demo: `python -m scripts.demo` (full artifact via
  `python -m scripts.run_grid --only classical`; smoke fallback automatic).
- [x] Portable Colab notebook `Phishing_Markers_Colab.ipynb`.
- [x] `python -m pytest -q` — 24 passed, 1 skipped (local venv, 2026-12-11).
- [x] Branch pushed, draft PR #1 opened
      (https://github.com/User-ease/phishing-markers/pull/1); merge decision
      is the team's.
- [ ] A1–A4 uploads in Moodle at weeks 2/4/7/9; midterm (week 5) and final
  (week 10) submissions in English. (Uploads are done by the team lead;
  content artifacts are ready in this repository.)
- [ ] Each member rehearses their own defence part.
