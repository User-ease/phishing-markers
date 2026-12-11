"""Score a synthetic example or a local JSON email using the trained classical pipeline."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import sender_features, url_features
from src.markers import message_urls, strict_text

EXAMPLE = {
    "subject": "Tuesday study group",
    "body": "The library confirmed our reservation. The agenda is the literature review.",
    "sender": "Study Group <library@example.org>",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, help="Path to an explicit classical model artifact")
    parser.add_argument("--message", type=Path, help="Local JSON with subject, body, sender and optional urls")
    args = parser.parse_args()
    explicit_models = args.models is not None
    args.models = args.models or Path("results/verified/classical_models.joblib")
    if not args.models.is_file():
        smoke = Path("results/verified/smoke/classical_models.joblib")
        if not explicit_models and smoke.is_file():
            print(f"Full models not found at {args.models}; using smoke models {smoke} "
                  "(run the full classical suite to train the full artifact).", file=sys.stderr)
            args.models = smoke
        else:
            parser.error(f"models file not found: {args.models} (run scripts.run_grid --only classical first)")
    email = json.loads(args.message.read_text(encoding="utf-8")) if args.message else EXAMPLE
    text = f"{email.get('subject', '')} [SEP] {email.get('body', '')}"
    sender = email.get("sender", "")
    supplied_urls = email.get("urls", [])
    links = url_features(message_urls(text, supplied_urls))
    sender_markers = sender_features(sender)
    frame = pd.DataFrame([dict(
        **links, **sender_markers,
        text_masked=strict_text(text, supplied_urls, sender),
        has_links=links["url_n"] > 0, has_sender=sender_markers["snd_missing"] == 0,
    )])
    study, thresholds = joblib.load(args.models)
    predictions = study.predict(frame)
    response = {}
    for name, scores in predictions.items():
        score = float(scores[0])
        threshold = thresholds[name]
        response[name] = {
            "score": round(score, 5) if np.isfinite(score) else None,
            "flagged": score >= threshold if threshold is not None and np.isfinite(score) else None,
        }
    print(json.dumps(response, indent=2))


if __name__ == "__main__":
    main()
