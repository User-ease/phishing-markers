import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import demo
from scripts.verify_full_run import verify_row
from src.evaluate import metrics


def test_empty_coverage_rejects_reported_operating_metric():
    frame = pd.DataFrame({"has_links": [False], "label": [0]})
    row = dict(model="links", scope="all_emails", source=None, scenario="clean",
               **metrics([0], [float("nan")], threshold=0.4))
    verify_row("classical", row, frame, frame)
    row["accuracy"] = 1
    with pytest.raises(ValueError, match="undefined operating point"):
        verify_row("classical", row, frame, frame)


def test_explicit_missing_demo_model_never_loads_a_smoke_fallback(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    smoke = Path("results/verified/smoke/classical_models.joblib")
    smoke.parent.mkdir(parents=True)
    smoke.touch()
    monkeypatch.setattr(sys, "argv", ["demo", "--models", "absent.joblib"])
    with pytest.raises(SystemExit) as error:
        demo.main()
    assert error.value.code == 2
    assert "models file not found: absent.joblib" in capsys.readouterr().err
