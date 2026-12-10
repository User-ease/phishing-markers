"""Build a portable Colab notebook from the current project source."""

import argparse
import base64
import hashlib
import io
import json
import textwrap
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PROJECT = Path(__file__).resolve().parents[1]


def _cell(kind, source, name):
    cell = dict(cell_type=kind, id=name, metadata={}, source=source.strip().splitlines(keepends=True))
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def write_notebook(path, cells):
    metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    }
    path.write_text(json.dumps(dict(cells=cells, metadata=metadata, nbformat=4, nbformat_minor=5),
                               indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def source_archive():
    archive = io.BytesIO()
    files = [PROJECT / "requirements.txt", *(
        path for folder in ("src", "scripts", "tests") for path in (PROJECT / folder).glob("*.py")
    )]
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zipped:
        for path in sorted(files):
            entry = ZipInfo(path.relative_to(PROJECT).as_posix())
            zipped.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED)
    return archive.getvalue()


def build(path):
    archive = source_archive()
    digest = hashlib.sha256(archive).hexdigest()
    literals = "\n".join(f"    {part!r}" for part in
                         textwrap.wrap(base64.b64encode(archive).decode("ascii"), 96))
    bootstrap = f"""
from pathlib import Path
from zipfile import ZipFile
import base64
import hashlib
import io
import os
import subprocess
import sys

MODE = "full"  # Use "smoke" for a short pipeline check.
if MODE not in {{"full", "smoke"}}:
    raise ValueError("MODE must be 'full' or 'smoke'")

bundle = base64.b64decode(
{literals}
)
expected = {digest!r}
if hashlib.sha256(bundle).hexdigest() != expected:
    raise ValueError("The bundled source is damaged. Reopen the original notebook.")
project = Path.cwd() / ("phishing-markers-" + expected[:12])
project.mkdir(exist_ok=True)
with ZipFile(io.BytesIO(bundle)) as source:
    source.extractall(project)
python = Path(sys.executable)
deps = project / ".pydeps"
package_env = os.environ.copy()
package_env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(deps), package_env.get("PYTHONPATH"))))

def run(*args):
    subprocess.run([str(python), *args], cwd=project, env=package_env, check=True)
"""
    install = """
requirements = project / "requirements.txt"
stamp = deps / (".installed-" + hashlib.sha256(requirements.read_bytes()).hexdigest())
if not stamp.is_file():
    subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "-q",
                    "--target", str(deps), "--upgrade", "-r", str(requirements)], cwd=project, check=True)
    stamp.touch()
run("-c", "import torch; print('PyTorch:', torch.__version__, '| experiments use CPU')")
run("-m", "pytest", "-q")
"""
    prep = """
data = project / "data/verified"
if not all((data / filename).is_file() for filename in ("benchmark.parquet", "manifest.json")):
    run("-m", "scripts.prepare_data")
else:
    print("Using prepared corpus in this runtime. The training commands verify its checksum.")
output = project / "results/verified"
if MODE == "smoke":
    output = output / "smoke"

def study(suite):
    path = output / (suite + ".json")
    if path.exists():
        import json
        report = json.loads(path.read_text())
        manifest = json.loads((data / "manifest.json").read_text())
        if report["mode"] == MODE and report["input_sha256"] == manifest["benchmark_sha256"]:
            print("Saved suite already exists:", path.name)
            return
    quick = ("--quick",) if MODE == "smoke" else ()
    run("-m", "scripts.run_grid", "--only", suite, *quick)
"""
    export = """
import json

baseline = json.loads((output / "classical.json").read_text())
print("Mode:", baseline["mode"])
for row in baseline["metrics"]:
    if row["scenario"] == "clean" and row["scope"] == "both_markers":
        ap = row["average_precision"]
        roc = row["roc_auc"]
        print(f"{row['model']:25s} AP={ap} ROC-AUC={roc} n={row['scored']}")
print("\\nNeural Average Precision over three seeds")
for row in json.loads((output / "neural.json").read_text())["summary"]:
    if row["scenario"] == "clean" and row["scope"] == "all_emails":
        print(row["model"], row["ap_mean"], "SD", row["ap_sd"])

bundle_out = project / ("phishing-markers-results-" + MODE + ".zip")
with ZipFile(bundle_out, "w") as zipped:
    zipped.write(data / "manifest.json", "dataset_manifest.json")
    for name in ("classical", "transfer", "neural"):
        zipped.write(output / (name + ".json"), name + ".json")
print("Results archive:", bundle_out)
"""
    cells = [
        _cell("markdown", """
# Link, Text or Sender?

**Запуск в Google Colab.** Откройте этот файл через **File → Upload notebook**. Выберите обычный CPU runtime и нажмите **Runtime → Run all**. Код проекта уже в ноутбуке. Colab скачает открытый корпус Hugging Face и выполнит обучение в облаке.

Режим `full` запускает полный эксперимент. Режим `smoke` проверяет пайплайн на сокращённой выборке. Отчёт хранит режим запуска и контрольную сумму корпуса. Целевая метка отражает исходную смесь спама и фишинга.
""", "intro"),
        _cell("code", bootstrap, "project"),
        _cell("markdown", "## Окружение и тесты", "env-title"),
        _cell("code", install, "environment"),
        _cell("markdown", "## Подготовка корпуса и независимых групп", "data-title"),
        _cell("code", prep, "corpus"),
        _cell("markdown", "## Классические модели, объединение и абляции", "classic-title"),
        _cell("code", 'study("classical")', "classical"),
        _cell("markdown", "## Перенос на пять отложенных источников", "transfer-title"),
        _cell("code", 'study("transfer")', "transfer"),
        _cell("markdown", "## PyTorch на трёх seed", "neural-title"),
        _cell("code", 'study("neural")', "neural"),
        _cell("markdown", "## Метрики и архив JSON", "results-title"),
        _cell("code", export, "results"),
        _cell("code", "from google.colab import files\nfiles.download(str(bundle_out))", "download"),
    ]
    write_notebook(path, cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.output)


if __name__ == "__main__":
    main()
