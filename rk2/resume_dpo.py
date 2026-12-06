"""Resume the original experiment after preference collection, keeping its pinned checkout."""
import argparse
import csv
from importlib.metadata import version
import hashlib
import json
import os
import subprocess
import sys
import uuid
import zipfile
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from trial_recovery import recover_trial


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def valid_archive(archive, manifest, run):
    if not archive.is_file():
        return False
    required = {"run/" + name for name in (
        "report/RK2_report.pdf","report/RK2_report.md","evaluation_summary.json","evaluation_pairs.jsonl",
        "preference_train.jsonl","preference_dev.jsonl","trials.csv","selection.json","training_manifest.json",
        "dpo_adapter/adapter_model.safetensors","dpo_adapter/adapter_config.json","runtime.json",
        "evaluation_metrics.csv","generation_candidates.json","generation_test.json","preference_summary.json",
        "candidates_train.jsonl","candidates_dev.jsonl","preference_tasks.jsonl","preference_labels.jsonl",
        "bench_sft.jsonl","bench_dpo.jsonl","test_tasks.jsonl","test_labels.jsonl","private/test_map.jsonl",
        "private/preference_mapping.json","report/dpo_curves.png","report/test_outcomes.png")}
    required.update(f"run/trials/{name}/{file}" for name, _, _ in manifest["trials"]
                    for file in ("complete.json", "history.jsonl"))
    try:
        with zipfile.ZipFile(archive) as z:
            entries = z.namelist()
            listed = dict(line.split("  ", 1)[::-1] for line in z.read("MANIFEST.sha256").decode().splitlines())
            if (len(entries) != len(set(entries)) or set(listed) != set(entries) - {"MANIFEST.sha256"}
                    or not required <= set(listed)):
                return False
            if (signature(json.loads(z.read("run/training_manifest.json"))) != signature(manifest)
                    or json.loads(z.read("run/runtime.json"))["code_commit"] != read_json(run/"runtime.json")["code_commit"]):
                return False
            selection = json.loads(z.read("run/selection.json"))
            evaluation = json.loads(z.read("run/evaluation_summary.json"))
            if (selection["adapter_sha256"] != listed["run/dpo_adapter/adapter_model.safetensors"]
                    or evaluation["n"] != 30 or sum(evaluation["counts"].values()) != 30):
                return False
            for sp in ("train", "dev"):
                if listed[f"run/preference_{sp}.jsonl"] != manifest["preference_sha256"][sp]:
                    return False
            rows = [json.loads(line) for line in z.read("run/evaluation_pairs.jsonl").splitlines() if line.strip()]
            if len(rows) != 30 or len({r["qa_id"] for r in rows}) != 30:
                return False
            if not z.read("run/report/RK2_report.pdf").startswith(b"%PDF-"):
                return False
            for name, expected in listed.items():
                with z.open(name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        return False
            return True
    except (zipfile.BadZipFile, KeyError, TypeError, ValueError, EOFError):
        return False


def ready_selection(run, manifest):
    """The distribution intentionally contains only the selected adapter, plus both histories."""
    try:
        rows = []
        receipts = {}
        for name, beta, lr in manifest["trials"]:
            folder = run/"trials"/name
            receipt = read_json(folder/"complete.json")
            row = receipt["row"]
            if (receipt["signature"] != signature(manifest) or row["trial"] != name or
                    (row["beta"], row["learning_rate"]) != (beta, lr) or
                    sha(folder/"history.jsonl") != receipt["history_sha256"]):
                return False
            rows.append(row)
            receipts[name] = receipt
        winner = min(rows, key=lambda r: (-r["eval_accuracy"], r["selected_epoch"], r["learning_rate"], r["beta"]))
        selected = read_json(run/"selection.json")
        good = receipts[winner["trial"]]
        if (any(selected.get(k) != val for k, val in winner.items())
                or selected["adapter_sha256"] != good["sha256"]
                or sha(run/"dpo_adapter/adapter_model.safetensors") != good["sha256"]
                or sha(run/"dpo_adapter/adapter_config.json") != good["config_sha256"]):
            return False
        with (run/"trials.csv").open(encoding="utf-8", newline="") as stream:
            summary = list(csv.DictReader(stream))
        return len(summary) == len(rows) and all(
            all(saved.get(k) == str(v) for k, v in row.items()) and
            saved.get("selected") == str(int(row["trial"] == winner["trial"]))
            for row, saved in zip(rows, summary))
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def shelve(run, paths):
    existing = [p for p in paths if p.exists()]
    if not existing:
        return
    keep = run.parent/("rk2_before_recovery_" + uuid.uuid4().hex[:12])
    keep.mkdir()
    for path in existing:
        rel = path.relative_to(run) if path.is_relative_to(run) else Path(path.name)
        target = keep/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)
    print(f"Сохранены предыдущие результаты: {keep}", flush=True)


def protect_test_outputs(run):
    settings = run/"generation_test.json"
    downstream = [run/f for f in ("bench_dpo.jsonl","bench_sft.jsonl","test_tasks.jsonl","test_labels.jsonl",
        "test_labels_template.jsonl","test_judge_log.json","private/test_map.jsonl","evaluation_pairs.jsonl",
        "evaluation_summary.json","evaluation_metrics.csv","report")]
    if settings.exists():
        try:
            previous = read_json(settings)["adapter_sha256"]["dpo"]
        except (KeyError, ValueError, TypeError):
            previous = None
        if previous == {f: sha(run/"dpo_adapter"/f) for f in ("adapter_config.json", "adapter_model.safetensors")}:
            return
    shelve(run, [settings, *downstream])


def stage(code, run, script, *arguments):
    command = [sys.executable, "-u", str(code/script), *map(str, arguments)]
    tail = deque(maxlen=20)
    with (run/"pipeline.log").open("a", encoding="utf-8", buffering=1) as log:
        line = f"\n[{datetime.now(timezone.utc).isoformat()}] {' '.join(command[2:])}\n"
        print(line, end="", flush=True)
        log.write(line)
        with subprocess.Popen(command, cwd=code, env={**os.environ, "MPLBACKEND": "Agg"} if script == "report.py" else None,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
                tail.append(line)
            if process.wait():
                raise SystemExit(f"Этап {script} остановился. Последние сообщения:\n" + "".join(tail))


def resume(code, rk1, run):
    manifest = read_json(run/"training_manifest.json")
    runtime = read_json(run/"runtime.json")
    archive = run.parent/"rk2_submission.zip"
    for sp, expected in manifest["preference_sha256"].items():
        if sha(run/f"preference_{sp}.jsonl") != expected:
            raise ValueError(f"Контрольная сумма preference_{sp}.jsonl отличается от обучающего журнала.")
    if valid_archive(archive, manifest, run):
        print(f"Готовый архив этого эксперимента проверен. Файл для скачивания: {archive}", flush=True)
        return
    for name, expected in manifest["code_sha256"].items():
        if sha(code/name) != expected:
            raise ValueError(f"Для продолжения откройте исходную ревизию запуска: отличается {name}.")
    commit = subprocess.check_output(["git","-C",str(code),"rev-parse","HEAD"],text=True).strip()
    if commit != runtime["code_commit"]:
        raise ValueError(f"Исходный запуск использовал ревизию {runtime['code_commit']}, сейчас открыта {commit}.")
    print("Используются ранее собранные пары и исходная ревизия обучения.", flush=True)
    if ready_selection(run, manifest):
        print("Проверены обе записи обучения, журналы, выбор победителя и его веса.", flush=True)
    else:
        import torch
        if not torch.cuda.is_available():
            raise ValueError("Для продолжения обучения подключите исходную среду с GPU.")
        if (torch.cuda.get_device_name() != manifest["device"] or torch.version.cuda != manifest["cuda"]
                or any(version(name) != old for name, old in manifest["versions"].items())):
            raise ValueError("Подключите GPU и окружение исходного запуска, записанные в training_manifest.json.")
        for name, expected in manifest["source_sha256"].items():
            if sha(rk1/"artifacts/course_adapter"/name) != expected:
                raise ValueError(f"Контрольная сумма исходного адаптера отличается: {name}")
        for name, _, _ in manifest["trials"]:
            recover_trial(run, run/"trials"/name, signature(manifest))
        stage(code, run, "train_dpo.py", "--rk1", rk1, "--run", run, "--seed", manifest["seed"])
    protect_test_outputs(run)
    stage(code, run, "generate.py", "test", "--rk1", rk1, "--out", run)
    stage(code, run, "evaluate.py", "blind", "--rk1", rk1, "--out", run)
    if runtime["auto_judge"]:
        stage(code, run, "judge.py", "test", "--out", run)
    stage(code, run, "evaluate.py", "score", "--rk1", rk1, "--out", run)
    stage(code, run, "report.py", "--run", run)
    shelve(run, [archive])
    stage(code, run, "package_run.py", "--run", run, "--output", archive)
    if not valid_archive(archive, manifest, run):
        raise ValueError(f"Не удалось проверить итоговый архив {archive}")
    print(f"Архив: {archive}\nPDF: {run/'report/RK2_report.pdf'}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--code", type=Path, default=Path("/content/home-safe-sft-rk2/rk2"))
    p.add_argument("--rk1", type=Path, default=Path("/content/home-safe-sft-rk2/course_rerun"))
    p.add_argument("--run", type=Path, default=Path("/content/drive/MyDrive/home_safe_rk2/run_v1"))
    a = p.parse_args()
    if Path("/content").exists():
        os.environ.setdefault("HF_HOME", "/content/rk2-hf-cache")
    resume(a.code.resolve(), a.rk1.resolve(), a.run.resolve())
