"""Validate and, when possible, repair a completed DPO trial without loading ML libraries."""
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path

FILES = {
    "adapter/adapter_model.safetensors": "sha256",
    "adapter/adapter_config.json": "config_sha256",
    "history.jsonl": "history_sha256",
}


def _digest(path):
    try:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except FileNotFoundError:
        return None


def _backup(run, directory, reason):
    backups = run / "trial_recovery_backups"
    backups.mkdir(exist_ok=True)
    target = backups / f"{directory.name}-{uuid.uuid4().hex}"
    directory.rename(target)
    directory.mkdir()
    print(f"{directory.name}: {reason}. Preserved prior trial in {target}. Retraining this trial.", flush=True)


def _complete_row(row, trial):
    if not isinstance(row, dict) or row.get("trial") != trial:
        return False
    numeric = ("beta", "learning_rate", "epochs", "train_pairs", "dev_pairs",
               "selected_epoch", "step", "eval_accuracy", "eval_loss", "eval_margin")
    return (all(type(row.get(k)) in (float, int) and math.isfinite(row[k]) for k in numeric)
            and 0 <= row["eval_accuracy"] <= 1 and 0 < row["selected_epoch"] <= row["epochs"] + 1e-5)


def _raise_walk_error(exc):
    raise exc


def _sources(run, missing):
    """Find a byte-identical copy for each invalid component, including nested and final adapters."""
    result = {}
    for folder, _, names in os.walk(run, onerror=_raise_walk_error):
        for dest, expected in missing.items():
            if dest in result:
                continue
            for name in (dest.name, dest.name + ".tmp"):
                source = Path(folder) / name
                if name in names and source != dest and _digest(source) == expected:
                    result[dest] = source
                    break
        if len(result) == len(missing):
            break
    return result


def _restore(source, dest, expected):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        with source.open("rb") as src, pending.open("wb") as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        if _digest(pending) != expected:
            raise OSError(f"Source changed while restoring {dest}: {source}. Retry after storage sync.")
        pending.replace(dest)
    finally:
        pending.unlink(missing_ok=True)


def recover_trial(run: Path, trial_dir: Path, signature: str) -> dict | None:
    """Reuse a verified receipt, or leave a clean directory for rerunning only this trial.

    A mismatched run signature or filesystem I/O error aborts without treating the data as stale.
    Archives retain every file of an unverified trial. Restoration is idempotent after interruption.
    """
    run = Path(run).resolve()
    directory = Path(trial_dir).resolve()
    if directory.parent != run / "trials":
        raise ValueError(f"Expected a direct subdirectory of {run / 'trials'}, got {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    try:
        receipt = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        if any(directory.iterdir()):
            _backup(run, directory, "Missing completion receipt")
        return None
    except (json.JSONDecodeError, UnicodeDecodeError):
        _backup(run, directory, "Unreadable completion receipt")
        return None

    if isinstance(receipt, dict) and "signature" in receipt and receipt["signature"] != signature:
        raise ValueError(f"Run signature mismatch for {directory.name}. Check the original training manifest.")
    if (not isinstance(receipt, dict) or receipt.get("signature") != signature
            or not _complete_row(receipt.get("row"), directory.name)
            or not all(isinstance(receipt.get(k), str) and re.fullmatch("[0-9a-f]{64}", receipt[k])
                       for k in FILES.values())):
        _backup(run, directory, "Incomplete trial receipt")
        return None

    expected = {directory / path: receipt[key] for path, key in FILES.items()}
    missing = {dest: digest for dest, digest in expected.items() if _digest(dest) != digest}
    if missing:
        sources = _sources(run, missing)
        if len(sources) != len(missing):
            paths = ", ".join(str(p.relative_to(directory)) for p in missing if p not in sources)
            _backup(run, directory, f"No copy matching the recorded SHA-256 for {paths}")
            return None
        for dest, source in sources.items():
            _restore(source, dest, expected[dest])
            print(f"{directory.name}: restored {dest.name} from {source}", flush=True)
        if any(_digest(dest) != digest for dest, digest in expected.items()):
            raise OSError(f"Restored files failed readback in {directory}. Check storage and retry.")
    return receipt
