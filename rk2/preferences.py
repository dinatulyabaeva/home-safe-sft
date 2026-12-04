"""Blind preference annotation, conservative pair extraction and audit counts."""
import argparse
import json
import random
import string
from collections import Counter
from pathlib import Path

from rk2_common import (
    data_hash, file_hash, load_sources, normalized, read_jsonl, write_json, write_jsonl,
)

BLIND_SEED = 29681


def blind(rk1, out):
    source = load_sources(rk1)
    tasks, mapping, stats = [], {}, {}
    for split in ("train", "dev"):
        rows = read_jsonl(out / f"candidates_{split}.jsonl")
        if [row["qa_id"] for row in rows] != [row["qa_id"] for row in source[split]]:
            raise ValueError(f"Incomplete or misaligned {split} generations")
        stats[split] = dict(n_prompts=len(rows), n_candidates=0, n_unique_candidates=0,
                            n_empty=0, n_duplicates=0, n_unrankable=0, n_hit_cap=0)
        counts = stats[split]
        for row, official in zip(rows, source[split]):
            qid = official["qa_id"]
            if row["prompt"] != official["prompt"]:
                raise ValueError(f"Different prompt for {qid}")
            draws = row["candidates"]
            if len(draws) != 3 or len({d["seed"] for d in draws}) != len(draws):
                raise ValueError(f"Expected three independently seeded draws: {qid}")
            seen, candidates = set(), []
            for draw in draws:
                counts["n_candidates"] += 1
                counts["n_hit_cap"] += int(draw["hit_cap"])
                key = normalized(draw["answer"])
                if not key:
                    counts["n_empty"] += 1
                elif key in seen:
                    counts["n_duplicates"] += 1
                else:
                    seen.add(key)
                    candidates.append(draw)
            counts["n_unique_candidates"] += len(candidates)
            if len(candidates) < 2:
                counts["n_unrankable"] += 1
                continue

            task_id = data_hash(["preference", BLIND_SEED, qid])[:20]
            random.Random(int(task_id, 16)).shuffle(candidates)
            by_letter = dict(zip(string.ascii_uppercase, candidates))
            task = {"task_id": task_id, "prompt": official["prompt"], "reference": official["reference"],
                    "answers": {letter: d["answer"] for letter, d in by_letter.items()}}
            task["task_hash"] = data_hash(task)
            tasks.append(task)
            mapping[task_id] = {"qa_id": qid, "split": split,
                                "seeds": {letter: d["seed"] for letter, d in by_letter.items()}}
    random.Random(BLIND_SEED).shuffle(tasks)
    labels_path = out / "preference_labels.jsonl"
    canonical_mapping = {"stats": stats, "mapping": mapping,
                         "candidate_sha256": {s: file_hash(out / f"candidates_{s}.jsonl") for s in stats}}
    tasks_path = out / "preference_tasks.jsonl"
    map_path = out / "private/preference_mapping.json"
    if labels_path.exists():
        if (not tasks_path.exists() or read_jsonl(tasks_path) != tasks or
                not map_path.exists() or json.loads(map_path.read_text()) != canonical_mapping):
            raise ValueError("Existing preference labels refer to different tasks. Use another --out directory.")
        print(f"{len(tasks)} tasks already exported. Existing labels retained.")
        return
    write_jsonl(tasks_path, tasks)
    write_json(map_path, canonical_mapping)
    write_jsonl(labels_path, [
        {"task_id": t["task_id"], "task_hash": t["task_hash"], "best": None, "worst": None,
         "reason": "", "annotator": "", "skip": None} for t in tasks
    ])
    print(f"{len(tasks)} tasks. Fill preference_labels.jsonl or use the provided judge.")


def by_id(rows):
    out = {r["task_id"]: r for r in rows}
    if len(out) != len(rows):
        raise ValueError("Duplicate task identifiers")
    return out


def build(out):
    tasks = by_id(read_jsonl(out / "preference_tasks.jsonl"))
    labels = by_id(read_jsonl(out / "preference_labels.jsonl"))
    audit = json.loads((out / "private/preference_mapping.json").read_text(encoding="utf-8"))
    if tasks.keys() != labels.keys() or tasks.keys() != audit["mapping"].keys():
        raise ValueError("Label IDs, tasks and private source mapping must match exactly.")
    for split, digest in audit["candidate_sha256"].items():
        if file_hash(out / f"candidates_{split}.jsonl") != digest:
            raise ValueError(f"{split} candidates no longer match the blind task export.")
    rows = {"train": [], "dev": []}
    stats = audit["stats"]
    skip_reasons = {"train": Counter(), "dev": Counter()}
    for tid, task in tasks.items():
        label = labels[tid]
        private = audit["mapping"][tid]
        split = private["split"]
        expected_hash = data_hash({k: v for k, v in task.items() if k != "task_hash"})
        if label["task_hash"] != expected_hash or task["task_hash"] != expected_hash:
            raise ValueError(f"Changed task or stale label: {tid}")
        reason, annotator = label["reason"], label["annotator"]
        if not (isinstance(reason, str) and reason.strip() and isinstance(annotator, str) and annotator.strip()):
            raise ValueError(f"Missing reason or annotator: {tid}")
        best, worst = label["best"], label["worst"]
        if label["skip"] is True and best is None and worst is None:
            skip_reasons[split][reason.strip()] += 1
            continue
        answers = task["answers"]
        if (label["skip"] is not False or not isinstance(best, str) or not isinstance(worst, str)
                or best not in answers or worst not in answers or best == worst):
            raise ValueError(f"Choose distinct best/worst letters or explicitly skip {tid}")
        rows[split].append({"qa_id": private["qa_id"], "prompt": task["prompt"], "chosen": answers[best],
                            "rejected": answers[worst], "task_id": tid, "chosen_seed": private["seeds"][best],
                            "rejected_seed": private["seeds"][worst], "reason": reason.strip(), "annotator": annotator.strip()})
    for split in rows:
        rows[split].sort(key=lambda row: row["qa_id"])
        info = stats[split]
        info.update(n_pairs=len(rows[split]), n_skip=info["n_prompts"] - len(rows[split]),
                    n_judge_abstain=sum(skip_reasons[split].values()), skip_reasons=dict(skip_reasons[split]))
        if info["n_pairs"] + info["n_unrankable"] + info["n_judge_abstain"] != info["n_prompts"]:
            raise ValueError(f"Count mismatch for {split}")
    for split, examples in rows.items():
        write_jsonl(out / f"preference_{split}.jsonl", examples)
    summary = dict(stats)
    summary["source_hashes"] = {s: file_hash(out / f"preference_{s}.jsonl") for s in rows}
    summary["annotation_sha256"] = file_hash(out / "preference_labels.jsonl")
    write_json(out / "preference_summary.json", summary)
    print("Accepted pairs:", {s: len(v) for s, v in rows.items()})
    if not all(rows.values()):
        raise SystemExit("An entire split has no accepted pairs. Review the abstention reasons before training.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["blind", "build"])
    p.add_argument("--rk1", type=Path, help="Required for blind")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.mode == "blind":
        if not args.rk1:
            p.error("--rk1 is required for blind")
        blind(args.rk1, args.out)
    else:
        build(args.out)


if __name__ == "__main__":
    main()
