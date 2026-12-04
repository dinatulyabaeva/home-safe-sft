"""Paired blind evaluation on every official RK1 benchmark question."""
import argparse
import csv
import json
import math
import random
import re
import statistics
from rk2_common import data_hash as digest, read_jsonl as read_rows, write_atomic as atomic, write_jsonl as write_rows
from collections import Counter
from pathlib import Path


def by_id(rows, key):
    mapped = {r[key]: r for r in rows}
    if len(rows) != len(mapped) or not rows:
        raise ValueError(f"Empty or duplicate identifiers: {key}")
    return mapped


def content_checks(text):
    words = len(re.findall(r"\b[\wА-Яа-яЁё-]+\b", text))
    lines = [s.strip() for s in text.strip().splitlines() if s.strip()]
    labels = ["Срочность", "Кто", "Категория", "Сложность"]
    tail = len(lines) >= 4 and all(re.fullmatch(re.escape(k) + r":\s*\S.*", v)
                                   for k, v in zip(labels, lines[-4:]))
    header = "Что сделать:" in lines
    before, after = (lines[:lines.index("Что сделать:")], lines[lines.index("Что сделать:")+1:]) if header else ([], lines)
    intro_n = len(re.findall(r"[.!?]+", " ".join(before)))
    steps = [int(n) for n in re.findall(r"(?m)^\s*(\d+)[.)]\s+\S", "\n".join(after))]
    numbered = 2 <= len(steps) <= 5 and steps == list(range(1, len(steps)+1))
    full = bool(words and header and tail and numbered and 2 <= intro_n <= 4
                and not re.search(r"(?m)^#{1,6}\s", text))
    return dict(words=words, within_150=bool(words and words<=150), numbered_steps=numbered,
                header=header, four_labels=bool(tail), strict_format=bool(full and words<=150))


def aggregate_format(answers):
    metrics = [content_checks(row) for row in answers]
    return {"n": len(metrics), "mean_words": statistics.mean(m["words"] for m in metrics),
            **{k: sum(m[k] for m in metrics) for k in metrics[0] if k != "words"}}


def inputs(rk1, run):
    bench = by_id(read_rows(rk1/"data/home-bench-public.jsonl"), "qa_id")
    predictions = {k: by_id(read_rows(run/f"bench_{k}.jsonl"), "qa_id") for k in ["sft","dpo"]}
    if len(bench) != 30 or any(set(p) != set(bench) for p in predictions.values()):
        raise ValueError("Expected predictions for exactly the same 30 official benchmark IDs")
    for qid, row in bench.items():
        prompt = row["prompt"][0]["content"]
        for name, p in predictions.items():
            if p[qid]["prompt"] != prompt or not isinstance(p[qid]["answer"], str):
                raise ValueError(f"Prompt or answer mismatch: {qid} / {name}")
    return bench, predictions


def make_tasks(rk1, run, seed):
    bench, preds = inputs(rk1, run)
    ids = sorted(bench)
    rng = random.Random(seed)
    rng.shuffle(ids)
    public, keys = [], []
    for i, qid in enumerate(ids):
        names = ["sft", "dpo"] if i%2==0 else ["dpo","sft"]
        task_id = f"test-{i+1:03d}"
        task = dict(task_id=task_id, prompt=bench[qid]["prompt"][0]["content"],
                    rubric=bench[qid]["rubric"], answers={k:preds[name][qid]["answer"]
                    for k,name in zip("AB", names)})
        task["task_hash"] = digest(task)
        public.append(task)
        keys.append(dict(task_id=task_id, task_hash=task["task_hash"], qa_id=qid, A=names[0], B=names[1]))
    rng.shuffle(public)
    write_rows(run/"test_tasks.jsonl", public)
    write_rows(run/"private"/"test_map.jsonl", keys)
    # A separate filename preserves any annotations on rerun.
    write_rows(run/"test_labels_template.jsonl", [dict(task_id=t["task_id"], task_hash=t["task_hash"],
               winner=None, reason="", annotator="") for t in public])


def wilson(k, n):
    if not n:
        return None
    z = 1.95996398454
    m = (k/n + z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(k/n*(1-k/n)/n + z*z/(4*n*n))/(1+z*z/n)
    return [max(0,m-half), min(1,m+half)]


def score(rk1, run, labels):
    bench, preds = inputs(rk1, run)
    tasks = by_id(read_rows(run/"test_tasks.jsonl"), "task_id")
    keys = by_id(read_rows(run/"private"/"test_map.jsonl"), "task_id")
    labels = by_id(read_rows(labels), "task_id")
    if set(tasks)!=set(keys) or set(keys)!=set(labels) or len(tasks)!=len(bench) or {v["qa_id"] for v in keys.values()}!=set(bench):
        raise ValueError("Coverage/IDs of blinded evaluation are inconsistent")
    pairs = []
    for tid, key in keys.items():
        t, v, qid = tasks[tid], labels[tid], key["qa_id"]
        th = t["task_hash"]
        if (digest({k:x for k,x in t.items() if k!="task_hash"}) != th or th != key["task_hash"]
                or th != v["task_hash"] or {key["A"],key["B"]}!={"sft","dpo"}):
            raise ValueError(f"Stale task, annotation or map: {tid}")
        if (bench[qid]["prompt"][0]["content"]!=t["prompt"] or bench[qid]["rubric"]!=t["rubric"]
                or any(preds[key[k]][qid]["answer"]!=t["answers"][k] for k in "AB")):
            raise ValueError(f"Predictions changed since annotation: {tid}")
        w = v.get("winner")
        if w not in ("A","B","tie","unresolved") or not str(v.get("reason") or "").strip() or not str(v.get("annotator") or "").strip():
            raise ValueError(f"Incomplete judgement: {tid}")
        if t["answers"]["A"]==t["answers"]["B"] and w!="tie":
            raise ValueError(f"Identical answers must tie: {tid}")
        rationale = f"A = {key['A'].upper()}, B = {key['B'].upper()}. " + v["reason"]
        pairs.append(dict(qa_id=qid,prompt=t["prompt"],sft=preds["sft"][qid]["answer"],
                          dpo=preds["dpo"][qid]["answer"],winner=key.get(w,w),rationale=rationale,
                          annotator=v["annotator"]))
    pairs.sort(key=lambda r:r["qa_id"])
    n = len(pairs)
    counts = Counter(r["winner"] for r in pairs)
    wins, losses = counts["dpo"], counts["sft"]
    decided = wins+losses
    stats = dict(n=n,counts={k:counts[k] for k in ("dpo","sft","tie","unresolved")},
                 win_rate_all=wins/n,non_tie_win_rate=wins/decided if decided else None,
                 ci95_wilson_all=wilson(wins,n),ci95_wilson_decisive=wilson(wins,decided),
                 win_rate_bounds_unresolved=[wins/n,(wins+counts["unresolved"])/n],
                 sign_test_p=min(1,2*sum(math.comb(decided,j) for j in range(min(wins,losses)+1))/2**decided) if decided else None,
                 format={k:aggregate_format(r[k] for r in pairs) for k in ["sft","dpo"]})
    original = by_id(read_rows(rk1/"artifacts/bench_sft.jsonl"),"qa_id")
    stats["same_as_archived_sft"] = sum(original[r["qa_id"]]["answer"]==r["sft"] for r in pairs)
    write_rows(run/"evaluation_pairs.jsonl",pairs)
    atomic(run/"evaluation_summary.json",json.dumps(stats,ensure_ascii=False,indent=2)+"\n")
    with (run/"evaluation_metrics.csv").open("w",encoding="utf-8",newline="") as f:
        table=csv.writer(f);table.writerow(["qa_id","winner","model",*content_checks("")])
        for r in pairs:
            for k in ["sft","dpo"]:
                table.writerow([r["qa_id"],r["winner"],k,*content_checks(r[k]).values()])
    print(json.dumps(stats,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["blind","score"])
    p.add_argument("--rk1",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=1106)
    p.add_argument("--labels",type=Path)
    args=p.parse_args()
    if args.stage=="blind":
        make_tasks(args.rk1,args.out,args.seed)
    else:
        score(args.rk1,args.out,args.labels or args.out/"test_labels.jsonl")
