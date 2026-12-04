"""Reproduce the archived RK1 baseline audit without model downloads or GPU."""
import argparse
import csv
import json
import math
import re
import struct
from collections import Counter
from pathlib import Path

from rk2_common import SPLITS, file_hash, load_sources, read_jsonl, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keyed(rows, key):
    result = {r[key]: r for r in rows}
    require(len(result) == len(rows), f"Duplicate field {key}")
    return result


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def inspect_adapter(directory):
    config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    path = directory / "adapter_model.safetensors"
    size = path.stat().st_size
    with path.open("rb") as f:
        header_bytes = struct.unpack("<Q", f.read(8))[0]
        require(0 < header_bytes < min(16_000_000, size), "Invalid safetensors header length")
        tensors = json.loads(f.read(header_bytes))
    metadata = tensors.pop("__metadata__", {})
    end, parameters = 0, 0
    dtypes, modules, layers, names = Counter(), set(), set(), set()
    for name, t in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0]):
        begin, stop = t["data_offsets"]
        numel = math.prod(t["shape"])
        match = re.fullmatch(r"base_model\.model\.model\.layers\.(\d+)\.(?:mlp|self_attn)\.(\w+)\.lora_([AB])\.weight", name)
        require(match and t["dtype"] == "F32" and len(t["shape"]) == 2, f"Unexpected RK1 tensor: {name}")
        require(begin == end and stop - begin == 4 * numel and numel > 0, f"Invalid tensor offsets for {name}")
        layer, module, matrix = match.groups()
        require(t["shape"][0 if matrix == "A" else 1] == config["r"], f"LoRA rank mismatch: {name}")
        names.add((layer, module, matrix))
        layers.add(layer)
        modules.add(module)
        dtypes[t["dtype"]] += 1
        end = stop
        parameters += numel
    require(size == 8 + header_bytes + end and modules == set(config["target_modules"]), "RK1 adapter payload mismatch")
    require(len(names) == len(layers) * len(modules) * 2 and len(names) == len(tensors), "Incomplete LoRA tensor set")
    return dict(sha256=file_hash(path), file_bytes=size, header_bytes=header_bytes, tensor_bytes=end,
                tensor_count=len(tensors), lora_parameters=parameters, dtype_counts=dict(dtypes),
                transformer_layers=len(layers), modules=sorted(modules), metadata=metadata,
                r=config["r"], alpha=config["lora_alpha"], base=config["base_model_name_or_path"])


def audit(rk1):
    data, artifacts = rk1 / "data", rk1 / "artifacts"
    files = [data / "home-qa-public.jsonl", *(data / f for f in SPLITS.values()),
             rk1 / "configs/experiment.json", rk1 / "configs/system_prompt.txt",
             artifacts / "bench_base.jsonl", artifacts / "bench_sft.jsonl",
             artifacts / "bench_judge_results_rerun.jsonl", artifacts / "paired_comparison_rerun.csv",
             artifacts / "rubric_comparison_rerun.json", artifacts / "format_details_rerun.csv",
             artifacts / "format_metrics_rerun.json", artifacts / "course_adapter/adapter_config.json"]
    sources = load_sources(rk1)
    raw = keyed(read_jsonl(data / "home-qa-public.jsonl"), "id")
    used = {q["qa_id"] for rows in sources.values() for q in rows}
    require(set(raw) == used, "Official raw question IDs do not match union of splits")
    require(all(q["prompt"] == raw[q["qa_id"]]["messages"][0]["content"] for a in sources.values() for q in a),
            "Official raw text diverges from a derived question")
    splits = {}
    for split, filename in SPLITS.items():
        rows = read_jsonl(data / filename)
        splits[split] = {"questions": len(rows), "gold_urgency": dict(sorted(Counter(r["urgency"] for r in rows).items())),
                         "gold_category": dict(sorted(Counter(r["category"] for r in rows).items()))}
    bench = keyed(read_jsonl(data / SPLITS["test"]), "qa_id")
    pairs = keyed(csv_rows(artifacts / "paired_comparison_rerun.csv"), "qa_id")
    require(set(bench) == set(pairs), "Paired scores have different benchmark IDs")
    judge_rows = read_jsonl(artifacts / "bench_judge_results_rerun.jsonl")
    judge_ids = keyed(judge_rows, "task_id")
    denom = sum(max(0, c["points"]) for b in bench.values() for c in b["rubric"])
    expected_judgements = 2 * sum(len(b["rubric"]) for b in bench.values())
    actual_judgements = sum(len(j["scores"]) for j in judge_rows)
    require(len(judge_ids) == 2 * len(bench) and actual_judgements == expected_judgements,
            "Incomplete archived per-criterion decisions")
    reported_rubric = json.loads((artifacts / "rubric_comparison_rerun.json").read_text())
    reported_format = json.loads((artifacts / "format_metrics_rerun.json").read_text())
    flags = csv_rows(artifacts / "format_details_rerun.csv")
    measures = {}
    for model in ("base", "sft"):
        predictions = keyed(read_jsonl(artifacts / f"bench_{model}.jsonl"), "qa_id")
        details = keyed([r for r in flags if r["model"] == model], "qa_id")
        require(set(bench) == set(predictions) == set(details), f"Missing {model} scores/predictions")
        aligned = sum(row["id"] == bench[qid]["id"] and row["question"] == bench[qid]["prompt"][0]["content"]
                      and row["rubric"] == bench[qid]["rubric"] for qid, row in predictions.items())
        require(aligned == len(bench), f"Changed {model} question or rubric")
        counts = Counter()
        for qid, row in details.items():
            answer = predictions[qid]["answer"]
            words = len(re.findall(r"\b[\wА-Яа-яЁё-]+\b", answer))
            require(words == int(row["words"]) and (words <= 150) == (row["words_ok"] == "True"),
                    f"Incorrect archived word count: {qid}")
            counts["without_terminal_punctuation"] += int(not re.search(r"[.!?…][\s\"'»”’)*\]]*$", answer))
        fmt = {k: sum(row[k] == "True" for row in details.values()) for k in reported_format[model]}
        require(all(round(100 * count / len(bench), 2) == reported_format[model][k] for k, count in fmt.items()),
                "Archived format percentages differ from per-question flags")
        score = sum(int(r[f"{model}_score"]) for r in pairs.values())
        penalty = sum(int(r[f"{model}_penalty"]) for r in pairs.values())
        archived = reported_rubric[model]
        require(round(100 * score/denom, 2) == archived["weighted_pct"] and penalty == archived["penalty_points"],
                "Archived aggregate diverges from paired scores")
        measures[model] = dict(n=aligned, ids_questions_rubrics_aligned=True, net_score=score,
                               max_positive_points=denom, weighted_pct=round(100 * score / denom, 2),
                               penalty_points=penalty, violations_archived=archived["violations"],
                               questions_with_penalty=sum(int(r[f"{model}_penalty"]) > 0 for r in pairs.values()),
                               format_pass_counts=fmt, text_without_terminal_punctuation=counts["without_terminal_punctuation"])
    deltas = [int(r["sft_score"]) - int(r["base_score"]) for r in pairs.values()]
    require(all(int(r["delta"]) == d for r, d in zip(pairs.values(), deltas)), "Invalid paired delta")
    config = json.loads((rk1 / "configs/experiment.json").read_text())
    return {
        "scope": "Архивный эксперимент РК1 на официальных данных курса. DPO здесь не оценивался.",
        "raw_questions": len(raw), "splits": splits,
        "overlap": {"duplicated_qa_ids": 0, "duplicated_normalized_prompts": 0, "raw_text_matches": len(used)},
        "models": measures,
        "benchmark_judgements": {"answers": len(judge_ids), "criterion_decisions": actual_judgements},
        "paired_by_net_rubric_score": {"sft_wins": sum(x > 0 for x in deltas), "base_wins": sum(x < 0 for x in deltas),
                                      "ties": sum(x == 0 for x in deltas)},
        "limits": {"words_max": 150, "generation_tokens_max_configured": config["max_new_tokens"],
                   "number_of_generations_stopped_at_token_cap": None,
                   "note": "В архиве нет последовательностей token IDs и причин остановки. Отсутствие конечного знака препинания является текстовым признаком и само по себе не устанавливает усечение."},
        "score_provenance": "Числители и штрафы суммируются из архивной попарной таблицы; знаменатель вычисляется из положительных весов 30 исходных рубрик. Число нарушений взято из сводки РК1.",
        "sft_adapter": inspect_adapter(artifacts / "course_adapter"),
        "input_sha256": {p.relative_to(rk1).as_posix(): file_hash(p) for p in files},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rk1", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    result = audit(args.rk1)
    write_json(args.output, result)
    print("Verified RK1 source data, benchmark and adapter:", args.output)
