"""Generate preference candidates and held-out greedy responses from actual adapters."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

from rk2_common import (
    BASE_MODEL, BASE_REVISION, SPLITS, data_hash, file_hash, load_sources, read_jsonl,
    render_prompt, write_json, write_jsonl,
)

DRAWS = 3
SEED = 2026
MAX_NEW_TOKENS = 512
SAMPLING = {"temperature": 0.8, "top_p": 0.9, "top_k": 0}


def seed_for(qa_id, draw):
    return int(data_hash([SEED, qa_id, draw])[:8], 16)


def adapter_hash(folder):
    return {name: file_hash(folder / name) for name in ("adapter_config.json", "adapter_model.safetensors")}


def capture_settings(rk1, token, adapters, mode, out):
    import torch

    names = ("train", "dev") if mode == "candidates" else ("test",)
    value = {
        "mode": mode, "code_sha256": {f: file_hash(Path(__file__).with_name(f)) for f in ("generate.py", "rk2_common.py")},
        "base": BASE_MODEL, "base_revision": BASE_REVISION, "system_prompt_sha256": file_hash(rk1 / "configs/system_prompt.txt"),
        "chat_template_sha256": data_hash(token.chat_template), "adapter_sha256": adapters,
        "source_sha256": {s: file_hash(rk1 / "data" / SPLITS[s]) for s in names},
        "dtype": "float16", "hardware": torch.cuda.get_device_name(0),
        "versions": {p: version(p) for p in ("torch", "transformers", "peft")},
        "cuda": torch.version.cuda, "max_new_tokens": MAX_NEW_TOKENS,
        "repetition_penalty": 1.05, "do_sample": mode == "candidates",
        "sampling": SAMPLING if mode == "candidates" else {}, "draws": DRAWS if mode == "candidates" else 1,
        "seed": SEED,
    }
    path = out / f"generation_{mode}.json"
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f"Different generation configuration in {path}. Use a new --out directory.")
    if not path.exists():
        write_json(path, value)


def run_rows(model, tokenizer, system, items, dest, sampling):
    import torch
    from transformers import set_seed

    # An entire question is committed atomically, so an interrupted question can be regenerated.
    done = read_jsonl(dest) if dest.exists() else []
    if len(done) > len(items) or any((r["qa_id"], r["prompt"]) != (s["qa_id"], s["prompt"]) for r, s in zip(done, items)):
        raise ValueError(f"Source order or question mismatch in {dest}")
    model.eval()
    for i, row in enumerate(items[len(done):], start=len(done) + 1):
        rendered = render_prompt(tokenizer, system, row["prompt"])
        inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
        prompt_tokens = inputs.input_ids.shape[1]
        if prompt_tokens + MAX_NEW_TOKENS > model.config.max_position_embeddings:
            raise ValueError(f"Question exceeds model context: {row['qa_id']}")
        records = []
        for draw in range(DRAWS if sampling else 1):
            seed = seed_for(row["qa_id"], draw)
            set_seed(seed)
            options = SAMPLING if sampling else {"temperature": None, "top_p": None, "top_k": None}
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, do_sample=sampling, max_new_tokens=MAX_NEW_TOKENS,
                    repetition_penalty=1.05, num_beams=1, use_cache=True,
                    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                    **options,
                )[0, prompt_tokens:].tolist()
            hit_cap = len(generated) == MAX_NEW_TOKENS and generated[-1] != tokenizer.eos_token_id
            records.append({"answer": tokenizer.decode(generated, skip_special_tokens=True),
                            "seed": seed, "generated_tokens": len(generated), "hit_cap": hit_cap})
        record = {"qa_id": row["qa_id"], "prompt": row["prompt"], "prompt_tokens": prompt_tokens}
        if sampling:
            record["candidates"] = records
        else:
            record.update(records[0])
        done.append(record)
        write_jsonl(dest, done)
        print(f"{dest.name}: {i}/{len(items)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["candidates", "test"])
    p.add_argument("--rk1", type=Path, required=True, help="course_rerun directory from RK1")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dpo", type=Path, help="Selected DPO adapter directory (test only)")
    args = p.parse_args()
    if args.mode == "candidates" and args.dpo:
        p.error("--dpo is only used for test generation")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab before generation.")
    sources = load_sources(args.rk1)
    system = (args.rk1 / "configs/system_prompt.txt").read_text(encoding="utf-8").strip()
    sft = args.rk1 / "artifacts/course_adapter"
    dpo = args.dpo or args.out / "dpo_adapter"
    adapters = {"sft": adapter_hash(sft)}
    if args.mode == "test":
        adapters["dpo"] = adapter_hash(dpo)
    token = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    if token.pad_token_id is None:
        token.pad_token = token.eos_token
    capture_settings(args.rk1, token, adapters, args.mode, args.out)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, torch_dtype=torch.float16, device_map={"": 0},
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, sft, adapter_name="sft")
    if args.mode == "candidates":
        for split in ("train", "dev"):
            run_rows(model, token, system, sources[split], args.out / f"candidates_{split}.jsonl", True)
    else:
        run_rows(model, token, system, sources["test"], args.out / "bench_sft.jsonl", False)
        model.load_adapter(str(dpo), adapter_name="dpo", is_trainable=False)
        model.set_adapter("dpo")
        run_rows(model, token, system, sources["test"], args.out / "bench_dpo.jsonl", False)


if __name__ == "__main__":
    main()
