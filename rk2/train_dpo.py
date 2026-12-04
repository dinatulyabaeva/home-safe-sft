"""Compare two QLoRA-DPO runs initialized from the same RK1 SFT adapter on one T4."""
import argparse
import csv
import gc
import hashlib
import io
import json
import math
import shutil
from importlib.metadata import version
from pathlib import Path

from rk2_common import (
    BASE_MODEL, BASE_REVISION, data_hash, file_hash, load_sources, read_jsonl,
    render_prompt, write_atomic, write_json, write_jsonl,
)

TRIALS = [("b010_lr5e6", 0.10, 5e-6), ("b020_lr1e5", 0.20, 1e-5)]
EPOCHS = 2
MAX_LENGTH = 2048
RULE = "Highest dev pair reward accuracy, then earlier epoch, lower learning rate, lower beta."
WEIGHTS = "adapter_model.safetensors"


def datasets_for_training(rk1, run, tokenizer):
    from datasets import Dataset

    allowed = load_sources(rk1)
    system_prompt = (rk1 / "configs/system_prompt.txt").read_text(encoding="utf-8").strip()
    datasets, eligibility = {}, {}
    for split in ("train", "dev"):
        official = {r["qa_id"]: r["prompt"] for r in allowed[split]}
        records, ids, excluded = [], set(), []
        for row in read_jsonl(run / f"preference_{split}.jsonl"):
            key = row["qa_id"]
            if row["prompt"] != official.get(key) or key in ids:
                raise ValueError(f"{split}: duplicate or unofficial question {key}")
            ids.add(key)
            chosen, rejected = row["chosen"], row["rejected"]
            if not chosen.strip() or not rejected.strip() or chosen.strip() == rejected.strip():
                raise ValueError(f"{split}: invalid pair {key}")
            prompt = render_prompt(tokenizer, system_prompt, row["prompt"])
            p, c, r = tokenizer([prompt, chosen, rejected], add_special_tokens=False)["input_ids"]
            total = len(p) + max(len(c), len(r)) + 1  # TRL appends one EOS per completion.
            if total > MAX_LENGTH:
                excluded.append({"qa_id": key, "prompt_tokens": len(p), "chosen_tokens": len(c) + 1,
                                 "rejected_tokens": len(r) + 1, "max_total_tokens": total})
                continue
            records.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
        eligibility[split] = {"collected": len(ids), "used": len(records), "excluded": excluded}
        if not records:
            raise ValueError(f"No accepted {split} pairs fit {MAX_LENGTH} tokens. Exclusions: {excluded}")
        datasets[split] = Dataset.from_list(records)
    return datasets, eligibility


def adapter_digest(model, adapter_name):
    """Hash named tensors, independently of the safetensors metadata and container layout."""
    from peft import get_peft_model_state_dict

    digest = hashlib.sha256()
    weights = get_peft_model_state_dict(model, adapter_name=adapter_name, save_embedding_layers=False)
    for key, tensor in sorted(weights.items()):
        digest.update(key.encode())
        digest.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_policy(adapter):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, torch_dtype=torch.float16, quantization_config=quantization,
        device_map={"": 0}, attn_implementation="sdpa",
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = PeftModel.from_pretrained(base, adapter, adapter_name="default", is_trainable=True)
    model.load_adapter(adapter, adapter_name="rk1_reference", is_trainable=False)
    model.set_adapter("default")
    if not all(".default." in name for name, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("A parameter outside the policy adapter is trainable")
    return model


def configuration(directory, beta, lr, seed, train_count, cuda=True):
    from trl import DPOConfig

    return DPOConfig(
        output_dir=str(directory / "trainer"), seed=seed, data_seed=seed,
        loss_type="sigmoid", beta=beta, learning_rate=lr, num_train_epochs=EPOCHS,
        lr_scheduler_type="constant", per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=min(4, train_count), optim="adamw_torch", weight_decay=0.0,
        max_grad_norm=1.0, gradient_checkpointing=cuda, gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=cuda, bf16=False, use_cpu=not cuda, max_length=MAX_LENGTH,
        max_prompt_length=None, max_completion_length=None, disable_dropout=True,
        model_adapter_name="default", ref_adapter_name="rk1_reference", precompute_ref_log_probs=True,
        use_logits_to_keep=True,
        eval_strategy="epoch", logging_strategy="steps", logging_steps=1, save_strategy="no",
        report_to=[], dataloader_num_workers=0, dataloader_pin_memory=cuda,
        prediction_loss_only=True, logging_nan_inf_filter=False,
    )


def run_trial(model, tokenizer, data, args, directory):
    from transformers import TrainerCallback
    from trl import DPOTrainer

    initial = adapter_digest(model, "default")
    if initial != adapter_digest(model, "rk1_reference"):
        raise RuntimeError("SFT reference and initial policy differ")

    class TrainerWithReference(DPOTrainer):
        def compute_ref_log_probs(self, batch):
            # Precomputation may run before the policy's forward is wrapped by Accelerate.
            with self.accelerator.autocast():
                return super().compute_ref_log_probs(batch)

    class Progress(TrainerCallback):
        best = None

        def on_log(self, args, state, control, **kwargs):
            write_jsonl(directory / "history.jsonl", state.log_history)

        def on_evaluate(self, args, state, control, model, metrics, **kwargs):
            point = {
                "selected_epoch": round(state.epoch, 6), "step": state.global_step,
                "eval_accuracy": metrics["eval_rewards/accuracies"], "eval_loss": metrics["eval_loss"],
                "eval_margin": metrics["eval_rewards/margins"],
            }
            if not all(math.isfinite(value) for value in point.values()):
                raise RuntimeError(f"Non-finite validation metrics: {point}")
            if self.best is None or point["eval_accuracy"] > self.best["eval_accuracy"]:
                model.save_pretrained(directory / "adapter", selected_adapters=["default"],
                                      safe_serialization=True, save_embedding_layers=False)
                self.best = point

    progress = Progress()
    trainer = TrainerWithReference(
        model=model, args=args, ref_model=None, train_dataset=data["train"], eval_dataset=data["dev"],
        processing_class=tokenizer, callbacks=[progress],
    )
    # Cache both sets with the initial SFT reference before any optimizer updates.
    trainer.get_train_dataloader()
    trainer.get_eval_dataloader()
    trainer.train()
    if adapter_digest(model, "rk1_reference") != initial:
        raise RuntimeError("Frozen SFT reference changed during optimization")
    if progress.best is None or not (directory / "adapter" / WEIGHTS).is_file():
        raise RuntimeError("Validation failed to select a checkpoint")
    if adapter_digest(model, "default") == initial:
        raise RuntimeError("No policy tensor changed during training")
    write_jsonl(directory / "history.jsonl", trainer.state.log_history)
    return progress.best


def train(rk1, run, seed):
    import torch
    from transformers import AutoTokenizer, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. In Colab select a T4 GPU runtime.")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    adapter = rk1 / "artifacts/course_adapter"
    original = json.loads((adapter / "adapter_config.json").read_text())
    if original["base_model_name_or_path"] != BASE_MODEL:
        raise ValueError("The RK1 adapter and base model do not match")
    data, eligibility = datasets_for_training(rk1, run, tokenizer)
    versions = {n: version(n) for n in ("torch", "trl", "transformers", "peft", "accelerate",
                                         "datasets", "safetensors", "bitsandbytes", "huggingface-hub")}
    manifest = {
        "base": BASE_MODEL, "revision": BASE_REVISION, "seed": seed, "epochs": EPOCHS,
        "trials": TRIALS, "versions": versions, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
        "source_sha256": {n: file_hash(adapter / n) for n in ("adapter_config.json", WEIGHTS)},
        "preference_sha256": {s: file_hash(run / f"preference_{s}.jsonl") for s in data},
        "system_prompt_sha256": file_hash(rk1 / "configs/system_prompt.txt"),
        "code_sha256": {n: file_hash(Path(__file__).with_name(n)) for n in ("train_dpo.py", "rk2_common.py")},
        "eligibility": eligibility, "max_length": MAX_LENGTH, "microbatch": 1, "accumulation": min(4, len(data["train"])),
        "quantization": "NF4, double quantization, FP16 compute", "reference": "fixed initial SFT adapter",
        "optimizer": "adamw_torch", "schedule": "constant", "loss_type": "sigmoid", "selection_rule": RULE,
    }
    signature = data_hash(manifest)
    manifest_path = run / "training_manifest.json"
    if manifest_path.exists() and data_hash(json.loads(manifest_path.read_text())) != signature:
        raise ValueError("Existing training outputs use different inputs/settings. Use a fresh run directory.")
    write_json(manifest_path, manifest)
    rows = []
    for name, beta, lr in TRIALS:
        directory = run / "trials" / name
        directory.mkdir(parents=True, exist_ok=True)
        finished = directory / "complete.json"
        if finished.exists():
            receipt = json.loads(finished.read_text())
            saved = directory / "adapter"
            if (receipt["signature"] != signature or file_hash(saved / WEIGHTS) != receipt["sha256"]
                    or file_hash(saved / "adapter_config.json") != receipt["config_sha256"]
                    or file_hash(directory / "history.jsonl") != receipt["history_sha256"]):
                raise ValueError(f"Completed trial failed its integrity check: {name}")
            row = receipt["row"]
        else:
            set_seed(seed)
            model = load_policy(adapter)
            result = run_trial(model, tokenizer, data, configuration(directory, beta, lr, seed, len(data["train"])), directory)
            row = {"trial": name, "beta": beta, "learning_rate": lr, "epochs": EPOCHS,
                   "train_pairs": len(data["train"]), "dev_pairs": len(data["dev"]), **result}
            write_json(finished, {"signature": signature, "sha256": file_hash(directory / "adapter" / WEIGHTS),
                                  "config_sha256": file_hash(directory / "adapter/adapter_config.json"),
                                  "history_sha256": file_hash(directory / "history.jsonl"), "row": row})
            del model
            gc.collect()
            torch.cuda.empty_cache()
        rows.append(row)
    winner = min(rows, key=lambda r: (-r["eval_accuracy"], r["selected_epoch"], r["learning_rate"], r["beta"]))
    selected = run / "dpo_adapter"
    selected.mkdir(exist_ok=True)
    source = run / "trials" / winner["trial"] / "adapter"
    for name in ("adapter_config.json", WEIGHTS):
        pending = selected / (name + ".tmp")
        shutil.copyfile(source / name, pending)
        pending.replace(selected / name)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=[*rows[0], "selected"])
    writer.writeheader()
    writer.writerows({**r, "selected": int(r == winner)} for r in rows)
    write_atomic(run / "trials.csv", buf.getvalue())
    selection = {**winner, "rule": RULE, "adapter": "dpo_adapter", "adapter_sha256": file_hash(selected / WEIGHTS)}
    write_json(run / "selection.json", selection)
    print(json.dumps(selection, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rk1", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    train(options.rk1, options.run, options.seed)
