"""Stable source splits, Qwen revision and RK1 chat format."""
import hashlib
import json
import os
import tempfile
import unicodedata
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
BASE_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
SPLITS = {
    "train": "home-sft-public-train.jsonl",
    "dev": "home-sft-public-val.jsonl",
    "test": "home-bench-public.jsonl",
}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_jsonl(path, rows):
    write_atomic(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def write_json(path, value):
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def data_hash(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def render_prompt(tokenizer, system_prompt, user_text):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def load_sources(rk1):
    """Enforce one question per ID and split across the official 50/20/30 source files."""
    result = {}
    ids, prompts = set(), set()
    for split, name in SPLITS.items():
        source = read_jsonl(Path(rk1) / "data" / name)
        if len(source) != {"train": 50, "dev": 20, "test": 30}[split]:
            raise ValueError(f"Unexpected number of questions in {name}: {len(source)}")
        result[split] = []
        for row in source:
            qa_id = row["qa_id"]
            messages = row["prompt"] if split == "test" else row["messages"]
            if not qa_id or messages[0]["role"] != "user":
                raise ValueError(f"Invalid question in {name}: {qa_id}")
            prompt = messages[0]["content"]
            key = normalized(prompt)
            if not key or qa_id in ids or key in prompts:
                raise ValueError(f"Empty/repeated ID or question: {qa_id}")
            ids.add(qa_id)
            prompts.add(key)
            item = {"qa_id": qa_id, "prompt": prompt}
            if split != "test":
                if len(messages) != 2 or messages[1]["role"] != "assistant" or not messages[1]["content"].strip():
                    raise ValueError(f"Missing official reference: {qa_id}")
                item["reference"] = messages[1]["content"]
            result[split].append(item)
    return result
