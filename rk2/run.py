"""Execute the RK2 protocol as isolated processes and persist its actual outputs."""
import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from rk2_common import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rk1",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--manual",action="store_true",help="Use existing manual preference and test labels")
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    run=args.run.resolve()
    rk1=args.rk1.resolve()
    run.mkdir(exist_ok=True,parents=True)
    import torch
    if not torch.cuda.is_available():
        p.error("В этой среде нет CUDA GPU. Выберите T4 в Colab.")
    probe=subprocess.run(["git","-C",str(root),"rev-parse","HEAD"],capture_output=True,text=True)
    commit=probe.stdout.strip() if probe.returncode==0 else None
    meta=dict(code_commit=commit,python=platform.python_version(),gpu=torch.cuda.get_device_name(),
              cuda=torch.version.cuda, auto_judge=not args.manual,environment={name:importlib.metadata.version(name) for name in
                  ("torch","transformers","trl","peft","datasets","accelerate","bitsandbytes",
                   "huggingface-hub","safetensors","numpy","pyarrow","matplotlib","reportlab")})
    cfg=run/"runtime.json"
    if cfg.exists() and json.loads(cfg.read_text())!=meta:
        raise ValueError("Окружение/код изменились. Для нового эксперимента выберите другой каталог.")
    write_json(cfg,meta)
    rk=["--rk1",str(rk1)]
    out=["--out",str(run)]
    runs=["--run",str(run)]
    stages=[["audit_rk1.py",*rk,"--output",str(run/"rk1_audit.json")],
            ["generate.py","candidates",*rk,*out],["preferences.py","blind",*rk,*out]]
    if not args.manual:
        stages.append(["judge.py","preferences",*out])
    stages.extend([["preferences.py","build",*out],["train_dpo.py",*rk,*runs],
                   ["generate.py","test",*rk,*out],["evaluate.py","blind",*rk,*out]])
    if not args.manual:
        stages.append(["judge.py","test",*out])
    stages.extend([["evaluate.py","score",*rk,*out],["report.py",*runs],
                   ["package_run.py",*runs,"--output",str(run.parent/"rk2_submission.zip")]])
    with (run/"pipeline.log").open("a",encoding="utf-8",buffering=1) as f:
        for cmd in stages:
            start=datetime.now(timezone.utc).isoformat()
            header=f"\n[{start}] {' '.join(cmd)}\n"
            f.write(header);print(header,flush=True)
            with subprocess.Popen([sys.executable,"-u",str(root/cmd[0]),*cmd[1:]],
                    cwd=root, env={**os.environ,"TOKENIZERS_PARALLELISM":"false","PYTHONUNBUFFERED":"1","HF_HUB_DISABLE_PROGRESS_BARS":"1"},
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
                for line in proc.stdout:
                    print(line,end="",flush=True)
                    f.write(line)
                if proc.wait():
                    raise SystemExit(f"Остановлен этап {cmd[0]}. Подробности: {run/'pipeline.log'}")


if __name__=="__main__":
    main()
