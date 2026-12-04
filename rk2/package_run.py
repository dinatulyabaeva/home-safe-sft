"""Check measured artifacts and create the review bundle for a completed run."""
import argparse
import json
import zipfile
from pathlib import Path

from rk2_common import file_hash, read_jsonl


def package(run, output):
    src=Path(__file__).resolve().parent
    manifest=["preference_train.jsonl","preference_dev.jsonl","preference_summary.json",
              "candidates_train.jsonl","candidates_dev.jsonl","generation_candidates.json","generation_test.json","training_manifest.json",
              "preference_tasks.jsonl","preference_labels.jsonl","bench_sft.jsonl","bench_dpo.jsonl",
              "test_tasks.jsonl","test_labels.jsonl","evaluation_summary.json","evaluation_pairs.jsonl",
              "evaluation_metrics.csv","trials.csv","selection.json","dpo_adapter/adapter_model.safetensors",
              "dpo_adapter/adapter_config.json","report/RK2_report.pdf","report/RK2_report.md",
              "report/dpo_curves.png","report/test_outcomes.png","private/test_map.jsonl","private/preference_mapping.json"]
    for name in manifest:
        if not (run/name).is_file() or (run/name).stat().st_size==0:
            raise ValueError(f"Обязательный артефакт отсутствует или пуст: {name}")
    report=json.loads((run/'evaluation_summary.json').read_text())
    if report['n']!=30 or sum(report['counts'].values())!=30:
        raise ValueError("Ожидались результаты по 30 вопросам")
    for split in ["train","dev"]:
        pairs=read_jsonl(run/f"preference_{split}.jsonl")
        if not pairs or not all(all(isinstance(r[k],str) and r[k].strip() for k in ["prompt","chosen","rejected"]) for r in pairs):
            raise ValueError(f"Некорректная preference-выборка {split}")
    # The selected adapter is sufficient for inference. Trial histories are sufficient for the curves.
    results={f"run/{p}":run/p for p in manifest}
    for pattern in ["trials/*/history.jsonl","trials/*/*.json","dpo_adapter/*.json","*judge_log.json",
                    "runtime.json","pipeline.log","rk1_audit.json","test_labels_template.jsonl"]:
        for p in run.glob(pattern):
            results[f"run/{p.relative_to(run)}"]=p
    if len(list(run.glob("trials/*/history.jsonl")))<2:
        raise ValueError("Нужны журналы двух конфигураций")
    for p in sorted(src.iterdir()):
        if p.is_file() and p.suffix in (".md",".txt",".py",".ipynb",".json"):
            results["rk2/"+p.name]=p
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        hashes=[]
        for name,p in sorted(results.items()):
            z.write(p,name)
            hashes.append(file_hash(p)+"  "+name)
        z.writestr("MANIFEST.sha256","\n".join(hashes)+"\n")
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("Ошибка CRC в архиве")
    tmp.replace(output)
    print(output,output.stat().st_size,"bytes / SHA256",file_hash(output))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    package(args.run,args.output)
