"""Write results/reference_wandb.json: the ConvTsetlinMachine runs of W&B ``simulamet_mlc/TM_CIFAR``
at batch 32 (groups grid, ccr-screen, ccr-factorial; no augmentation), and the best one per clause
count. The report cites these as the reference of phase c2. Needs W&B access."""
import json
import os
import time
from pathlib import Path

import wandb

os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
OUT = Path(__file__).resolve().parent.parent / "results" / "reference_wandb.json"


def main():
    runs = []
    for r in wandb.Api(timeout=90).runs("simulamet_mlc/TM_CIFAR", per_page=1000):
        c, s = r.config, r.summary
        if (r.state == "finished" and c.get("model") == "conv" and c.get("batch_size") == 32 and "geocol" not in r.name
                and (r.group or "") in ("grid", "ccr-screen", "ccr-factorial") and s.get("test_acc_at_best") is not None):
            runs.append(dict(name=r.name, group=r.group, clauses_per_class=c["clauses_per_class"], T=c.get("T"), s=c.get("s"),
                             drop_clause=c.get("drop_clause_p", c.get("drop_clause")),
                             test_acc_at_best=s["test_acc_at_best"], best_val_acc=s.get("best_val_acc"),
                             epochs_run=s.get("epochs_run"), train_s_per_epoch_mean=s.get("train_s_per_epoch_mean"),
                             gpu=c.get("env", {}).get("gpu"), torchtsetlin=c.get("env", {}).get("torchtsetlin")))
    runs.sort(key=lambda r: (r["clauses_per_class"], -r["test_acc_at_best"]))
    best = {}
    for r in runs:
        best.setdefault(str(r["clauses_per_class"]), r)
    OUT.write_text(json.dumps(dict(fetched=time.strftime("%Y-%m-%d"), project="simulamet_mlc/TM_CIFAR", best=best, runs=runs), indent=1) + "\n")
    print(f"{len(runs)} runs; best per clause count:", {c: (v["name"], v["test_acc_at_best"]) for c, v in best.items()})


if __name__ == "__main__":
    main()
