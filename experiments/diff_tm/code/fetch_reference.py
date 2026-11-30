"""Write results/reference.json: the automata on flat CIFAR-10 (3-level colour thermometer) from W&B
``simulamet_mlc/TM_CIFAR``: the standard flat machine of group ``grid`` and the fuzzy runs of group
``cfz`` (experiments/cifar10_fuzzy), best run per clause count. The report cites them in D2. Needs W&B access."""
import json
import os
import time
from pathlib import Path

import wandb

os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
OUT = Path(__file__).resolve().parent.parent / "results" / "reference.json"


def main():
    best = {"tm": {}, "fuzzy": {}}
    for r in wandb.Api(timeout=90).runs("simulamet_mlc/TM_CIFAR", per_page=1000):
        c, s = r.config, r.summary
        if r.state != "finished" or s.get("test_acc_at_best") is None:
            continue
        kind = "tm" if (r.group == "grid" and c.get("model") == "flat") else "fuzzy" if r.group == "cfz" else None
        if kind is None:
            continue
        n = str(c["clauses_per_class"])
        row = dict(name=r.name, group=r.group, test_acc_at_best=s["test_acc_at_best"], best_val_acc=s.get("best_val_acc"),
                   batch_size=c.get("batch_size"), epochs_run=s.get("epochs_run"))
        if n not in best[kind] or row["test_acc_at_best"] > best[kind][n]["test_acc_at_best"]:
            best[kind][n] = row
    OUT.write_text(json.dumps(dict(fetched=time.strftime("%Y-%m-%d"), project="simulamet_mlc/TM_CIFAR", cifar10_flat=best), indent=1) + "\n")
    print({k: {n: (v["name"], v["test_acc_at_best"]) for n, v in d.items()} for k, d in best.items()})


if __name__ == "__main__":
    main()
