"""Tsetlin.jl (Julia; the Fuzzy-Pattern Tsetlin machine). The library owns the epoch loop here:
one Julia process trains with the one-epoch `train!` and predicts the test set after every
epoch, timing both itself (compilation is done on a warm-up model first and is not part of any
epoch). Julia, the pinned Tsetlin.jl checkout and the adapter script `fptm.jl` are those of
`experiments/fuzzy_tm` (run its `setup.sh` once)."""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .base import Adapter as _Base

FUZZY = Path(__file__).resolve().parents[3] / "fuzzy_tm"


def _load(name):
    sys.path.insert(0, str(FUZZY / "code"))
    try:
        spec = importlib.util.spec_from_file_location(f"fuzzy_tm_{name}", FUZZY / "code" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.pop(0)


class Adapter(_Base):
    def version(self):
        c = _load("common")
        return f"Tsetlin.jl {c.TSETLIN_JL_COMMIT[:7]}, Julia {c.JULIA_VERSION}"

    def build(self, x, y, n_classes):
        self.common = _load("common")
        if not self.common.JULIA.exists():
            raise RuntimeError("Julia is not installed: run experiments/fuzzy_tm/setup.sh")

    def run_all(self, xtr, ytr, xte, yte, epochs, on_epoch):
        c, kw = self.common, self.lib_cfg["kwargs"]
        pack = _load("data").pack_words
        xtr, xte = (np.ascontiguousarray(a.reshape(len(a), -1), dtype=np.uint8) for a in (xtr, xte))
        tmp = c.CACHE / "tmp" / f"paper_{self.cfg['bench']}_t{self.threads}_s{self.seed}"
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            pack(xtr).tofile(tmp / "x_train.bin")
            pack(xte).tofile(tmp / "x_test.bin")
            ytr.astype("<i4").tofile(tmp / "y_train.bin")
            yte.astype("<i4").tofile(tmp / "y_test.bin")
            args = dict(tsetlin=c.TSETLIN_JL, dir=tmp, out=tmp / "out.json", preds=tmp / "preds.bin",
                        n_train=len(xtr), n_test=len(xte), features=xtr.shape[1], epochs=epochs,
                        seed=self.seed, shuffle=1, index=0, reps=3, **kw)
            cmd = [str(c.JULIA), "-O3", "-t", str(self.threads), str(FUZZY / "code" / "fptm.jl")]
            out = subprocess.run(cmd + [f"{k}={v}" for k, v in args.items()], env=c.julia_env(),
                                 capture_output=True, text=True)
            if out.returncode != 0:
                raise RuntimeError(f"julia failed ({out.returncode}): {out.stderr[-2000:]}")
            r = json.loads((tmp / "out.json").read_text())
            preds = np.fromfile(tmp / "preds.bin", dtype="<i4").reshape(epochs, len(xte))
            self.extra = dict(julia_threads=r["threads"], compile_s=r["compile_s"],
                              literals_per_clause=r["literals_per_clause"],
                              predict_compiled_s=r["predict_compiled_s"])
            for ep in range(epochs):
                on_epoch(ep + 1, r["train_s"][ep], r["test_s"][ep], preds[ep])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def extra_memory(self):
        # the probe watches this Python process; Julia's memory is not measured
        return dict(getattr(self, "extra", {}), memory_not_measured=True)

    def state_nbytes(self):
        return None

    def save(self, path):
        raise NotImplementedError("the model lives in the Julia process")
