"""Paths and the environment block written into every record."""
import json
import os
import platform
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
CACHE = HERE / ".cache"
RESULTS = HERE / "results"
SHARED_DATA = REPO / "experiments" / "paper_experiments" / ".cache" / "data"
CIFAR_RAW = Path(os.environ.get("FZ_CIFAR", REPO / "data" / "cifar-10-batches-py"))

JULIA_VERSION = "1.13.4"
JULIA = CACHE / f"julia-{JULIA_VERSION}" / "bin" / "julia"
TSETLIN_JL = CACHE / "Tsetlin.jl"
TSETLIN_JL_COMMIT = "0ad6747a3906410d6b440da14cb6361f2af5ecf6"


def _run(cmd, cwd=None):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


def cpu_model():
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def julia_env():
    """Julia's environment: depot inside the programme folder, nothing written to ~/.julia."""
    env = dict(os.environ)
    env["JULIA_DEPOT_PATH"] = str(CACHE / "julia_depot")
    env["DATADEPS_ALWAYS_ACCEPT"] = "true"
    return env


def environment(device=None):
    import torch

    import torchtsetlin
    env = dict(
        host=platform.node(), cpu=cpu_model(), cpu_threads=os.cpu_count(),
        python=platform.python_version(), torch=torch.__version__,
        torchtsetlin=torchtsetlin.__version__, repo_head=_run(["git", "rev-parse", "HEAD"], REPO),
        julia=JULIA_VERSION if JULIA.exists() else None,
        tsetlin_jl_commit=_run(["git", "rev-parse", "HEAD"], TSETLIN_JL) if TSETLIN_JL.exists() else None,
    )
    if device is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(torch.device(device))
    return env


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)
