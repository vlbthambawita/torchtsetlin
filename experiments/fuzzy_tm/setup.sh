#!/usr/bin/env bash
# Once: Julia and Tsetlin.jl (both pinned, both inside .cache/), the data, the tests, the smoke run.
set -euo pipefail
cd "$(dirname "$0")"
JV=1.13.4
JSHA=cf1658f13b91facccd57d41464d7125a0e48a1d24f49062d71532d04d4ec4130
COMMIT=0ad6747a3906410d6b440da14cb6361f2af5ecf6
mkdir -p .cache logs results

if [ ! -x .cache/julia-$JV/bin/julia ]; then
  echo "== Julia $JV"
  curl -fsSL -o .cache/julia.tar.gz "https://julialang-s3.julialang.org/bin/linux/x64/${JV%.*}/julia-$JV-linux-x86_64.tar.gz"
  echo "$JSHA  .cache/julia.tar.gz" | sha256sum -c -
  tar -xzf .cache/julia.tar.gz -C .cache && rm .cache/julia.tar.gz
fi
if [ ! -d .cache/Tsetlin.jl/.git ]; then
  echo "== Tsetlin.jl $COMMIT"
  git clone -q https://github.com/BooBSD/Tsetlin.jl.git .cache/Tsetlin.jl
fi
git -C .cache/Tsetlin.jl checkout -q "$COMMIT"
[ "$(git -C .cache/Tsetlin.jl rev-parse HEAD)" = "$COMMIT" ]

echo "== data";  python code/data.py
echo "== settings"; python code/jobs.py > SETTINGS.md
echo "== tests"; python -m pytest tests -q
if [ "${1:-}" != "--no-smoke" ]; then
  echo "== smoke"; python code/run.py smoke --force
  python code/report.py --smoke
fi
