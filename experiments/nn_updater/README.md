# nn_updater: a network as the updater of a Tsetlin machine

Plan and findings: `torchtsetlin_plans/experiments/nn_updater/PLAN.md`. `src/torchtsetlin` is not touched.
The scripts read the data caches and `DiffTM` of `experiments/diff_tm`.

| Script | What it is | Report |
|---|---|---|
| `quick.py` | pilot 1: headroom of backprop clauses, CNN teacher, hand-off | `REPORT.md` |
| `hybrid.py` | pilot 2: backprop plus a Type I term and the margin loss (margin arm invalid) | `REPORT_hybrid.md` |
| `reverse.py` | pilot 3: feedback selection by a network, automata unchanged | `REPORT_reverse.md` |
| `mechanism.py` | one-seed check of the weight-update note as written | records in `results_mechanism/` |
| `long.py` | long runs with early stopping, augmentation, activation maps and W&B | `REPORT_long.md` |

## Long runs (`long.py`)

Arms, each exported to a library `TsetlinMachine` for evaluation: `tm`, `ste`, and the mechanism of the
note as a ladder that adds one change of the review per rung: `mech` (as written), `mech_s` (random
selection and literal draws), `mech_sn` (Type I also for negative clauses), `mech_snc` (one-sided clip),
`mech_full` (Type I step independent of `s`).

| Phase | Data | Runs | Stopping |
|---|---|---|---|
| `m` | flat MNIST and Fashion-MNIST, 200 clauses per class | 96: 8 arm rows × 2 data sets × augmentation off / on × 3 seeds | patience 50, no maximum number of epochs (time cap 12 h) |
| `c` | flat CIFAR-10 (3-level thermometer), 2 000 clauses per class | 14: 7 arms × augmentation off / on, seed 0 | patience 75, no maximum number of epochs (time cap 72 h) |

Augmentation: random shift by up to 2 pixels (MNIST), shift and horizontal flip (Fashion-MNIST), crop after
padding 4 and flip on the raw image, encoded again per batch (CIFAR-10). Selection on the validation split;
the test accuracy is read at the best validation epoch.

Every run logs to W&B `simulamet_mlc/TM_DIFF`, groups `nnu-m` and `nnu-c` (`NNU_WANDB=0` switches it off;
`NNU_WANDB_PROJECT` changes the project): the metrics per epoch, and at epoch 1, every 20 epochs and at the
best epoch the activation maps of 8 test images with the per-class occupancy maps. The maps are also kept
in `results_long/maps/<tag>.npz`.

### On the server (four GPUs, one tmux session each)

```bash
git pull
cd experiments/nn_updater
./setup.sh                 # once: environment, data of ../diff_tm, self-check, tiny smoke run of every arm
GPU=0 ./run.sh price       # 2 epochs per arm at full size: seconds per epoch, peak memory (prints a table)
./tmux4.sh m               # sessions nnu0 .. nnu3 on GPUs 0 .. 3; then, or instead:
./tmux4.sh m fmnist        # Fashion-MNIST only (48 runs)
./tmux4.sh c               # another choice of GPUs: ./tmux4.sh c "" "0 3 1 2"
./status.sh                # records done, last epoch line per runner, GPU use
./stop.sh                  # runners write a checkpoint after their current epoch and exit; rm STOP to continue
python long.py report      # REPORT_long.md from results_long/
```

By hand in a session: `GPU=2 ./run.sh c` (or `GPU=2 ./run.sh c mech_full` for the runs whose tag contains
`mech_full`). Runners share the work through lock files, never repeat a finished run and continue an
interrupted one from its last checkpoint (every 25 epochs, `models/`).
