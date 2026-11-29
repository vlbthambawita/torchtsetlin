# Booleanized input for CNNs

Question (user, 2026-11-29): how much does each Booleanization used with Tsetlin machines cost a strong CNN?
The same CNN is trained on MNIST, Fashion-MNIST and CIFAR-10 with the original images (baseline `raw`) and
with every Booleanization as input. Only the number of input channels changes: each bit of a colour channel
is one input plane of zeros and ones.

This programme uses no Tsetlin machine and changes nothing in `src/torchtsetlin` (two of its encoders are
used as references in the tests).

## Encodings

| Name | What | Bits per colour channel |
|---|---|---|
| `raw` | the original image, normalised per channel (baseline) | 8-bit value |
| `thr` | fixed threshold, `x >= 128` | 1 |
| `otsu` | Otsu's threshold per image and channel | 1 |
| `agt` | adaptive Gaussian threshold (block 11, C 2) | 1 |
| `therm-u2`, `-u4`, `-u8` | thermometer, uniform thresholds | 2, 4, 8 |
| `therm-q4`, `-q8` | thermometer, equal-frequency thresholds fitted on the training pixels | 4, 8 |
| `onehot4`, `onehot8` | one of K equal-width intervals | 4, 8 |
| `bits4`, `bits8` | the most significant bit planes (`bits8` is lossless) | 4, 8 |
| `gray4`, `gray8` | bit planes of the Gray code (`gray8` is lossless) | 4, 8 |
| `therm-u4+agt` | both, concatenated | 5 |

Not included: hypervector encodings (they have no image layout for a convolution) and text encodings.

## Models and training

- Phase `main`: ResNet-18 in its CIFAR form (3×3 stem, no max-pooling; 11.2 M parameters), on all three
  datasets, 16 encodings × 3 seeds = 144 runs.
- Phase `wide`: Wide ResNet 28-10 (36.5 M parameters) on CIFAR-10, 200 epochs, one seed, for `raw`, `thr`,
  `therm-u8` and `bits8`: does the gap to the original image change with a stronger model?
- SGD with Nesterov momentum, one-cycle learning rate, label smoothing 0.1, mixed precision. Random crop and
  (not on MNIST) horizontal flip, applied to the integer image **before** the encoding. All settings:
  `SETTINGS.md` (generated). The whole dataset lives on the GPU; there is no data loader.
- The reported number is the test accuracy at the last epoch. No epoch is selected on the test set.

## Run it

```bash
cd experiments/bool_cnn
./setup.sh             # once: datasets into .cache/, 26 tests, smoke run of every encoding (about 2 minutes)
./run.sh main          # one runner on the GPU this shell sees, in the background
./run.sh main 3        # or three runners on this GPU; repeat in every tmux session / on every GPU
./status.sh            # records done, live runners, GPU use
python code/report.py  # REPORT.md from results/runs/*.json
./run.sh wide          # afterwards, if wanted
```

Runners have no names and share the job list through lock files, so `./run.sh` can be started any number of
times, on any GPU. A runner uses about 1.3 GiB and does not fill an A100: start 3 or 4 per GPU. `./stop.sh`
stops all runners after their current epoch (`--now`: at once); remove `STOP` before the next start. A job
that was interrupted starts again from its first epoch (a run takes minutes).

W&B: project `TM_BOOL_CNN`, entity `simulamet_mlc`, at `https://api.forge.coreweave.com` (`env.sh`).
`BC_WANDB=offline` or `BC_WANDB=0` turns it offline or off; the records in `results/runs/` are the source of
the report either way.

## Cost (RTX 3090, one runner alone, 3 timed epochs; not a result)

About 4.7 s per epoch for ResNet-18 on every dataset and encoding, 39 s for Wide ResNet 28-10. Phase `main`:
about 8 minutes per CIFAR-10 run, 5 per Fashion-MNIST run, 2.5 per MNIST run, 12 GPU-hours in total on that
card. Phase `wide`: about 2.2 hours per run, 9 GPU-hours.

## State

Built on 2026-11-29: 26 tests pass, the smoke phase ran every encoding on every dataset. No measured runs.
