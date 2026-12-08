# torchtsetlin: Fast, Interpretable Tsetlin Machines for PyTorch

Models, data preparation, training, evaluation, interpretation and visualisation in one
package, GPU-enabled and PyTorch-native.

[![PyPI](https://img.shields.io/pypi/v/torchtsetlin)](https://pypi.org/project/torchtsetlin/)
[![Python](https://img.shields.io/pypi/pyversions/torchtsetlin)](https://pypi.org/project/torchtsetlin/)
[![CI](https://github.com/vlbthambawita/torchtsetlin/actions/workflows/ci.yml/badge.svg)](https://github.com/vlbthambawita/torchtsetlin/actions)
[![docs](https://img.shields.io/badge/docs-mkdocs--material-blue)](https://torchtsetlin.org/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-torchtsetlin-yellow)](https://huggingface.co/torchtsetlin)

A [Tsetlin machine](https://tsetlinmachine.org) learns propositional rules
(`IF x0 AND NOT x1 THEN class 1`) with teams of learning automata instead of gradients.
`torchtsetlin` implements the family as ordinary `torch.nn.Module`s: the automata live in
tensors, so a model moves between CPU and GPU with `.to(device)`, is saved with
`state_dict()`, and learns from mini-batches with a single `model.update(x, y)` call.

```python
import torchtsetlin as tt

x_train, y_train = tt.datasets.make_noisy_xor(5000, noise=0.4)          # Boolean features, int labels
x_test, y_test = tt.datasets.make_noisy_xor(2000, noise=0.0, seed=1)

model = tt.TsetlinMachine(n_features=12, n_classes=2, n_clauses=20, T=15, s=3.9).to("cuda")

# PyTorch-style loop: update() is the analogue of loss.backward(); optimizer.step()
for epoch in range(50):
    model.train()
    for i in range(0, 5000, 10):
        model.update(x_train[i:i+10].cuda(), y_train[i:i+10].cuda())
    model.eval()
    acc = (model(x_test.cuda()).argmax(1) == y_test.cuda()).float().mean()

print(model.rules()[:2])   # ['IF x0 AND NOT x1 THEN 1', 'IF x1 AND NOT x0 THEN 1']
```

Or with the built-in trainer:

```python
trainer = tt.Trainer(model, batch_size=10, callbacks=[tt.EarlyStopping(patience=20)])
trainer.fit((x_train, y_train), epochs=100, val_data=(x_test, y_test))
trainer.evaluate((x_test, y_test))          # {'accuracy': 0.99}
```

## Features

| | |
|---|---|
| **Models** | `TsetlinMachine` (multi-class, optional integer clause weights), `FuzzyTsetlinMachine` (fuzzy-pattern clauses: a few clauses per class instead of thousands), `CoalescedTsetlinMachine` (shared clauses; multi-class or multi-label), `RegressionTsetlinMachine`, `ConvTsetlinMachine` / `Conv1dTsetlinMachine` / `Conv3dTsetlinMachine` (volumes) and convolutional coalesced / regression variants, `SegmentationTsetlinMachine` / `CoalescedSegmentationTsetlinMachine` for dense per-pixel prediction |
| **Learning** | vote margin `T`, specificity `s`, memory depth, boosted true-positive feedback, clause-size constraint, drop-clause / drop-literal, focused negative sampling, **batched** (GPU-friendly) or **exact sequential** feedback |
| **Data** | thermometer, one-hot, bit-plane, adaptive-threshold, colour-thermometer, hypervector and multi-scale pyramid encoders; synthetic datasets (including segmentation scenes and 3D volumes); torchvision helpers for classification and segmentation |
| **Training** | `Trainer` for tensors / `Dataset` / `DataLoader`, callbacks (early stopping, checkpoints, CSV logs, hyper-parameter schedules), `History` |
| **Evaluation** | accuracy, confusion matrix, precision/recall/F1, regression and multi-label metrics, IoU / Dice / pixel accuracy / boundary-F1 for segmentation, calibration, trustworthiness curves |
| **Interpretation** | rule extraction, clause activity/precision, closed-form global & local feature importance, per-example and **per-pixel** explanations |
| **Visualisation** | memory plots, automata heat-maps, convolutional clause patches, segmentation overlays and vote maps, confusion matrices, vote distributions |

## Installation

`torchtsetlin` is published on PyPI: **<https://pypi.org/project/torchtsetlin/>**. It needs
Python 3.9+ and PyTorch 2.0+.

1. Install PyTorch first, choosing the CUDA or CPU build for your machine from
   [pytorch.org](https://pytorch.org/get-started/locally/), e.g.

   ```bash
   pip install torch torchvision                                                     # default build
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu    # CPU-only
   ```

   torchvision is optional (it is only needed for the image dataset helpers), but if you want
   it, install it **here, from the same index as torch**. The two must come from the same build:
   a torchvision from PyPI next to a CPU-only torch fails on import with
   `RuntimeError: operator torchvision::nms does not exist`.

2. Install torchtsetlin from PyPI:

   ```bash
   pip install torchtsetlin
   ```

3. Optional extras:

   ```bash
   pip install "torchtsetlin[viz]"      # matplotlib for torchtsetlin.viz
   pip install "torchtsetlin[vision]"   # torchvision for the MNIST / torchvision / segmentation dataset helpers
   pip install "torchtsetlin[sklearn]"  # scikit-learn interop in the examples
   pip install "torchtsetlin[all]"      # everything, including docs and dev tools
   ```

   `[vision]` and `[all]` install torchvision from PyPI only when it is missing, so they
   are safe after step 1 installed it. If you already hit the error above, repair it with
   `pip install --force-reinstall --no-deps torchvision --index-url <the index you used for torch>`.

Check the installation:

```python
import torch, torchtsetlin as tt
print(tt.__version__, torch.cuda.is_available())
```

### From source

```bash
git clone https://github.com/vlbthambawita/torchtsetlin
cd torchtsetlin
pip install -e ".[dev]"
pytest            # run the test-suite (uses the GPU when available)
mkdocs serve      # browse the documentation locally
```

## How learning works (in one paragraph)

Each clause is an AND of literals (`x_k` or `NOT x_k`); every (clause, literal) pair has a
Tsetlin automaton whose integer state decides whether the literal is *included*. For a
training example, clauses of the true class receive **Type I** feedback (memorise the
example's True literals, forget the rest) and clauses of a random other class receive
**Type II** feedback (add a False literal so the clause stops matching), each with a
probability controlled by the vote margin `T`. `torchtsetlin` evaluates a mini-batch with one
matrix product, counts the feedback events per (clause, literal) with another, and turns the
counts into binomial state transitions — the whole update is a handful of tensor ops. See the
[concept pages](https://torchtsetlin.org/concepts/tsetlin-machine/) for
details and references.

## Documentation

* Getting started, concepts, guides, examples and the full API reference:
  <https://torchtsetlin.org/> (or `mkdocs serve` locally).
* Trained models and interactive demos (Spaces that show what the models output) on the
  Hugging Face Hub: <https://huggingface.co/torchtsetlin>.
* Measured CPU vs GPU performance (throughput, scaling, memory, where the time goes):
  [Benchmarks -> CPU vs GPU](https://torchtsetlin.org/cpu-vs-gpu/); the
  harness lives in [`benchmarks/`](benchmarks).
* Runnable scripts in [`examples/`](examples) (see its
  [README](examples/README.md)): Noisy XOR, tabular data with thermometer encoding,
  regression, MNIST flat and convolutional, four convolutional walkthroughs covering 2-D
  clauses (`shapes_conv.py`), 1-D signals (`conv1d_ramps.py`), convolutional regression
  (`conv_regression_blobs.py`) and shared clause pools (`mnist_conv.py --coalesced`), and
  semantic segmentation on generated street scenes (`segmentation_scenes.py`).
* Worked notebooks in [`examples/notebooks/`](examples/notebooks): Iris (rules you can read),
  MNIST (convolutional clauses and GPU throughput) and CIFAR-10 (booleanizing colour images),
  plus two that work through the Tsetlin-machine segmentation literature — the Convolutional
  Regression TM (ICMLT 2021) and CTM-UNet (ISTM 2025), the latter building a dense per-pixel
  Tsetlin segmentation head, the graph Tsetlin machine (deep clauses over sequences, and
  images as graphs), and semantic segmentation with `SegmentationTsetlinMachine`. Each opens in Google Colab from its badge, and the
  [documentation](https://torchtsetlin.org/examples/notebooks/) lists them.

## Citation

If you use torchtsetlin in research, please cite the preprint
([arXiv:2611.28195](https://arxiv.org/abs/2611.28195)), together with the Tsetlin machine papers
whose algorithms you rely on (see the documentation). Other formats are at
<https://torchtsetlin.org/cite/>, and GitHub's "Cite this repository" button reads
`CITATION.cff`.

```bibtex
@misc{thambawita2026torchtsetlin,
  author        = {Thambawita, Vajira and Halvorsen, P{\aa}l and Granmo, Ole-Christoffer},
  title         = {torchtsetlin: Fast, Interpretable Tsetlin Machines for PyTorch},
  year          = {2026},
  eprint        = {2611.28195},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2611.28195},
  url           = {https://arxiv.org/abs/2611.28195}
}
```

## License

MIT — see [LICENSE](LICENSE).
