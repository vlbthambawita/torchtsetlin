# Preparing data

A Tsetlin machine reads **Boolean** features, so most of the data work is turning your values
into bits. Two namespaces cover it:

| Namespace | What it holds | Use it when |
|---|---|---|
| `tt.datasets` | the data itself: generators, torchvision loaders, benchmark datasets that download on first use | you want a ready-made dataset |
| `tt.data` | operations on data: Booleanization encoders, splits, dataset wrappers | you bring your own data |

Whatever the source, the result is the same pair that every model accepts:

| | Shape | dtype |
|---|---|---|
| `x` for flat models | `(N, n_features)` | `torch.bool` |
| `x` for convolutional models | `(N, C, H, W)` | `torch.bool` |
| `y` for classification | `(N,)` | integers `0..n_classes-1` |

Models coerce their input: 0/1 integers, NumPy arrays and floats are accepted, and a float
counts as `True` when it is above 0.5. Raw measurements therefore need an explicit encoding
(steps 2 and 3 below), because the coercion would keep only one bit of each value.

## 1. Ready-made datasets: `tt.datasets`

**Generators** return Boolean tensors directly and are the fastest way to try a model:

```python
import torch, torchtsetlin as tt

x, y = tt.datasets.make_noisy_xor(5000, noise=0.4, seed=0)   # (5000, 12) bool, (5000,) long
xi, yi = tt.datasets.make_2d_noisy_xor(2000, size=4)         # (2000, 1, 4, 4) images
```

**Benchmark datasets** follow the torchvision pattern: `download=True` fetches the files
once, later uses read the local cache. They arrive Booleanized, with readable feature names:

```python
train = tt.datasets.MagicTelescope(root="./data", train=True, download=True)
test = tt.datasets.MagicTelescope(root="./data", train=False)

x_train, y_train = train.tensors()        # (15216, 100) bool, (15216,) long
train.n_features, train.n_classes         # 100, 2
train.feature_names[0]                    # 'fLength in [-inf, 19.16)'
```

**Image loaders** Booleanize a torchvision dataset into memory (they need the `vision` extra):

```python
x_train, y_train = tt.datasets.load_mnist_boolean("./data", train=True)                 # (60000, 1, 28, 28)
x_flat, _ = tt.datasets.load_mnist_boolean("./data", train=True, flatten=True)          # (60000, 784)
```

The [benchmark datasets guide](../guides/datasets.md) lists every dataset, its default encoding
and how to swap the encoding with `encoder=`.

## 2. Your own data: encode it with `tt.data`

Encoders follow the scikit-learn protocol (`fit`, `transform`, or call the encoder). The usual
choices are:

| Your values | Encoder | Bits per input |
|---|---|---|
| continuous columns | `ThermometerEncoder(n_bits)` | `n_bits` (`v >= t_1, ..., v >= t_n`) |
| continuous columns, as bins | `QuantileOneHotEncoder(n_bins)` | `n_bins` |
| categories (integer codes) | `OneHotEncoder()` | one per category |
| grayscale images | `Binarizer(threshold)` or `AdaptiveThresholdEncoder()` | 1 per pixel |
| colour images | `ColorThermometerEncoder(n_bits)` | `n_bits` per channel |
| token ids (text) | `HypervectorEncoder(vocab_size, dim)` | `dim` per document |

A complete tabular example with a stratified split:

```python
x_raw = torch.randn(1000, 5)                   # your float features, (N, F)
labels = (x_raw[:, 0] + x_raw[:, 1] > 0).long()
columns = ["age", "bmi", "pulse", "sys", "dia"]

train_idx, test_idx = tt.data.stratified_split(labels, test_size=0.2, seed=0)

enc = tt.data.ThermometerEncoder(n_bits=8).fit(x_raw[train_idx])   # thresholds from train only
x_train, y_train = enc(x_raw[train_idx]), labels[train_idx]        # (800, 40) bool
x_test, y_test = enc(x_raw[test_idx]), labels[test_idx]            # same thresholds

model = tt.TsetlinMachine(n_features=x_train.shape[1], n_classes=2, n_clauses=40, T=15, s=3.9)
model.feature_names = enc.feature_names(columns)                   # rules read "age>=0.31"
```

!!! warning "Fit on the training split only"
    Fit the encoder on the training rows and reuse it for validation and test data. Fitting
    on everything leaks the test distribution into the thresholds, and fitting a second
    encoder on the test split gives the same bit a different meaning in each split.

Encoders are `nn.Module`s: save the fitted thresholds with `enc.state_dict()` next to the
model, and chain several with `tt.data.Compose`. Images work the same way:

```python
images = torch.rand(100, 3, 32, 32) * 255                   # (N, 3, H, W), values 0..255
xb = tt.data.ColorThermometerEncoder(n_bits=4)(images)      # (100, 12, 32, 32) bool
```

[Booleanization](../concepts/booleanization.md) explains each encoder and how to choose one.

## 3. Hand the data to a model

Tensors that fit in memory are the simplest and the fastest input. The `Trainer` shuffles and
batches them itself:

```python
trainer = tt.Trainer(model, batch_size=10)
trainer.fit((x_train, y_train), epochs=20, val_data=(x_test, y_test))
```

`tt.data.BooleanTensorDataset` wraps arrays as a `Dataset` with the right dtypes, on one
device (pass `regression=True` for float targets):

```python
ds = tt.data.BooleanTensorDataset(x_train, y_train, device=model.ta_state.device)
trainer.fit(ds, epochs=20)
```

For data that does not fit in memory, keep any PyTorch `Dataset` and encode each sample as it
is read with `tt.data.TransformDataset`, optionally behind your own `DataLoader`:

```python
from torch.utils.data import DataLoader, TensorDataset

raw = TensorDataset(x_raw[train_idx], labels[train_idx])            # any Dataset of (x, y)
lazy = tt.data.TransformDataset(raw, transform=lambda v: enc(v[None])[0])
trainer.fit(DataLoader(lazy, batch_size=10, shuffle=True), epochs=20)
```

The transform receives one sample without a batch dimension, hence `v[None]` and `[0]`.

!!! tip "Encode on the CPU, train on the GPU"
    Encoders keep their thresholds on the device they were fitted on. Encode first, then move
    the Boolean result: `x_train = enc(x_raw).to("cuda")`. A Boolean dataset is small
    (1 byte per feature), so it usually fits on the GPU whole. See
    [Choosing a device](devices.md).

## Checklist

- `x` is Boolean with the shape the model expects, and `y` holds integers `0..n_classes-1`.
- The encoder was fitted on the training split and reused for every other split.
- `n_features` of the model equals `x.shape[1]` after encoding (or pass `n_features=None`
  to infer it from the first batch).
- `model.feature_names` is set, so rules print in your own units.

Other targets have their own guides: [regression and multi-label](../guides/regression-multilabel.md),
[semantic segmentation](../guides/segmentation.md) and [graph input](../guides/graphs.md).
