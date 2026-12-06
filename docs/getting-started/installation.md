# Installation

`torchtsetlin` needs Python 3.9+ and PyTorch 2.0+. Install PyTorch first (pick the CUDA or
CPU build that matches your machine from [pytorch.org](https://pytorch.org/get-started/locally/)):

```bash
pip install torch torchvision                                                     # default build
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu    # CPU-only
```

torchvision is optional: only the image dataset helpers (`load_mnist_boolean`,
`BooleanImageDataset`, the segmentation loaders) need it. Then:

```bash
pip install torchtsetlin
```

!!! warning "Install torch and torchvision from the same index"
    The two packages must come from the same build. A torchvision from PyPI next to a
    CPU-only torch fails on import with `RuntimeError: operator torchvision::nms does not
    exist`. The `[vision]` and `[all]` extras below install torchvision from PyPI when it is
    missing, so install it together with torch, as above, before using them. To repair an
    existing environment:

    ```bash
    pip install --force-reinstall --no-deps torchvision --index-url https://download.pytorch.org/whl/cpu
    ```

    (use the index you installed torch from).

The package is published on PyPI at <https://pypi.org/project/torchtsetlin/>.

Optional extras:

```bash
pip install "torchtsetlin[viz]"      # matplotlib for torchtsetlin.viz
pip install "torchtsetlin[vision]"   # torchvision for the MNIST helpers
pip install "torchtsetlin[sklearn]"  # scikit-learn interop in the examples
pip install "torchtsetlin[all]"      # everything, including docs and dev tools
```

From source:

```bash
git clone https://github.com/vlbthambawita/torchtsetlin
cd torchtsetlin
pip install -e ".[dev]"
pytest            # run the test-suite (uses the GPU when available)
mkdocs serve      # browse this documentation locally
```

## Verify the installation

```python
import torch, torchtsetlin as tt
print(tt.__version__, torch.cuda.is_available())
model = tt.TsetlinMachine(n_features=4, n_classes=2, n_clauses=4, T=2)
print(model)
```
