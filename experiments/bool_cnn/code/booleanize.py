"""Booleanization of image batches for a CNN, on the device.

Every encoder maps a uint8 batch ``(B, C, H, W)`` to a float32 batch ``(B, C * k, H, W)`` of
zeros and ones (``raw`` is the exception: the original image, normalised per channel). The
channel order is ``[channel 0: bit 0 .. bit k-1, channel 1: ...]``.

Names (``build(name, stats)``):
    raw           original image, (x / 255 - mean) / std per channel     (baseline, not Boolean)
    thr           x >= 128                                               1 bit
    otsu          x > Otsu's threshold of that image and channel         1 bit
    agt           adaptive Gaussian threshold (block 11, C 2; torchtsetlin's encoder)   1 bit
    therm-uK      thermometer, K uniform thresholds 255 i / (K + 1)      K bits
    therm-qK      thermometer, K equal-frequency thresholds per channel, fitted on the
                  training pixels above the channel minimum              K bits
    onehotK       one of K equal-width intervals                         K bits
    bitsK         the K most significant bit planes (K = 8: lossless)    K bits
    grayK         the K most significant planes of the Gray code         K bits
    a+b           both, concatenated
"""
import torch
import torch.nn.functional as tF

Tensor = torch.Tensor


def _expand(bits: Tensor) -> Tensor:
    """(B, C, K, H, W) bool -> (B, C*K, H, W) float32."""
    return bits.flatten(1, 2).to(torch.float32)


def raw(x: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    return (x.to(torch.float32) / 255.0 - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)


def threshold(x: Tensor, t: int = 128) -> Tensor:
    return (x >= t).to(torch.float32)


def otsu_thresholds(x: Tensor) -> Tensor:
    """Otsu's threshold per image and channel, (B, C) int64: pixels > t are foreground. It maximises
    the between-class variance over t in 0..254 (first maximum); a constant image gives t = 0."""
    B, C, H, W = x.shape
    idx = (torch.arange(B * C, device=x.device).view(B, C, 1, 1) * 256 + x.long()).flatten()
    hist = torch.bincount(idx, minlength=B * C * 256).view(B * C, 256).to(torch.float64)
    p = hist / hist.sum(1, keepdim=True)
    w0 = p.cumsum(1)                                                  # weight of values <= t
    m = (p * torch.arange(256, device=x.device, dtype=torch.float64)).cumsum(1)
    mt = m[:, -1:]
    var = (mt * w0 - m) ** 2 / (w0 * (1 - w0)).clamp_min(1e-12)
    var[(w0 <= 0) | (w0 >= 1)] = 0
    return var[:, :255].argmax(1).view(B, C)


def otsu(x: Tensor) -> Tensor:
    return (x.long() > otsu_thresholds(x)[:, :, None, None]).to(torch.float32)


def _gauss_kernel(block: int, device) -> Tensor:
    sigma = 0.3 * ((block - 1) * 0.5 - 1) + 0.8                       # OpenCV's default sigma
    ax = torch.arange(block, dtype=torch.float32, device=device) - (block - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return torch.outer(g, g).view(1, 1, block, block)


def agt(x: Tensor, block: int = 11, C: float = 2.0) -> Tensor:
    """pixel > Gaussian local mean - C (torchtsetlin's AdaptiveThresholdEncoder; a test pins it)."""
    B, Cc, H, W = x.shape
    xf = x.to(torch.float32)
    pad = block // 2
    xp = tF.pad(xf.reshape(B * Cc, 1, H, W), (pad, pad, pad, pad), mode="replicate")
    local = tF.conv2d(xp, _gauss_kernel(block, x.device)).reshape(B, Cc, H, W)
    return (xf > local - C).to(torch.float32)


def uniform_thresholds(k: int) -> Tensor:
    return 255.0 * torch.arange(1, k + 1, dtype=torch.float32) / (k + 1)


def quantile_thresholds(train: Tensor, k: int) -> Tensor:
    """(C, k) equal-frequency thresholds from the training pixels above the channel minimum.
    (Most MNIST pixels are 0: plain quantiles would put every threshold at 0.)"""
    q = torch.arange(1, k + 1, dtype=torch.float64) / (k + 1)
    out = []
    for c in range(train.shape[1]):
        hist = torch.bincount(train[:, c].flatten().long().cpu(), minlength=256).to(torch.float64)
        lo = int(hist.nonzero()[0])
        hist[lo] = 0
        cdf = hist.cumsum(0) / hist.sum().clamp_min(1)
        out.append(torch.searchsorted(cdf, q).clamp(max=255).to(torch.float32))
    return torch.stack(out)


def thermometer(x: Tensor, thr: Tensor) -> Tensor:
    """thr: (k,) for all channels or (C, k). Bit i is x >= thr[i]."""
    thr = thr.to(x.device)
    t = thr.view(1, 1, -1, 1, 1) if thr.dim() == 1 else thr.view(1, thr.shape[0], -1, 1, 1)
    return _expand(x.to(torch.float32).unsqueeze(2) >= t)


def onehot(x: Tensor, k: int) -> Tensor:
    b = (x.long() * k) // 256
    return _expand(b.unsqueeze(2) == torch.arange(k, device=x.device).view(1, 1, -1, 1, 1))


def bitplanes(x: Tensor, k: int = 8, gray: bool = False) -> Tensor:
    v = x.long()
    if gray:
        v = v ^ (v >> 1)
    shifts = torch.arange(7, 7 - k, -1, device=x.device).view(1, 1, -1, 1, 1)
    return _expand(((v.unsqueeze(2) >> shifts) & 1).bool())


def n_bits(name: str) -> int:
    """Bits per colour channel."""
    if "+" in name:
        return sum(n_bits(p) for p in name.split("+"))
    if name in ("raw", "thr", "otsu", "agt"):
        return 1
    for prefix in ("therm-u", "therm-q", "onehot", "bits", "gray"):
        if name.startswith(prefix):
            return int(name[len(prefix):])
    raise ValueError(f"unknown encoding {name!r}")


def build(name: str, stats: dict):
    """Encoder function for ``name``. ``stats``: ``mean`` and ``std`` (C,), and ``train`` (the uint8
    training images, only read by ``therm-q``)."""
    if "+" in name:
        parts = [build(p, stats) for p in name.split("+")]
        return lambda x: torch.cat([f(x) for f in parts], 1)
    if name == "raw":
        return lambda x: raw(x, stats["mean"].to(x.device), stats["std"].to(x.device))
    if name == "thr":
        return threshold
    if name == "otsu":
        return otsu
    if name == "agt":
        return agt
    k = n_bits(name)
    if name.startswith("therm-u"):
        thr = uniform_thresholds(k)
        return lambda x: thermometer(x, thr)
    if name.startswith("therm-q"):
        thr = quantile_thresholds(stats["train"], k)
        return lambda x: thermometer(x, thr)
    if name.startswith("onehot"):
        return lambda x: onehot(x, k)
    if name.startswith("bits"):
        return lambda x: bitplanes(x, k)
    if name.startswith("gray"):
        return lambda x: bitplanes(x, k, gray=True)
    raise ValueError(f"unknown encoding {name!r}")
