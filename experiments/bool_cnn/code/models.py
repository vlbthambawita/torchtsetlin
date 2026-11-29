"""The CNNs. Only the number of input channels changes with the encoding.

resnet18   the CIFAR form of ResNet-18 (3x3 stem, no max-pooling), 11.2 M parameters
wrn28-10   Wide ResNet 28-10 (Zagoruyko & Komodakis), 36.5 M parameters
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.short is None else self.short(x)), inplace=True)


class ResNet18(nn.Module):
    def __init__(self, in_channels, n_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        layers, cin = [], 64
        for cout, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers += [BasicBlock(cin, cout, stride), BasicBlock(cout, cout, 1)]
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1), 1))


class WideBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.b1 = nn.BatchNorm2d(cin)
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.short = None if (stride == 1 and cin == cout) else nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        o = F.relu(self.b1(x), inplace=True)
        y = self.c1(o)
        y = self.c2(F.relu(self.b2(y), inplace=True))
        return y + (x if self.short is None else self.short(o))


class WideResNet(nn.Module):
    def __init__(self, in_channels, n_classes=10, depth=28, widen=10):
        super().__init__()
        n, w = (depth - 4) // 6, (16, 16 * widen, 32 * widen, 64 * widen)
        self.stem = nn.Conv2d(in_channels, w[0], 3, 1, 1, bias=False)
        layers, cin = [], w[0]
        for cout, stride in ((w[1], 1), (w[2], 2), (w[3], 2)):
            for i in range(n):
                layers.append(WideBlock(cin, cout, stride if i == 0 else 1))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, n_classes)

    def forward(self, x):
        y = F.relu(self.bn(self.layers(self.stem(x))), inplace=True)
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(y, 1), 1))


def build(name, in_channels, n_classes=10):
    if name == "resnet18":
        return ResNet18(in_channels, n_classes)
    if name == "wrn28-10":
        return WideResNet(in_channels, n_classes)
    raise ValueError(name)
