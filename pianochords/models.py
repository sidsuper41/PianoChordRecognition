from pathlib import Path

import torch
from torch import nn

from .common import CLASSES, PRETRAINED_URL, sha256


class SmallCNN(nn.Module):
    def __init__(self, classes=6):
        super().__init__()
        layers = []
        channel_sizes = [3, 16, 32, 64]
        for cin, cout in zip(channel_sizes[:-1], channel_sizes[1:]):
            layers.extend([nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                           nn.ReLU(inplace=True), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*layers)

        # Keep a rough finger/key layout before the final classifier.
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(64*4*4, classes)
        initialize(self)

    def forward(self, x):
        x = self.features(x)
        return self.fc(torch.flatten(self.pool(x), 1))


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                                            nn.BatchNorm2d(cout))

    def forward(self, x):
        skip = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + skip)


class ResNet18(nn.Module):
    def __init__(self, classes=6):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._stage(64, 64, 1)
        self.layer2 = self._stage(64, 128, 2)
        self.layer3 = self._stage(128, 256, 2)
        self.layer4 = self._stage(256, 512, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, classes)
        initialize(self)

    @staticmethod
    def _stage(cin, cout, stride):
        return nn.Sequential(BasicBlock(cin, cout, stride), BasicBlock(cout, cout))

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))


def initialize(net):
    for layer in net.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)


def download_pretrained(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        torch.hub.download_url_to_file(PRETRAINED_URL, str(path), hash_prefix="f37072fd", progress=True)
    if not sha256(path).startswith("f37072fd"):
        raise ValueError("The pretrained weight checksum does not match the official ResNet18 file.")
    return path


def make_model(model_name, pretrained=None):
    if model_name == "small_cnn":
        return SmallCNN(len(CLASSES))
    if model_name != "resnet18":
        raise ValueError(f"Unknown model: {model_name}.")
    net = ResNet18(len(CLASSES))
    if pretrained is not None:
        path = Path(pretrained)
        if not path.is_file():
            raise FileNotFoundError(f"Missing pretrained weights: {path}. Run download-weights first.")
        if not sha256(path).startswith("f37072fd"):
            raise ValueError("Unexpected pretrained ResNet18 file.")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        weights = {k: v for k, v in weights.items() if not k.startswith("fc.")}
        load_info = net.load_state_dict(weights, strict=False)
        if set(load_info.missing_keys) != {"fc.weight", "fc.bias"} or load_info.unexpected_keys:
            raise ValueError(f"Pretrained backbone keys did not match: {load_info}.")
    return net


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != CLASSES:
        raise ValueError("Checkpoint class order differs from this project's class order.")
    net = make_model(checkpoint["model_type"])
    net.load_state_dict(checkpoint["state_dict"], strict=True)
    return net.to(device).eval(), checkpoint
