"""
ResNet-18, adapted for 32x32 CIFAR-style images.

IMPORTANT: torchvision.models.resnet18 is built for 224x224 ImageNet images —
its first layer (7x7 conv, stride 2) plus a maxpool immediately shrinks a
32x32 image down to 8x8 before the residual blocks even start, throwing away
most of the spatial detail. The standard fix (used in the original ResNet
paper's CIFAR experiments, and in virtually every CIFAR benchmark repo) is a
3x3 stride-1 first conv and no initial maxpool. That's what this file does.

We also expose the penultimate-layer features (the vector right before the
final linear classifier) since that's exactly what SDM's exemplar adaptor
needs as input.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride,
                                padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1,
                                padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet18CIFAR(nn.Module):
    def __init__(self, num_classes=100):
        super().__init__()
        self.in_planes = 64

        # 3x3 stride-1 stem, no maxpool -- the CIFAR-appropriate variant.
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = 512
        self.fc = nn.Linear(self.feature_dim, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x, return_features=False):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        features = torch.flatten(out, 1)  # (batch, 512) -- penultimate layer
        logits = self.fc(features)
        if return_features:
            return logits, features
        return logits


def build_model(num_classes=100):
    return ResNet18CIFAR(num_classes=num_classes)


if __name__ == "__main__":
    m = build_model()
    x = torch.randn(4, 3, 32, 32)
    logits, feats = m(x, return_features=True)
    print("logits shape:", logits.shape)   # (4, 100)
    print("features shape:", feats.shape)  # (4, 512)
