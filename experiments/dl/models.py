"""Pixel models and frozen ImageNet embedding paths for E5."""
from torch import nn
from torchvision import models

from dl import common  # Set TORCH_HOME before constructing pretrained models.

BACKBONES = {
    "mobilenet_v3_large": ("IMAGENET1K_V2", 960),
    "resnet50": ("IMAGENET1K_V2", 2048),
    "vgg16": ("IMAGENET1K_V1", 512),
}


class StockCNN(nn.Module):
    def __init__(self, width_mult=1.0, dropout=0.3, n_classes=3):
        super().__init__()
        layers = []
        previous = 3
        for width in (32, 64, 128, 256):
            width = int(width * width_mult)
            for incoming in (previous, width):
                layers.extend([nn.Conv2d(incoming, width, 3, padding=1, bias=False),
                               nn.BatchNorm2d(width), nn.ReLU()])
            layers.append(nn.MaxPool2d(2))
            previous = width
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Dropout(dropout), nn.Linear(previous, n_classes))

    def forward(self, x):
        return self.net(x)


def conv_base(name):
    model = getattr(models, name)(weights=BACKBONES[name][0])
    if name == "resnet50":
        return nn.Sequential(*list(model.children())[:-2])
    return model.features


class FineTuneNet(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.base = conv_base(name)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.2), nn.Linear(BACKBONES[name][1], 3))

    def forward(self, x):
        return self.head(self.base(x))


class EmbedNet(nn.Module):
    def __init__(self, name):
        super().__init__()
        if name == "vgg16_fc7":
            model = models.vgg16(weights="IMAGENET1K_V1")
            self.net = nn.Sequential(model.features, model.avgpool, nn.Flatten(),
                                     *list(model.classifier.children())[:5])
        else:
            self.net = nn.Sequential(conv_base(name), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.eval()

    def forward(self, x):
        return self.net(x)
