# src/model_resnet18_1ch.py
import torch.nn as nn
from torchvision.models import resnet18


def build_resnet18_1ch(num_classes: int = 1, pretrained: bool = False):
    """
    ResNet18 modified for 1-channel input and binary output (single logit).
    """
    model = resnet18(pretrained=pretrained)

    old = model.conv1
    model.conv1 = nn.Conv2d(
        in_channels=1,
        out_channels=old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=False
    )

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model