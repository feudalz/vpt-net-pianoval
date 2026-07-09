from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class STSModel(nn.Module):
    def __init__(self, k=5, do_agg=True, do_slope=True):
        super().__init__()
        self.register_buffer("k", torch.tensor(k))
        self.backbone = torch.hub.load("pytorch/vision:v0.10.0", "resnet18", pretrained=True)
        self.do_agg = do_agg
        self.do_slope = do_slope
        if do_agg:
            self.agg = nn.Conv3d(64, 64, (k, 1, 1))
        self.backbone.conv1 = nn.Conv2d(k if not do_agg else 1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if do_slope:
            slope = torch.arange(0, 88, dtype=torch.float32) / 87
            self.register_buffer("slope_vector", slope.unsqueeze(0).unsqueeze(0))
            self.slope_vector_mods = nn.Sequential(nn.Conv1d(1, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 64, 3, padding=1), nn.ReLU())
            self.slope_vector_conv = nn.Conv2d(320, 256, kernel_size=3, padding=1)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 88)

    @staticmethod
    def parallelize(x):
        return x.reshape([x.shape[0] * x.shape[1]] + list(x.shape[2:]))

    @staticmethod
    def unparallelize(x, features):
        return x.reshape([x.shape[0] // features, features] + list(x.shape[1:]))

    def forward(self, x):
        if self.do_agg:
            x = self.parallelize(x).unsqueeze(1)
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        if self.do_agg:
            x = self.unparallelize(x, int(self.k)).moveaxis(1, 2)
            x = self.agg(x).squeeze(2)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        if self.do_slope:
            slope = self.slope_vector_mods(self.slope_vector).unsqueeze(2)
            slope = F.interpolate(slope, (1, 100), mode="bilinear")
            slope = slope.repeat(1, 1, 5, 1).reshape(1, 64, 10, 50)
            slope = slope.expand(x.shape[0], -1, -1, -1)
            x = self.slope_vector_conv(torch.cat((x, slope), dim=1))
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        return torch.sigmoid(self.backbone.fc(x))


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class FeatureTransformBlock(nn.Module):
    def __init__(self, in_planes, out_planes=512, stride=1):
        super().__init__()
        self.conv0 = nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, padding=1, bias=False)
        self.conv1 = conv3x3(out_planes, out_planes, stride)
        self.bn1 = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_planes, out_planes)
        self.avgpool1 = nn.AvgPool2d(kernel_size=(2, 2), stride=2)
        self.avgpool2 = nn.AvgPool2d(kernel_size=(3, 3), stride=1)

    def forward(self, x, avg=True):
        residual = self.conv0(x)
        out = self.relu(self.bn1(self.conv1(residual)))
        out = self.conv2(out) + residual
        return self.avgpool1(out) if avg else self.avgpool2(out)


class FeatureRefinementBlock(nn.Module):
    def __init__(self, low_channels, high_channels):
        super().__init__()
        self.fc1 = nn.Linear(low_channels + high_channels, high_channels)
        self.fc2 = nn.Linear(high_channels, high_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, low, high):
        z = F.avg_pool2d(torch.cat([low, high], dim=1), kernel_size=low.size()[2:])
        z = self.fc2(self.relu(self.fc1(torch.flatten(z, 1))))
        z = torch.sigmoid(z).unsqueeze(2).repeat(1, 1, low.shape[2] * low.shape[3]).view(-1, low.shape[1], low.shape[2], low.shape[3])
        return z * low


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class AudeoResNet(nn.Module):
    def __init__(self, block=BasicBlock, layers=(2, 2, 2, 2), num_classes=88):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(5, 64, kernel_size=(11, 11), stride=(2, 2), padding=(4, 4), bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.ftb2_1 = FeatureTransformBlock(128, 128)
        self.ftb2_2 = FeatureTransformBlock(128, 128)
        self.frb2 = FeatureRefinementBlock(128, 128)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.ftb3 = FeatureTransformBlock(256, 128)
        self.frb3 = FeatureRefinementBlock(128, 128)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.ftb4 = FeatureTransformBlock(512, 128)
        self.frb4 = FeatureRefinementBlock(64, 128)
        self.toplayer = nn.Conv2d(512, 64, kernel_size=1, stride=1, padding=0)
        self.toplayer_bn = nn.BatchNorm2d(64)
        self.toplayer_relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(128, 128, kernel_size=1)
        self.fc = nn.Linear(128, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                n = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                module.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data.fill_(1)
                module.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(planes * block.expansion))
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        layers.extend(block(self.inplanes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x):
        h = self.maxpool(self.relu1(self.bn1(self.conv1(x))))
        x1 = self.layer1(h)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x5 = self.toplayer_relu(self.toplayer_bn(self.toplayer(x4)))
        x2 = self.ftb2_2(self.ftb2_1(x2))
        x3 = self.ftb3(x3)
        x4 = self.ftb4(x4, avg=False)
        p4 = self.frb4(x4, x5)
        p3 = self.frb3(x3, p4)
        p2 = self.frb2(x2, p3)
        out = F.softmax((p2 * p3).view(p2.shape[0], p2.shape[1], -1), dim=2).view_as(p2)
        out = self.conv2(out * p4) + p4
        out = F.avg_pool2d(out, kernel_size=out.size()[2:])
        return torch.sigmoid(self.fc(torch.flatten(out, 1)))


class VideoMAEForPiano(nn.Module):
    def __init__(self, checkpoint="MCG-NJU/videomae-base-finetuned-kinetics"):
        super().__init__()
        from transformers import VideoMAEModel

        self.videomae = VideoMAEModel.from_pretrained(checkpoint)
        self.fc_norm = nn.LayerNorm(self.videomae.config.hidden_size)
        self.classifier = nn.Linear(self.videomae.config.hidden_size, 88)

    def forward(self, pixel_values):
        out = self.videomae(pixel_values, return_dict=True)
        x = self.fc_norm(out.last_hidden_state.mean(1))
        return torch.sigmoid(self.classifier(x))


def build_baseline(name: str) -> nn.Module:
    if name == "sts":
        return STSModel(k=5, do_agg=True, do_slope=True)
    if name == "audeo":
        return AudeoResNet(num_classes=88)
    if name == "transformer":
        return VideoMAEForPiano()
    raise ValueError(f"unknown baseline: {name}")
