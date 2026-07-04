from __future__ import annotations

import torch
from torch import Tensor, nn


class PianoModelBlock(nn.Module):
    def __init__(self, in_dim, out_dim, pad=True, ksize=(3, 3), stride=(1, 1), drop=0.0):
        super().__init__()
        padding = (ksize[0] // 2, ksize[1] // 2) if pad else (0, 0)
        self.features = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=1, bias=False, padding=0),
            nn.BatchNorm2d(out_dim),
            nn.LeakyReLU(inplace=True),
            nn.Dropout(p=drop),
            nn.Conv2d(out_dim, out_dim, kernel_size=ksize, stride=stride, bias=False, padding=padding),
            nn.BatchNorm2d(out_dim),
        )
        self.relu = nn.LeakyReLU(inplace=True)
        self.downsample = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=stride, bias=False, padding=0),
            nn.BatchNorm2d(out_dim),
        )

    def forward(self, x: Tensor):
        return self.relu(self.features(x) + self.downsample(x))


class PianoModelSmallSelf(nn.Module):
    def __init__(self, input_size=(120, 640), k=15, downscale_dim_sizes=(16, 32, 64, 80, 96, 128)):
        super().__init__()
        self.register_buffer("k", torch.tensor(k))
        self.feat1 = nn.Sequential(
            PianoModelBlock(k, downscale_dim_sizes[0], ksize=(1, 1), stride=1),
            PianoModelBlock(downscale_dim_sizes[0], downscale_dim_sizes[1], ksize=(3, 3), stride=1),
            PianoModelBlock(downscale_dim_sizes[1], downscale_dim_sizes[1], ksize=(3, 3), stride=1),
            PianoModelBlock(downscale_dim_sizes[1], downscale_dim_sizes[1], ksize=(3, 3), stride=1),
            PianoModelBlock(downscale_dim_sizes[1], downscale_dim_sizes[1], ksize=(3, 3), stride=(2, 1)),
        )
        self.feat2 = nn.Sequential(
            PianoModelBlock(downscale_dim_sizes[1], downscale_dim_sizes[2], ksize=(1, 1), stride=1),
            PianoModelBlock(downscale_dim_sizes[2], downscale_dim_sizes[2], ksize=(5, 5), stride=(2, 1)),
            PianoModelBlock(downscale_dim_sizes[2], downscale_dim_sizes[2], ksize=(3, 3), stride=1),
            PianoModelBlock(downscale_dim_sizes[2], downscale_dim_sizes[2], ksize=(3, 3), stride=1),
            PianoModelBlock(downscale_dim_sizes[2], downscale_dim_sizes[2], ksize=(3, 3), stride=1),
            PianoModelBlock(downscale_dim_sizes[2], downscale_dim_sizes[2], ksize=(5, 5), stride=2),
        )
        self.feat3 = nn.Sequential(
            PianoModelBlock(downscale_dim_sizes[2], downscale_dim_sizes[3], ksize=(1, 1), stride=1),
            PianoModelBlock(downscale_dim_sizes[3], downscale_dim_sizes[3], ksize=(5, 5), stride=2),
            PianoModelBlock(downscale_dim_sizes[3], downscale_dim_sizes[3], ksize=(3, 3), stride=1),
            PianoModelBlock(downscale_dim_sizes[3], downscale_dim_sizes[3], ksize=(7, 7), stride=2),
            PianoModelBlock(downscale_dim_sizes[3], downscale_dim_sizes[4], ksize=(1, 1), stride=1),
            PianoModelBlock(downscale_dim_sizes[4], downscale_dim_sizes[4], ksize=(3, 3), stride=1),
            PianoModelBlock(downscale_dim_sizes[4], downscale_dim_sizes[5], ksize=(3, 3), stride=1),
            PianoModelBlock(downscale_dim_sizes[5], downscale_dim_sizes[5], ksize=(3, 3), stride=1),
        )
        self.fc_feat = nn.Linear(round(input_size[0] / 32) * input_size[1] // 8, 1)
        self.bn = nn.LayerNorm(downscale_dim_sizes[-1])
        self.key_fc = nn.Linear(downscale_dim_sizes[-1], 88)
        self.key_fc_2 = nn.Linear(downscale_dim_sizes[-1] * 2, 88)
        self.cc_conv = nn.Sequential(
            nn.Conv2d(downscale_dim_sizes[1] + downscale_dim_sizes[2] + downscale_dim_sizes[-1], downscale_dim_sizes[-1], kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(downscale_dim_sizes[-1]),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(downscale_dim_sizes[-1], downscale_dim_sizes[-1], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(downscale_dim_sizes[-1]),
            nn.LeakyReLU(inplace=True),
            nn.Flatten(2),
            nn.Linear(round(input_size[0] / 32) * input_size[1] // 8, 1),
        )
        self.phase = None
        self.set_phase(1)

    def set_phase(self, phase):
        self.phase = phase
        if phase == 1:
            self.feat1.requires_grad_(True)
            self.feat2.requires_grad_(True)
            self.feat3.requires_grad_(True)
            self.fc_feat.requires_grad_(True)
            self.bn.requires_grad_(True)
            self.key_fc.requires_grad_(True)
            self.cc_conv.requires_grad_(False)
            self.key_fc_2.requires_grad_(False)
        elif phase == 2:
            self.feat1.requires_grad_(False)
            self.feat2.requires_grad_(False)
            self.feat3.requires_grad_(True)
            self.fc_feat.requires_grad_(True)
            self.bn.requires_grad_(True)
            self.key_fc.requires_grad_(False)
            self.cc_conv.requires_grad_(True)
            self.key_fc_2.requires_grad_(True)
        else:
            raise ValueError(f"unsupported phase: {phase}")

    def forward(self, x: Tensor, do_sigmoid=True):
        f1 = self.feat1(x)
        f2 = self.feat2(f1)
        f3 = self.feat3(f2)
        feats = self.fc_feat(f3.flatten(2))
        feats = self.bn(feats.squeeze(2))
        if self.phase == 1:
            y = self.key_fc(feats.flatten(1))
        elif self.phase == 2:
            f1 = torch.nn.functional.interpolate(f1, f3.shape[-2:], mode="bilinear")
            f2 = torch.nn.functional.interpolate(f2, f3.shape[-2:], mode="bilinear")
            f = torch.cat([f1, f2, f3], dim=1)
            f = self.cc_conv(f).squeeze(-1)
            y = self.key_fc_2(torch.concat([feats, f], dim=1))
        else:
            raise ValueError(f"unsupported phase: {self.phase}")
        return torch.sigmoid(y) if do_sigmoid else y


def load_vptnet_checkpoint(path, map_location="cpu"):
    checkpoint = torch.load(path, map_location=map_location)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    state = {key.replace("module.", ""): value for key, value in state.items()}
    model = PianoModelSmallSelf(k=15)
    model.load_state_dict(state, strict=False)
    model.set_phase(2)
    model.eval()
    return model
