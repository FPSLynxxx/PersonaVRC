#!/usr/bin/env python3
"""
Export the visionOS 2+ Stateful ANE PoC model (`PersonaFaceTracker.mlpackage`)
matching Section 4.1 & 4.3 of the Event-Synthesized Face & Eye Tracking spec:

  - Pure 4D Conv2d backbone + 1x1 Conv2d gated temporal recurrence (no LSTM/GRU)
  - Strict 32-channel alignment (32 -> 64 -> 96 -> 128 -> 256 -> 128)
  - Persistent in-place FP16 MLState buffer: `temporal_state` [1, 128, 1, 1]
  - Zero-calibration `z_neutral` [1, 128, 1, 1] delta conditioning
  - Output head [1, 72, 1, 1]: 64 UE basis + 4 gaze + 2 log_var + 2 blink
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct


class DepthwiseSeparableBlock(nn.Module):
    """ANE-friendly 4D depthwise-separable Conv2d block with 32-ch alignment."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.bn1(self.dw(x)))
        x = F.silu(self.bn2(self.pw(x)))
        return x


class PersonaANEBackbone(nn.Module):
    """Lightweight 224x224 -> [1, 128, 1, 1] backbone targeting <1 ms on 16-core ANE."""

    def __init__(self):
        super().__init__()
        # 224 -> 112 -> 56 -> 28 -> 14 -> 7 -> 1
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.stage1 = DepthwiseSeparableBlock(32, 64, stride=2)
        self.stage2 = DepthwiseSeparableBlock(64, 64, stride=2)
        self.stage3 = DepthwiseSeparableBlock(64, 96, stride=2)
        self.stage4 = DepthwiseSeparableBlock(96, 128, stride=2)
        # Fixed 7x7 depthwise conv -> 1x1 bottleneck avoids dynamic pool fallbacks on ANE
        self.pool_conv = nn.Conv2d(128, 128, kernel_size=7, stride=1, padding=0, groups=128, bias=False)
        self.proj = nn.Conv2d(128, 128, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = F.silu(self.pool_conv(x))
        return self.proj(x)


class StatefulPersonaTracker(nn.Module):
    """Exact Section 4.1 stateful architecture compiled to native MLState."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone  # Outputs [1, 128, 1, 1]
        # 32-channel-aligned 4D state buffer compiled to in-place FP16 MLState
        self.register_buffer("temporal_state", torch.zeros(1, 128, 1, 1, dtype=torch.float32))
        self.gate_conv = nn.Conv2d(256, 128, kernel_size=1)
        self.delta_fuse = nn.Conv2d(256, 128, kernel_size=1)
        self.out_head = nn.Conv2d(128, 72, kernel_size=1)  # 64 UE + 4 gaze + 2 log_var + 2 blink

    def forward(self, face_crop: torch.Tensor, z_neutral: torch.Tensor):
        z_cur = self.backbone(face_crop)  # [1, 128, 1, 1]
        gate = torch.sigmoid(self.gate_conv(torch.cat([z_cur, self.temporal_state], dim=1)))
        z_temporal = gate * z_cur + (1.0 - gate) * self.temporal_state
        # CoreMLTools stateful TorchIR pass requires slice assignment on the state buffer
        self.temporal_state[:, :, :, :] = z_temporal
        z_delta = self.delta_fuse(torch.cat([z_temporal, z_temporal - z_neutral], dim=1))
        preds = self.out_head(F.silu(z_delta))
        return preds, z_cur


def main() -> int:
    parser = argparse.ArgumentParser(description="Export PersonaFaceTracker.mlpackage for visionOS 2+")
    parser.add_argument(
        "--output",
        default="visionos-app/Resources/PersonaFaceTracker.mlpackage",
        help="Destination .mlpackage path",
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    backbone = PersonaANEBackbone()
    model = StatefulPersonaTracker(backbone).eval()

    # Initialize output head bias conservatively so untrained PoC weights stay bounded near rest
    with torch.no_grad():
        model.out_head.weight.mul_(0.05)
        model.out_head.bias.zero_()

    dummy_img = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    dummy_neutral = torch.zeros(1, 128, 1, 1, dtype=torch.float32)

    with torch.no_grad():
        # check_trace=False is required because temporal_state.copy_ mutates state across trace passes
        traced = torch.jit.trace(model, (dummy_img, dummy_neutral), check_trace=False)

    target = getattr(ct.target, "visionOS2", ct.target.iOS18)
    print(f"Converting StatefulPersonaTracker with coremltools {ct.__version__}, target={target}")

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="face_crop",
                shape=(1, 3, 224, 224),
                scale=1.0 / 255.0,
                color_layout=ct.colorlayout.RGB,
            ),
            ct.TensorType(
                name="z_neutral",
                shape=(1, 128, 1, 1),
                dtype=np.float16,
            ),
        ],
        outputs=[
            ct.TensorType(name="preds", dtype=np.float16),
            ct.TensorType(name="z_cur", dtype=np.float16),
        ],
        states=[
            ct.StateType(
                wrapped_type=ct.TensorType(shape=(1, 128, 1, 1), dtype=np.float16),
                name="temporal_state",
            )
        ],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=target,
    )

    mlmodel.author = "PersonaVRC PoC"
    mlmodel.short_description = (
        "30 Hz Stateful ANE Persona Tracker (4D 1x1 Conv2d MLState FP16, "
        "z_neutral delta conditioning, 72-channel output head)."
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    mlmodel.save(args.output)
    print(f"Saved stateful Core ML package to {args.output}")
    spec = mlmodel.get_spec()
    print("Inputs:", [i.name for i in spec.description.input])
    print("States:", [s.name for s in spec.description.state])
    print("Outputs:", [o.name for o in spec.description.output])
    return 0


if __name__ == "__main__":
    sys.exit(main())
