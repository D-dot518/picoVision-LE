"""picoVision-LE — lightweight anchor-free detector for old-CPU deployment.

Target: ARM Cortex-A7 (ARMv7-A) / Cortex-A53 (ARMv8-A) at ~1 GHz, INT8.

Design choices:
- Dense 3x3 convs in the stem + first stage (raw-pixel / high-res feature
  extraction is the most precision-sensitive; depthwise on 3 channels is
  pointless).
- DEPTHWISE-SEPARABLE blocks (3x3 depthwise + 1x1 pointwise) from stage 1 on.
  On a 1 GHz A7 the dense 3x3 stack was the compute bottleneck; separating the
  deep stages cuts their MACs ~6-8x. The 1x1 pointwise convs become the dominant
  cost and run as an efficient GEMM (use_sgemm_convolution) even on ARMv7.
- ReLU everywhere (folds into requantization for free).
- Channel counts multiples of 8 (good for NEON packing).
- Linear box regression (no exp on the inference side).
- Stride-16 single-scale head (no FPN -> no upsample/concat overhead).

Precision under INT8 is preserved by the QAT qconfig's SYMMETRIC PER-CHANNEL
weight quantization (train.get_ncnn_qat_qconfig) — mandatory for depthwise convs.

NOTE: this is an architecture change from the original all-dense design. Existing
checkpoints will NOT load; retrain the FP + QAT stages (train.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import QuantStub, DeQuantStub

import config as C


class ConvBNReLU(nn.Module):
    """The core building block. Fuses to Conv+ReLU at INT8 deploy time.

    `groups=in_ch` turns this into a depthwise conv (used by DWSeparable).
    """
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, groups=1):
        super().__init__()
        if p is None:
            p = k // 2
        # bias=False because the BN absorbs it; after BN fusion the deployed
        # op is Conv2d with bias, which is what ncnn expects.
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuse(self):
        """Fuse conv+bn+relu in-place. Required before QAT prepare.
        fuse_modules handles depthwise (grouped) convs identically."""
        torch.ao.quantization.fuse_modules(
            self, [["conv", "bn", "act"]], inplace=True
        )


class DWSeparable(nn.Module):
    """Depthwise-separable block: 3x3 depthwise (does the stride) + 1x1 pointwise.

    Built from two ConvBNReLU children, so fuse_model() fuses each of them via
    the normal ConvBNReLU path — no special-casing needed for QAT/export.

    MACs vs a dense 3x3 (in=out=C, HxW output):
        dense:      H*W * C*C * 9
        separable:  H*W * C*9  +  H*W * C*C   ≈ dense / 8  for C >= 32
    """
    def __init__(self, in_ch, out_ch, s=1):
        super().__init__()
        # Depthwise 3x3 — one filter per input channel; carries the stride.
        self.dw = ConvBNReLU(in_ch, in_ch, k=3, s=s, groups=in_ch)
        # Pointwise 1x1 — mixes channels and changes their count.
        self.pw = ConvBNReLU(in_ch, out_ch, k=1, s=1)

    def forward(self, x):
        return self.pw(self.dw(x))


class Backbone(nn.Module):
    """4-stage backbone reaching stride 16.

    Downsampling chain on 320x320 input:
      stem      (s=2) -> 160x160   stride 2    dense
      stage 0   (s=2) -> 80x80     stride 4    dense
      stage 1   (s=2) -> 40x40     stride 8    depthwise-separable
      stage 2   (s=2) -> 20x20     stride 16   depthwise-separable  <-- final map
      stage 3   (s=1) -> 20x20     stride 16   depthwise-separable  (refinement)

    Stages with index >= C.SEPARABLE_FROM_STAGE use DWSeparable blocks.
    """
    def __init__(self, in_ch=C.INPUT_CHANNELS):
        super().__init__()
        chs = C.BACKBONE_CHANNELS  # [16, 32, 48, 96]
        blocks = C.BACKBONE_BLOCKS  # [1, 2, 3, 3]

        # Stem: stride 2 -> 160x160. Always dense (raw-pixel extraction).
        self.stem = ConvBNReLU(in_ch, chs[0], k=3, s=2)

        # 4 stages. First 3 stages downsample by 2; the 4th refines at stride 16.
        stages = []
        prev = chs[0]
        for i, (ch, n) in enumerate(zip(chs, blocks)):
            separable = i >= C.SEPARABLE_FROM_STAGE

            def block(cin, cout, s):
                # Depthwise-separable for the deep stages, dense for the early ones.
                return DWSeparable(cin, cout, s=s) if separable \
                    else ConvBNReLU(cin, cout, k=3, s=s)

            stage_layers = []
            # Downsample on the first 3 stages, keep resolution on the 4th
            stride = 2 if i < 3 else 1
            stage_layers.append(block(prev, ch, stride))
            for _ in range(n - 1):
                stage_layers.append(block(ch, ch, 1))
            stages.append(nn.Sequential(*stage_layers))
            prev = ch
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return x  # [B, 96, 20, 20] for 320x320 input


class DetectionHead(nn.Module):
    """Decoupled head sharing a 3x3 trunk.

    Outputs (all on the 20x20 grid):
      - cls: [B, NUM_CLASSES, 20, 20]  (sigmoid logits, per-class)
      - reg: [B, 4, 20, 20]            (l, t, r, b in stride units)
      - obj: [B, 1, 20, 20]            (centerness/objectness logits)
    """
    def __init__(self, in_ch=C.BACKBONE_CHANNELS[-1]):
        super().__init__()
        # Shared trunk — this is the "shared feature map" the user wanted.
        self.shared = ConvBNReLU(in_ch, C.HEAD_CHANNELS, k=3)

        # Classification branch
        self.cls_conv = nn.Conv2d(C.HEAD_CHANNELS, C.NUM_CLASSES, 1)

        # Regression branch (slightly bigger — localization is harder per output)
        self.reg_trunk = ConvBNReLU(C.HEAD_CHANNELS, C.REG_BRANCH_CHANNELS, k=3)
        self.reg_conv = nn.Conv2d(C.REG_BRANCH_CHANNELS, 4, 1)

        # Objectness/centerness (shared trunk, single conv)
        self.obj_conv = nn.Conv2d(C.HEAD_CHANNELS, 1, 1)

        # Init cls/obj biases for focal-loss stability:
        # initial sigmoid ~= 0.01 so loss isn't dominated by background early on.
        prior_prob = 0.01
        bias_init = -torch.log(torch.tensor((1 - prior_prob) / prior_prob))
        nn.init.constant_(self.cls_conv.bias, bias_init.item())
        nn.init.constant_(self.obj_conv.bias, bias_init.item())

    def forward(self, x):
        feat = self.shared(x)
        cls = self.cls_conv(feat)
        reg_feat = self.reg_trunk(feat)
        reg = self.reg_conv(reg_feat)
        obj = self.obj_conv(feat)

        # Plain ReLU for regression. The network learns its own output scale
        # through conv weights; we don't artificially clamp because:
        #   - clamp has zero gradient outside its range (training pathology)
        #   - ReLU folds cleanly into INT8 requantization on the deploy side
        #   - the natural distribution will land in a reasonable range as the
        #     focal/GIoU losses pull predictions toward target values
        reg = F.relu(reg)

        return cls, reg, obj


class Detector(nn.Module):
    """Full model with Quant/DeQuant stubs for QAT.

    During FP training: stubs are no-ops.
    After prepare_qat: stubs insert fake-quant observers.
    After convert: model runs in INT8.
    """
    def __init__(self):
        super().__init__()
        self.quant = QuantStub()
        self.dequant_cls = DeQuantStub()
        self.dequant_reg = DeQuantStub()
        self.dequant_obj = DeQuantStub()

        self.backbone = Backbone()
        self.head = DetectionHead()

    def forward(self, x):
        x = self.quant(x)
        feat = self.backbone(x)
        cls, reg, obj = self.head(feat)
        # Dequantize each output separately so each has its own scale —
        # important because reg has very different range from cls logits.
        cls = self.dequant_cls(cls)
        reg = self.dequant_reg(reg)
        obj = self.dequant_obj(obj)
        return cls, reg, obj

    def fuse_model(self):
        """Fuse all Conv-BN-ReLU triplets in place. Call before QAT prepare."""
        for m in self.modules():
            if isinstance(m, ConvBNReLU):
                m.fuse()


def build_model():
    return Detector()


if __name__ == "__main__":
    # Quick sanity check + FLOP estimate
    model = build_model()
    model.eval()
    x = torch.randn(1, C.INPUT_CHANNELS, C.INPUT_SIZE, C.INPUT_SIZE)
    with torch.no_grad():
        cls, reg, obj = model(x)
    print(f"cls: {cls.shape}, reg: {reg.shape}, obj: {obj.shape}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params/1e3:.1f}K")