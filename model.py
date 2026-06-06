"""picoVision-LE — lightweight anchor-free detector for old-CPU deployment.

Design choices driven by SSE4.2 / NEONv7 INT8 constraints:
- Only 3x3 dense convs (group=1) and 1x1 convs.
- ReLU everywhere (folds into requantization for free).
- No SE, no hard-swish, no depthwise separable.
- Channel counts multiples of 8.
- Linear box regression (no exp on the inference side).
- Stride-16 single-scale head (no FPN -> no upsample/concat overhead).

Total compute target: ~40 MOps at 320x320 input.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import QuantStub, DeQuantStub

import config as C


class ConvBNReLU(nn.Module):
    """The only building block. Fuses to Conv+ReLU at INT8 deploy time."""
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None):
        super().__init__()
        if p is None:
            p = k // 2
        # bias=False because the BN absorbs it; after BN fusion the deployed
        # op is Conv2d with bias, which is what ncnn expects.
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuse(self):
        """Fuse conv+bn+relu in-place. Required before QAT prepare."""
        torch.ao.quantization.fuse_modules(
            self, [["conv", "bn", "act"]], inplace=True
        )


class Backbone(nn.Module):
    """4-stage backbone reaching stride 16.

    Downsampling chain on 320x320 input:
      stem      (s=2) -> 160x160   stride 2
      stage 0   (s=2) -> 80x80     stride 4
      stage 1   (s=2) -> 40x40     stride 8
      stage 2   (s=2) -> 20x20     stride 16   <-- final feature map
      stage 3   (s=1) -> 20x20     stride 16   (refinement, no downsample)
    """
    def __init__(self, in_ch=C.INPUT_CHANNELS):
        super().__init__()
        chs = C.BACKBONE_CHANNELS  # [16, 32, 48, 96]
        blocks = C.BACKBONE_BLOCKS  # [1, 2, 3, 3]

        # Stem: stride 2 -> 160x160
        self.stem = ConvBNReLU(in_ch, chs[0], k=3, s=2)

        # 4 stages. First 3 stages downsample by 2; the 4th refines at stride 16.
        stages = []
        prev = chs[0]
        for i, (ch, n) in enumerate(zip(chs, blocks)):
            stage_layers = []
            # Downsample on the first 3 stages, keep resolution on the 4th
            stride = 2 if i < 3 else 1
            stage_layers.append(ConvBNReLU(prev, ch, k=3, s=stride))
            for _ in range(n - 1):
                stage_layers.append(ConvBNReLU(ch, ch, k=3, s=1))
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