"""Two-stage training:
  Stage 1: FP32/AMP pretraining for EPOCHS_FP epochs.
  Stage 2: QAT (quantization-aware training) fine-tuning for EPOCHS_QAT epochs.

QAT is critical for INT8 deployment on SSE4.2/NEONv7 — post-training
quantization will lose 3-7 mAP points on a model this small, but QAT
typically recovers most of that gap (< 1 mAP drop vs FP32).

The QAT recipe uses fbgemm backend (works for both x86 and ARM at training
time; the QConfig is symmetric per-tensor weights / asymmetric per-tensor
activations, which is what ncnn INT8 expects when you deploy).

VRAM tuning for 6GB:
  - 320x320, batch 32, fp16: ~3.5GB during FP stage
  - During QAT: fake-quant ops add ~30% memory, so batch may need to drop to 24
  - If you OOM, lower BATCH_SIZE in config.py
"""
import argparse
import time
import copy
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.ao.quantization import (
    get_default_qat_qconfig,
    prepare_qat,
    QConfig,
    FakeQuantize,
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
)

import config as C
from model import build_model
from dataset import build_train_dataset, build_val_dataset, collate_fn
from loss import compute_loss


def get_ncnn_qat_qconfig():
    """QConfig matching ncnn's INT8 inference assumptions:
      - Activations: asymmetric per-tensor, uint8, moving-average min/max
      - Weights: symmetric per-channel, int8, moving-average min/max
    ncnn supports per-channel weight scales since 2021, so this works well.
    """
    activation_fq = FakeQuantize.with_args(
        observer=MovingAverageMinMaxObserver,
        quant_min=0,
        quant_max=255,
        dtype=torch.quint8,
        qscheme=torch.per_tensor_affine,
        reduce_range=False,
    )
    weight_fq = FakeQuantize.with_args(
        observer=MovingAveragePerChannelMinMaxObserver,
        quant_min=-127,
        quant_max=127,
        dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric,
        ch_axis=0,
        reduce_range=False,
    )
    return QConfig(activation=activation_fq, weight=weight_fq)


def build_loaders():
    train_ds = build_train_dataset()
    val_ds = build_val_dataset()

    # Class-balanced sampling: rare classes may make up a small fraction of
    # annotations. Weighted sampler draws images containing rare classes
    # much more often, boosting their exposure per epoch.
    from dataset import build_class_balanced_sample_weights
    from torch.utils.data import WeightedRandomSampler
    sample_weights = build_class_balanced_sample_weights(train_ds)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_ds),   # same epoch length, just different distribution
        replacement=True,
    )
    train_loader = DataLoader(
        train_ds, batch_size=C.BATCH_SIZE, sampler=sampler,
        num_workers=C.NUM_WORKERS, collate_fn=collate_fn,
        pin_memory=True, drop_last=True, persistent_workers=C.NUM_WORKERS > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=C.BATCH_SIZE, shuffle=False,
        num_workers=C.NUM_WORKERS, collate_fn=collate_fn,
        pin_memory=True, persistent_workers=C.NUM_WORKERS > 0,
    )
    return train_loader, val_loader


def make_optimizer(model, lr):
    # Standard SGD with momentum tends to converge better than AdamW for small
    # detectors. Bias and BN weights get no weight decay.
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or n.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.SGD(
        [
            {"params": decay, "weight_decay": C.WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr, momentum=0.9, nesterov=True,
    )


def cosine_with_warmup(optimizer, total_epochs, steps_per_epoch, warmup_epochs):
    """Cosine LR with linear warmup."""
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159265)).item())

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def quick_val(model, loader, device, max_batches=50):
    """Loss-only validation. For real mAP, plug in pycocotools after training."""
    model.eval()
    total = 0.0
    n = 0
    for i, (imgs, boxes, labels) in enumerate(loader):
        if i >= max_batches:
            break
        imgs = imgs.to(device, non_blocking=True)
        outputs = model(imgs)
        loss, _ = compute_loss(outputs, list(zip(boxes, labels)), device)
        total += float(loss)
        n += 1
    model.train()
    return total / max(n, 1)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, epoch, use_amp):
    model.train()
    t0 = time.time()
    running = {"loss": 0.0, "cls": 0.0, "reg": 0.0, "obj": 0.0}
    n_batches = 0

    for step, (imgs, boxes, labels) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)
        targets_list = list(zip(boxes, labels))

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast(dtype=torch.float16):
                outputs = model(imgs)
                loss, parts = compute_loss(outputs, targets_list, device)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(imgs)
            loss, parts = compute_loss(outputs, targets_list, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

        scheduler.step()

        running["loss"] += float(loss)
        running["cls"] += parts["cls"]
        running["reg"] += parts["reg"]
        running["obj"] += parts["obj"]
        n_batches += 1

        if step % 50 == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"  epoch {epoch} step {step}/{len(loader)} "
                  f"loss={float(loss):.4f} "
                  f"(cls={parts['cls']:.3f} reg={parts['reg']:.3f} obj={parts['obj']:.3f}) "
                  f"lr={lr:.5f} npos={parts['n_pos']}")

    dt = time.time() - t0
    for k in running:
        running[k] /= max(n_batches, 1)
    print(f"  epoch {epoch} done in {dt:.1f}s | "
          f"avg loss={running['loss']:.4f} "
          f"(cls={running['cls']:.3f} reg={running['reg']:.3f} obj={running['obj']:.3f})")
    return running


def train_fp_stage(model, train_loader, val_loader, device):
    print(f"\n=== Stage 1: FP pretraining ({C.EPOCHS_FP} epochs) ===")
    optimizer = make_optimizer(model, C.LR_FP)
    scheduler = cosine_with_warmup(
        optimizer, C.EPOCHS_FP, len(train_loader), C.WARMUP_EPOCHS
    )
    scaler = torch.cuda.amp.GradScaler(enabled=C.USE_AMP)

    best_val = float("inf")
    for epoch in range(C.EPOCHS_FP):
        train_one_epoch(model, train_loader, optimizer, scheduler, scaler,
                        device, epoch, use_amp=C.USE_AMP)
        val_loss = quick_val(model, val_loader, device)
        print(f"  [val] loss={val_loss:.4f}")

        ckpt_path = C.CKPT_DIR / f"fp_epoch_{epoch:03d}.pt"
        torch.save({"model": model.state_dict(), "epoch": epoch, "val": val_loss}, ckpt_path)
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val_loss},
                       C.CKPT_DIR / "fp_best.pt")
            print(f"  [val] new best — saved fp_best.pt")
    return model


def train_qat_stage(model, train_loader, val_loader, device):
    print(f"\n=== Stage 2: QAT fine-tuning ({C.EPOCHS_QAT} epochs) ===")

    # Fusion requires eval mode (so BN running stats are absorbed correctly),
    # then prepare_qat requires train mode. Order matters.
    model.cpu().eval()
    model.fuse_model()
    model.train()                       # <-- flip back to train BEFORE prepare_qat
    model.qconfig = get_ncnn_qat_qconfig()
    prepare_qat(model, inplace=True)
    model.to(device)
    print("  QAT prepared. Fake-quant observers active.")

    # QAT uses a much lower LR
    optimizer = make_optimizer(model, C.LR_QAT)
    scheduler = cosine_with_warmup(
        optimizer, C.EPOCHS_QAT, len(train_loader), warmup_epochs=1
    )
    # No AMP during QAT — fake-quant ops + fp16 can be unstable
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    best_val = float("inf")
    for epoch in range(C.EPOCHS_QAT):
        # FCOS/QAT trick: freeze BN stats partway through to stabilize
        if epoch >= C.EPOCHS_QAT // 2:
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad = False

        train_one_epoch(model, train_loader, optimizer, scheduler, scaler,
                        device, epoch, use_amp=False)
        val_loss = quick_val(model, val_loader, device)
        print(f"  [qat val] loss={val_loss:.4f}")

        ckpt_path = C.CKPT_DIR / f"qat_epoch_{epoch:03d}.pt"
        torch.save({"model": model.state_dict(), "epoch": epoch, "val": val_loss}, ckpt_path)
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val_loss},
                       C.CKPT_DIR / "qat_best.pt")
            print(f"  [qat val] new best — saved qat_best.pt")

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-fp", type=str, default=None,
                        help="Path to FP checkpoint to skip FP stage")
    parser.add_argument("--skip-qat", action="store_true",
                        help="Train FP only, no QAT")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device(C.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader = build_loaders()
    model = build_model().to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e3:.1f}K")

    if args.resume_fp:
        ckpt = torch.load(args.resume_fp, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed FP weights from {args.resume_fp}")
    else:
        train_fp_stage(model, train_loader, val_loader, device)
        # Reload best FP weights for QAT
        ckpt = torch.load(C.CKPT_DIR / "fp_best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded fp_best.pt (val={ckpt['val']:.4f}) for QAT")

    if not args.skip_qat:
        train_qat_stage(model, train_loader, val_loader, device)

    print("\nTraining complete.")
    print(f"FP best:  {C.CKPT_DIR / 'fp_best.pt'}")
    if not args.skip_qat:
        print(f"QAT best: {C.CKPT_DIR / 'qat_best.pt'}")
    print("Next step: run export.py to produce ONNX + ncnn-ready model.")


if __name__ == "__main__":
    main()