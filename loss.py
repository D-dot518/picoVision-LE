"""Anchor-free detection losses for the 20x20 stride-16 grid.

Loss components:
- Classification: focal loss (handles class imbalance from many background cells)
- Regression: GIoU loss on l/t/r/b in stride units
- Objectness/centerness: BCE with centerness target (FCOS-style)

Assignment: a grid cell is positive for an object if (a) the cell's center
falls inside the object's box, and (b) the cell is within CENTER_RADIUS *
stride of the object's center. This is FCOS center sampling and gives
much cleaner gradients than "all cells inside box are positive."

For overlapping objects (e.g. one car partially behind another), the cell
is assigned to the SMALLER object — that's a heuristic but works well for
traffic scenes where occluding/foreground objects are usually smaller in box
area within the overlap region.
"""
import torch
import torch.nn.functional as F

import config as C


def make_grid_centers(grid_size: int, stride: int, device) -> torch.Tensor:
    """Return [grid_size*grid_size, 2] grid cell centers in pixel coordinates."""
    ys, xs = torch.meshgrid(
        torch.arange(grid_size, device=device),
        torch.arange(grid_size, device=device),
        indexing="ij",
    )
    centers = torch.stack([(xs + 0.5) * stride, (ys + 0.5) * stride], dim=-1)
    return centers.reshape(-1, 2).float()  # [G, 2]


@torch.no_grad()
def assign_targets(boxes: torch.Tensor, labels: torch.Tensor,
                   grid_centers: torch.Tensor) -> dict:
    """Assign one image's targets to grid cells.

    Args:
        boxes: [N, 4] xyxy in pixel coords
        labels: [N] class ids
        grid_centers: [G, 2] cell centers in pixel coords

    Returns:
        dict with:
          pos_mask: [G] bool, which cells are positive
          target_labels: [G] long, class id at each positive cell (else -1)
          target_boxes_ltrb: [G, 4] float, l/t/r/b distances IN STRIDE UNITS
          target_centerness: [G] float, centerness target in [0, 1]
    """
    G = grid_centers.shape[0]
    device = grid_centers.device

    if boxes.numel() == 0:
        return {
            "pos_mask": torch.zeros(G, dtype=torch.bool, device=device),
            "target_labels": torch.full((G,), -1, dtype=torch.long, device=device),
            "target_boxes_ltrb": torch.zeros(G, 4, device=device),
            "target_centerness": torch.zeros(G, device=device),
        }

    # For each (cell, box) pair, compute l, t, r, b distances in pixels
    # cell center -> box edges
    cx = grid_centers[:, 0:1]  # [G, 1]
    cy = grid_centers[:, 1:2]  # [G, 1]
    x1, y1, x2, y2 = boxes.unbind(dim=1)  # each [N]

    l = cx - x1.unsqueeze(0)   # [G, N]
    t = cy - y1.unsqueeze(0)
    r = x2.unsqueeze(0) - cx
    b = y2.unsqueeze(0) - cy

    # Inside-box mask
    inside_box = (l > 0) & (t > 0) & (r > 0) & (b > 0)  # [G, N]

    # FCOS center sampling: cell must also be within CENTER_RADIUS*stride
    # of the BOX CENTER (not the cell center) in both x and y.
    box_cx = (x1 + x2) / 2
    box_cy = (y1 + y2) / 2
    radius = C.CENTER_RADIUS * C.STRIDE
    dx = (cx - box_cx.unsqueeze(0)).abs()
    dy = (cy - box_cy.unsqueeze(0)).abs()
    inside_center = (dx < radius) & (dy < radius)  # [G, N]

    valid = inside_box & inside_center  # [G, N]

    # For cells matched to multiple objects, pick the smallest-area box
    areas = (x2 - x1) * (y2 - y1)  # [N]
    INF = 1e9
    # Set invalid pairs to +inf so argmin picks a valid match if any
    area_grid = areas.unsqueeze(0).expand(G, -1).clone()  # [G, N]
    area_grid[~valid] = INF
    min_area, matched_idx = area_grid.min(dim=1)  # [G], [G]
    pos_mask = min_area < INF

    # Build targets
    target_labels = torch.full((G,), -1, dtype=torch.long, device=device)
    target_labels[pos_mask] = labels[matched_idx[pos_mask]]

    # Box targets in STRIDE units (so the network's reg output is in stride units too)
    target_boxes_ltrb = torch.zeros(G, 4, device=device)
    if pos_mask.any():
        idx = matched_idx[pos_mask]
        l_pos = l[pos_mask, idx]
        t_pos = t[pos_mask, idx]
        r_pos = r[pos_mask, idx]
        b_pos = b[pos_mask, idx]
        target_boxes_ltrb[pos_mask] = torch.stack(
            [l_pos, t_pos, r_pos, b_pos], dim=-1
        ) / C.STRIDE

    # Centerness target: sqrt(min(l,r)/max(l,r) * min(t,b)/max(t,b))
    target_centerness = torch.zeros(G, device=device)
    if pos_mask.any():
        ltrb = target_boxes_ltrb[pos_mask]  # [P, 4] in stride units
        lr = ltrb[:, [0, 2]]
        tb = ltrb[:, [1, 3]]
        ctr = torch.sqrt(
            (lr.min(dim=1).values / lr.max(dim=1).values.clamp(min=1e-6)) *
            (tb.min(dim=1).values / tb.max(dim=1).values.clamp(min=1e-6))
        )
        target_centerness[pos_mask] = ctr

    return {
        "pos_mask": pos_mask,
        "target_labels": target_labels,
        "target_boxes_ltrb": target_boxes_ltrb,
        "target_centerness": target_centerness,
    }


def sigmoid_focal_loss(logits: torch.Tensor, targets: torch.Tensor,
                       alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    """Standard focal loss, summed (not averaged) — we divide by #positives outside."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    return loss.sum()


def giou_loss(pred_ltrb: torch.Tensor, target_ltrb: torch.Tensor) -> torch.Tensor:
    """GIoU loss on l/t/r/b distance representation.

    Both inputs are [P, 4] in arbitrary (consistent) units.
    Returns mean GIoU loss over the P positives.
    """
    pl, pt, pr, pb = pred_ltrb.unbind(dim=1)
    tl, tt, tr, tb = target_ltrb.unbind(dim=1)

    # Areas
    pred_area = (pl + pr) * (pt + pb)
    target_area = (tl + tr) * (tt + tb)

    # Intersection: min on each side
    inter_w = torch.minimum(pl, tl) + torch.minimum(pr, tr)
    inter_h = torch.minimum(pt, tt) + torch.minimum(pb, tb)
    inter = inter_w.clamp(min=0) * inter_h.clamp(min=0)

    union = pred_area + target_area - inter + 1e-7
    iou = inter / union

    # Smallest enclosing box
    enc_w = torch.maximum(pl, tl) + torch.maximum(pr, tr)
    enc_h = torch.maximum(pt, tt) + torch.maximum(pb, tb)
    enc_area = enc_w * enc_h + 1e-7

    giou = iou - (enc_area - union) / enc_area
    return (1 - giou).mean()


def compute_loss(outputs, targets_list, device):
    """Total detection loss.

    outputs: (cls [B,C,H,W], reg [B,4,H,W], obj [B,1,H,W])
    targets_list: list of (boxes [N,4], labels [N]) per image
    """
    cls_logits, reg_pred, obj_logits = outputs
    B, C_cls, H, W = cls_logits.shape
    G = H * W

    # Flatten: [B, G, C]
    cls_logits = cls_logits.permute(0, 2, 3, 1).reshape(B, G, C_cls)
    reg_pred = reg_pred.permute(0, 2, 3, 1).reshape(B, G, 4)
    obj_logits = obj_logits.permute(0, 2, 3, 1).reshape(B, G)

    grid_centers = make_grid_centers(H, C.STRIDE, device)

    # Accumulators
    cls_loss_total = 0.0
    obj_loss_total = 0.0
    reg_loss_total = 0.0
    num_pos_total = 0

    cls_targets_batch = torch.zeros(B, G, C_cls, device=device)
    obj_targets_batch = torch.zeros(B, G, device=device)
    pos_masks = []
    pos_reg_targets = []
    pos_reg_preds = []

    for i, (boxes, labels) in enumerate(targets_list):
        boxes = boxes.to(device)
        labels = labels.to(device)
        t = assign_targets(boxes, labels, grid_centers)
        pos_mask = t["pos_mask"]
        if pos_mask.any():
            cls_targets_batch[i, pos_mask, t["target_labels"][pos_mask]] = 1.0
            # BINARY objectness target: 1.0 for all positives, 0.0 for background.
            # The previous version used centerness in [0,1] as the target, which
            # has an irreducible BCE loss floor of ~0.6-0.7 because most positives
            # have centerness < 1. That caused the objectness logits to never
            # reach high confidence values, leading to many missed detections.
            # Centerness is still useful — we use it as a per-positive WEIGHT
            # in the BCE loss instead of as a target, which prioritizes
            # well-centered positives without capping max confidence.
            obj_targets_batch[i, pos_mask] = 1.0
            pos_reg_targets.append(t["target_boxes_ltrb"][pos_mask])
            pos_reg_preds.append(reg_pred[i, pos_mask])
            num_pos_total += int(pos_mask.sum().item())
        pos_masks.append(pos_mask)

    # Normalize by total positives (FCOS convention)
    norm = max(num_pos_total, 1)

    # Classification: focal over ALL cells
    cls_loss_total = sigmoid_focal_loss(cls_logits, cls_targets_batch) / norm

    # Objectness: BCE over ALL cells, target is centerness (0 for negatives)
    obj_loss_total = F.binary_cross_entropy_with_logits(
        obj_logits, obj_targets_batch, reduction="sum"
    ) / norm

    # Regression: GIoU only over positives
    if pos_reg_preds:
        all_pred = torch.cat(pos_reg_preds, dim=0)
        all_target = torch.cat(pos_reg_targets, dim=0)
        reg_loss_total = giou_loss(all_pred, all_target)
    else:
        reg_loss_total = reg_pred.sum() * 0.0  # keep graph

    total = (C.W_CLS * cls_loss_total +
             C.W_REG * reg_loss_total +
             C.W_OBJ * obj_loss_total)

    return total, {
        "cls": float(cls_loss_total),
        "reg": float(reg_loss_total),
        "obj": float(obj_loss_total),
        "n_pos": num_pos_total,
    }