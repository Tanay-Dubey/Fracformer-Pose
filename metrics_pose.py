"""
metrics_pose.py
---------------
Evaluation metrics for the FracFormer pose-regression model.

All inputs are in normalized unit-sphere space (the space the model operates in).
World-mm metrics (Trans, TRE, CD) are computed by multiplying back by norm_scale.

Metric summary
--------------
1. Translation Error (mm)  -- per-fragment, averaged over valid fragments
2. Rotation Error (deg)    -- geodesic angle between R_pred and R_gt
3. CD_raw (mm)             -- symmetric Chamfer distance on assembled point clouds
4. PA (fraction)           -- fraction of fragments with per-frag CD_sum < 0.05
"""

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Rotation utilities
# ---------------------------------------------------------------------------

def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation to 3x3 rotation matrix (Gram-Schmidt).

    Args:
        rot6d: (..., 6)
    Returns:
        R: (..., 3, 3)
    """
    a1 = rot6d[..., :3]
    a2 = rot6d[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)   # (..., 3, 3)


def gt_matrix_to_rotation(gt_T: torch.Tensor) -> torch.Tensor:
    """Extract 3x3 rotation from a batch of 4x4 pose matrices."""
    return gt_T[..., :3, :3]


def geodesic_error_deg(R_pred: torch.Tensor, R_gt: torch.Tensor) -> torch.Tensor:
    """Geodesic rotation error in degrees.

    Args:
        R_pred: (..., 3, 3)
        R_gt:   (..., 3, 3)
    Returns:
        angle_deg: (...,)
    """
    R_rel = torch.matmul(R_pred, R_gt.transpose(-1, -2))
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_angle = torch.clamp((trace - 1.0) / 2.0, -1.0 + 1e-6, 1.0 - 1e-6)
    return torch.rad2deg(torch.acos(cos_angle))


# ---------------------------------------------------------------------------
# Point-level helpers
# ---------------------------------------------------------------------------

def _assemble_points(
    pts: torch.Tensor,       # [N, 3]
    lbls: torch.Tensor,      # [N,]  global_frag_id (0-20)
    R_all: torch.Tensor,     # [21, 3, 3]
    t_all: torch.Tensor,     # [21, 3]
) -> torch.Tensor:
    """Apply per-fragment rigid transform to every point."""
    assembled = torch.zeros_like(pts)
    for gid in torch.unique(lbls):
        mask = lbls == gid
        assembled[mask] = (pts[mask] @ R_all[gid].T) + t_all[gid]
    return assembled


def chamfer_distance_mm(
    pts_pred: torch.Tensor,   # [N, 3]  normalized
    pts_gt:   torch.Tensor,   # [N, 3]  normalized
    scale: float,
) -> float:
    """Symmetric Euclidean Chamfer distance in world mm."""
    dist_mat = torch.cdist(pts_pred.float(), pts_gt.float())  # [N, N]
    cd_fwd   = dist_mat.min(dim=1)[0].mean()
    cd_bwd   = dist_mat.min(dim=0)[0].mean()
    return ((cd_fwd + cd_bwd) * scale).item()


def part_accuracy_single(
    pts: torch.Tensor,        # [N, 3]  normalized
    lbls: torch.Tensor,       # [N,]    global_frag_id
    R_pred: torch.Tensor,     # [21, 3, 3]
    t_pred: torch.Tensor,     # [21, 3]
    R_gt:   torch.Tensor,     # [21, 3, 3]
    t_gt:   torch.Tensor,     # [21, 3]
    valid_mask: torch.Tensor, # [21,] bool
    pa_threshold: float = 0.05,
) -> float:
    """Fraction of valid fragments with per-fragment CD_sum < pa_threshold."""
    n_correct = 0
    n_valid   = 0
    for gid in torch.unique(lbls):
        gid = gid.item()
        if gid >= 21 or not valid_mask[gid]:
            continue
        mask     = lbls == gid
        pts_frag = pts[mask]
        pred_pts = (pts_frag @ R_pred[gid].T) + t_pred[gid]
        gt_pts   = (pts_frag @ R_gt[gid].T)   + t_gt[gid]
        dist_mat = torch.cdist(pred_pts.float(), gt_pts.float())
        cd_sum   = (dist_mat.min(dim=1)[0].sum() + dist_mat.min(dim=0)[0].sum()).item()
        n_valid += 1
        if cd_sum < pa_threshold:
            n_correct += 1
    return n_correct / max(n_valid, 1)


# ---------------------------------------------------------------------------
# Batch metrics wrapper — called from Train.py
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_pose_metrics(
    pred_trans: torch.Tensor,        # [B, 21, 3]
    pred_rot6d: torch.Tensor,        # [B, 21, 6]
    model_valid_mask: torch.Tensor,  # [B, 21] bool  from model
    batch: dict,
    device: torch.device,
    pa_threshold: float = 0.05,
) -> dict:
    """Compute all metrics for a validation batch. Returns per-batch averages.

    Predictions are re-expressed relative to the anchor fragment (slot 0)
    before computing any errors, matching the Pengwin Challenge convention.

    Returns dict with keys:
        trans_mm, rot_deg, cd_mm, pa
    """
    gt_T       = batch['gt_transforms'].to(device)   # [B, 21, 4, 4]
    gt_valid   = batch['gt_valid_mask'].to(device)   # [B, 21]  bool
    norm_scale = batch['norm_scale'].to(device)      # [B,]
    Fractures  = batch['Fractures'].to(device)       # [B, 2048, 3]
    Label      = batch['Label'].to(device)           # [B, 2048]  freq-sorted 0-based
    BoneLabel  = batch['BoneLabel'].to(device)       # [B, 2048]

    FRAGS_PER_BONE = 7
    # Use intersection of model prediction mask and GT mask
    valid_mask = model_valid_mask & gt_valid          # [B, 21]

    B = pred_trans.shape[0]
    trans_errors, rot_errors, cd_list, pa_list = [], [], [], []

    for b in range(B):
        scale  = norm_scale[b].item()
        vm     = valid_mask[b]                        # [21,] bool
        n_v    = vm.float().sum().clamp(min=1)

        # ── Decode raw predicted rotation matrices ────────────────────────
        R_pred = rot6d_to_matrix(pred_rot6d[b])       # [21, 3, 3]
        t_pred = pred_trans[b]                        # [21, 3]

        # ── Anchor-frame alignment (Pengwin Challenge convention) ─────────
        # The GT anchor (slot 0) is already identity by construction in
        # FracturePose (fixed_frag_id=0). We re-express all predictions
        # relative to the predicted anchor to cancel any global rigid drift.
        #   T_anchor_inv = [R_a^T | -R_a^T @ t_a]
        #   T_rel_i = T_anchor_inv @ T_pred_i
        R_anchor = R_pred[0]                          # [3, 3]
        t_anchor = t_pred[0]                          # [3,]
        R_anchor_inv = R_anchor.T                     # [3, 3]
        t_anchor_inv = -(R_anchor_inv @ t_anchor)     # [3,]

        # Re-express all 21 slots in the anchor frame
        # R_rel = R_anchor_inv @ R_pred_i
        # t_rel = R_anchor_inv @ t_pred_i + t_anchor_inv
        R_pred_rel = R_anchor_inv.unsqueeze(0) @ R_pred        # [21, 3, 3]
        t_pred_rel = (R_anchor_inv.unsqueeze(0) @
                      t_pred.unsqueeze(-1)).squeeze(-1) + t_anchor_inv  # [21, 3]

        # ── GT rotation and translation (anchor already = identity in GT) ─
        R_gt   = gt_matrix_to_rotation(gt_T[b])      # [21, 3, 3]
        gt_trans = gt_T[b, :, :3, 3]                 # [21, 3]

        # ── 1. Translation error (mm) ────────────────────────────────────
        diff_mm = (t_pred_rel - gt_trans).norm(dim=-1) * scale   # [21,]
        trans_errors.append((diff_mm * vm.float()).sum().item() / n_v.item())

        # ── 2. Rotation error (deg) ──────────────────────────────────────
        rot_err = geodesic_error_deg(R_pred_rel, R_gt)           # [21,]
        rot_errors.append((rot_err * vm.float()).sum().item() / n_v.item())

        # ── 3 & 4. CD and PA — need assembled point clouds ───────────────
        pts  = Fractures[b]                              # [2048, 3]
        lbls = (BoneLabel[b] * FRAGS_PER_BONE + Label[b]).clamp(max=20)  # [2048,]

        # Recompute clean GT rotation for assembly
        gt_r2cols = R_gt[:, :, :2].permute(0, 2, 1).reshape(21, 6)
        R_gt_full = rot6d_to_matrix(gt_r2cols)

        pred_assembled = _assemble_points(pts, lbls, R_pred_rel, t_pred_rel)
        gt_assembled   = _assemble_points(pts, lbls, R_gt_full,  gt_trans)

        cd_list.append(chamfer_distance_mm(pred_assembled, gt_assembled, scale))

        pa_list.append(part_accuracy_single(
            pts, lbls,
            R_pred_rel, t_pred_rel,
            R_gt,       gt_trans,
            vm, pa_threshold,
        ))

    return {
        'trans_mm': sum(trans_errors) / max(B, 1),
        'rot_deg':  sum(rot_errors)   / max(B, 1),
        'cd_mm':    sum(cd_list)      / max(B, 1),
        'pa':       sum(pa_list)      / max(B, 1),
    }
