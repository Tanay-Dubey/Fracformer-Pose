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

        # ── 1. Translation error (mm) ────────────────────────────────────
        gt_trans = gt_T[b, :, :3, 3]                 # [21, 3]
        diff_mm  = (pred_trans[b] - gt_trans).norm(dim=-1) * scale  # [21,]
        trans_errors.append((diff_mm * vm.float()).sum().item() / n_v.item())

        # ── 2. Rotation error (deg) ──────────────────────────────────────
        R_pred   = rot6d_to_matrix(pred_rot6d[b])    # [21, 3, 3]
        R_gt     = gt_matrix_to_rotation(gt_T[b])    # [21, 3, 3]
        rot_err  = geodesic_error_deg(R_pred, R_gt)  # [21,]
        rot_errors.append((rot_err * vm.float()).sum().item() / n_v.item())

        # ── 3 & 4. CD and PA — need assembled point clouds ──────────────
        pts  = Fractures[b]                              # [2048, 3]
        # Build approximate global_frag_id per point.
        # 'Label' is frequency-sorted so slot doesn't match bone*7+local exactly.
        # The BoneLabel is correct; we use BoneLabel * 7 + Label as best estimate.
        lbls = (BoneLabel[b] * FRAGS_PER_BONE + Label[b]).clamp(max=20)   # [2048,]

        t_gt_b = gt_T[b, :, :3, 3]                     # [21, 3]
        # Build 6D cols from GT rotation (first two columns of R_gt)
        gt_r2cols = R_gt[:, :, :2].permute(0, 2, 1).reshape(21, 6)   # [21, 6]
        R_gt_full = rot6d_to_matrix(gt_r2cols)           # recompute cleanly

        pred_assembled = _assemble_points(pts, lbls, R_pred, pred_trans[b])
        gt_assembled   = _assemble_points(pts, lbls, R_gt_full, t_gt_b)

        cd_list.append(chamfer_distance_mm(pred_assembled, gt_assembled, scale))

        pa_list.append(part_accuracy_single(
            pts, lbls,
            R_pred, pred_trans[b],
            R_gt,   t_gt_b,
            vm, pa_threshold,
        ))

    return {
        'trans_mm': sum(trans_errors) / max(B, 1),
        'rot_deg':  sum(rot_errors)   / max(B, 1),
        'cd_mm':    sum(cd_list)      / max(B, 1),
        'pa':       sum(pa_list)      / max(B, 1),
    }
