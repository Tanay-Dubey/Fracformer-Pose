"""
FAPE.py — Fragment-Aware Point Encoder (revised)
=================================================

Architecture per downsampling layer
------------------------------------
  1. (Optional) FPS — get M centroid indices from N points
  2. KNN  — for each centroid, find K=16 label-aware nearest neighbours
             searching the *dense* (pre-downsampled) source cloud
  3. Graph feature — concatenate [f_j - f_i, f_i] for every neighbour
  4. Linear projection — map edge feature dim → hidden_dim
  5. Local Self-Attention — 16 neighbours attend to each other
                            within each patch  (B*M × K × C)
  6. Max Pool — collapse K neighbours → 1 feature per centroid

Residual connection: new_f = old_f + MaxPool(Attention(Neighbours))
ensures the centroid retains its own identity.
"""

import torch
from torch import nn
import torch.nn.functional as F
import pytorch3d_pointnet2_utils as pointnet2_utils


# ─────────────────────────────────────────────────────────────────────────────
# FPS helpers (unchanged from original)
# ─────────────────────────────────────────────────────────────────────────────

def fps_label(pc_label, feat, num, num_frag_classes=7):
    """Fragment-proportional FPS — samples `num` points while respecting
    fragment label distribution."""
    encoded_label = pc_label[:, :, 3:3 + num_frag_classes]
    label_counts  = encoded_label.sum(dim=1)
    label_ratio   = label_counts.float() / label_counts.sum(dim=1, keepdim=True).clamp(min=1)
    initial_sample_counts = torch.ceil(label_ratio * num).int()

    difference = initial_sample_counts.sum(dim=1) - num
    reduction  = torch.min(difference, initial_sample_counts[:, 0] - 1)
    initial_sample_counts[:, 0] -= reduction

    batch_size, _, _ = pc_label.shape
    all_fps_indices  = []
    pc_label_feat    = torch.cat((pc_label, feat.permute(0, 2, 1)), dim=2)
    num_classes      = encoded_label.shape[2]

    for i in range(batch_size):
        fps_indices_per_batch = []
        for label in range(num_classes):
            mask        = encoded_label[i, :, label].bool()
            current_pc  = pc_label_feat[i, mask]
            num_samples = initial_sample_counts[i, label].item()
            if num_samples > 0 and current_pc.shape[0] > 0:
                fps_idx = pointnet2_utils.furthest_point_sample(
                    current_pc[:, :3].unsqueeze(0).contiguous(), num_samples
                )
                extracted_indices = torch.where(mask)[0][fps_idx]
                fps_indices_per_batch.append(extracted_indices.squeeze(0))
        if fps_indices_per_batch:
            all_fps_indices.append(torch.cat(fps_indices_per_batch, dim=0))

    final_fps_indices = torch.stack(all_fps_indices).to(torch.int32)
    final_sampled_pc  = pointnet2_utils.gather_operation(
        pc_label_feat.transpose(1, 2).contiguous(), final_fps_indices
    ).transpose(1, 2).contiguous()
    return final_sampled_pc.transpose(1, 2).contiguous(), final_fps_indices


# ─────────────────────────────────────────────────────────────────────────────
# Local Self-Attention block (operates on K neighbours per centroid)
# ─────────────────────────────────────────────────────────────────────────────

class LocalSelfAttention(nn.Module):
    """Self-attention applied within each local neighbourhood patch.

    Input  : [B, C_in, M, K]   (B=batch, M=num centroids, K=16 neighbours)
    Output : [B, C_out, M]      after max-pool over K
    """

    def __init__(self, in_channels: int, out_channels: int,
                 num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        assert out_channels % num_heads == 0, \
            f"out_channels ({out_channels}) must be divisible by num_heads ({num_heads})"
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.num_heads    = num_heads
        self.head_dim     = out_channels // num_heads

        # Project edge features to attention space
        self.proj_in = nn.Linear(in_channels, out_channels, bias=False)

        # Q / K / V projections (shared across all patches via Linear on last dim)
        self.q_proj = nn.Linear(out_channels, out_channels, bias=False)
        self.k_proj = nn.Linear(out_channels, out_channels, bias=False)
        self.v_proj = nn.Linear(out_channels, out_channels, bias=False)

        self.out_proj = nn.Linear(out_channels, out_channels, bias=False)
        self.norm     = nn.LayerNorm(out_channels)
        self.dropout  = nn.Dropout(dropout)
        self.scale    = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C_in, M, K]
        returns: [B, C_out, M]
        """
        B, C, M, K = x.shape

        # Reshape to (B*M, K, C_in) so each patch is a sequence of length K
        x = x.permute(0, 2, 3, 1).reshape(B * M, K, C)   # [B*M, K, C_in]

        # Project input features
        x = self.proj_in(x)                                # [B*M, K, C_out]

        # QKV
        Q = self.q_proj(x)   # [B*M, K, C_out]
        Kp = self.k_proj(x)
        V = self.v_proj(x)

        # Multi-head reshape
        def split_heads(t):
            return t.view(B * M, K, self.num_heads, self.head_dim).transpose(1, 2)
            # → [B*M, num_heads, K, head_dim]

        Q, Kp, V = split_heads(Q), split_heads(Kp), split_heads(V)

        # Scaled dot-product attention  [B*M, num_heads, K, K]
        attn = torch.matmul(Q, Kp.transpose(-1, -2)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Weighted sum of values
        out = torch.matmul(attn, V)                        # [B*M, num_heads, K, head_dim]
        out = out.transpose(1, 2).contiguous().view(B * M, K, self.out_channels)

        # Output projection + residual + norm
        out = self.out_proj(out)                           # [B*M, K, C_out]
        out = self.norm(out + x)                           # residual keeps centroid identity

        # Reshape back to [B, C_out, M, K]
        out = out.view(B, M, K, self.out_channels).permute(0, 3, 1, 2)

        # Max Pool over K neighbours → [B, C_out, M]
        out = out.max(dim=-1)[0]
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Label-aware KNN (unchanged logic, slightly refactored)
# ─────────────────────────────────────────────────────────────────────────────

def label_aware_knn_features(
    coor_q: torch.Tensor,   # [B, C_coor, M]  query centroids (with label channels)
    feat_q: torch.Tensor,   # [B, C_feat, M]  features at centroids
    coor_k: torch.Tensor,   # [B, C_coor, N]  source cloud (with label channels)
    feat_k: torch.Tensor,   # [B, C_feat, N]  features at source points
    k: int = 16,
) -> tuple:
    """Compute label-aware KNN edge features [f_j - f_i, f_i] for M centroids.

    Only neighbours that share the same fragment label are considered valid.

    Returns
    -------
    edge_feat : [B, 2*C_feat, M, k]
    idx_knn   : [B, M, k]
    """
    B, C_feat, M = feat_q.shape
    _, _,      N = feat_k.shape

    # ── Spatial distances ────────────────────────────────────────────────────
    dist = torch.cdist(
        coor_q[:, :3, :].transpose(1, 2),   # [B, M, 3]
        coor_k[:, :3, :].transpose(1, 2),   # [B, N, 3]
    )                                        # [B, M, N]

    # ── Label mask (fragment + bone channels) ────────────────────────────────
    labels_q = coor_q[:, 3:, :].transpose(1, 2)   # [B, M, L]
    labels_k = coor_k[:, 3:, :].transpose(1, 2)   # [B, N, L]
    inner    = torch.bmm(labels_q, labels_k.transpose(1, 2))  # [B, M, N]
    valid    = inner > 1.5

    dist.masked_fill_(~valid, 1e10)

    # ── Top-k ────────────────────────────────────────────────────────────────
    dist_topk, idx_knn = torch.topk(dist, k, dim=-1, largest=False, sorted=True)
    first_valid = torch.argmax(valid.int(), dim=-1, keepdim=True)   # [B, M, 1]
    invalid     = dist_topk >= 1e9
    idx_knn     = torch.where(invalid, first_valid.expand_as(idx_knn), idx_knn)

    # ── Gather neighbour features ─────────────────────────────────────────────
    idx_flat = idx_knn.view(B, -1)                           # [B, M*k]
    idx_flat = idx_flat.unsqueeze(1).expand(-1, C_feat, -1)  # [B, C_feat, M*k]
    feat_nbr = torch.gather(feat_k, 2, idx_flat).view(B, C_feat, M, k)

    feat_q_exp = feat_q.unsqueeze(3).expand(-1, -1, -1, k)
    edge_feat  = torch.cat([feat_nbr - feat_q_exp, feat_q_exp], dim=1)  # [B, 2C, M, k]

    return edge_feat, idx_knn


# ─────────────────────────────────────────────────────────────────────────────
# Main encoder
# ─────────────────────────────────────────────────────────────────────────────

class DGCNN_FAPE(nn.Module):
    """Fragment-Aware Point Encoder with FPS-first + Local Self-Attention.

    Pipeline per stage
    ------------------
    [FPS (optional)] → KNN (queries dense cloud) → Linear projection
                     → LocalSelfAttention → MaxPool → residual add
    """

    def __init__(self, num_center, in_channels=13, num_frag_classes=7,
                 num_heads: int = 4, dropout: float = 0.0):
        """
        Args:
            num_center      : list of downsampling targets, e.g. [512, 256] or [2048, 512, 256]
            in_channels     : total input channels (XYZ + frag_onehot + bone_onehot)
            num_frag_classes: number of fragment one-hot dims (NOT counting bone_id)
            num_heads       : attention heads in LocalSelfAttention
            dropout         : attention dropout probability
        """
        super().__init__()
        self.num_center      = num_center
        self.in_channels     = in_channels
        self.num_frag_classes = num_frag_classes
        self.K               = 16

        # Input projection (same role as original input_trans)
        self.input_trans = nn.Conv1d(in_channels, in_channels, 1)

        # ── Optional extra stage (4096 → 2048) ───────────────────────────────
        if len(num_center) == 3:
            self.attn_extra = LocalSelfAttention(
                in_channels * 2, in_channels, num_heads=1, dropout=dropout
            )

        # ── Stage 1: N → num_center[-2]  (e.g. 2048 → 512) ──────────────────
        # edge feature dim = 2 * in_channels  (from get_graph_feature)
        self.attn1 = LocalSelfAttention(in_channels * 2, 64, num_heads, dropout)

        # ── Stage 2: num_center[-2] → num_center[-1]  (e.g. 512 → 256) ──────
        # KNN queries dense 512-pt cloud for each of 256 centroids
        # edge feature dim = 2 * 64 = 128
        self.attn2 = LocalSelfAttention(128, 128, num_heads, dropout)

        self.num_features = 128

    # ── Static helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _gather_coor(coor, fps_idx):
        """Gather coordinate+label tensor at FPS indices.
        coor    : [B, C, N]
        fps_idx : [B, M]  int32
        returns : [B, C, M]
        """
        return pointnet2_utils.gather_operation(
            coor.contiguous(), fps_idx
        )

    def _fps_downsample(self, coor, feat, num_group):
        """Fragment-proportional FPS.
        Returns new_coor [B,C,M], new_feat [B,F,M], fps_idx [B,M]
        """
        B, C, N = coor.shape
        xyz = coor.transpose(1, 2).contiguous()          # [B, N, C]
        new_combined, fps_idx = fps_label(xyz, feat, num_group, self.num_frag_classes)
        new_coor = new_combined[:, :C]                   # [B, C, M]
        new_feat = new_combined[:, C:]                   # [B, F, M]
        return new_coor, new_feat, fps_idx

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x):
        """
        x : [B, in_channels, N]

        Returns
        -------
        coor : [B, in_channels, num_center[-1]]   coordinate+label of final tokens
        f    : [B, 128, num_center[-1]]            token features
        fps_indices : tuple of FPS index tensors (for chaining in Train.py)
        """
        nfc  = self.num_frag_classes
        K    = self.K
        coor = x                                         # [B, C, N]
        f    = self.input_trans(x)                       # [B, C, N]

        # ── Optional extra stage (4096 → 2048) ───────────────────────────────
        if len(self.num_center) == 3:
            coor_dense_extra = coor                              # save dense 4096 source
            f_dense_extra    = f
            coor, f, fps_idx_extra = self._fps_downsample(coor, f, self.num_center[0])

            # KNN: 2048 centroids search the dense 4096 cloud
            edge, _ = label_aware_knn_features(coor, f, coor_dense_extra, f_dense_extra, K)
            f_att   = self.attn_extra(edge)                      # [B, in_channels, 2048]
            f = f_att                                            # output has dim in_channels

        # ── Stage 1: FPS (N → M1), then KNN + Attention ───────────────────────
        coor_dense1 = coor                               # save dense source
        f_dense1    = f
        coor, f, fps_idx_1 = self._fps_downsample(coor, f, self.num_center[-2])

        # KNN: M1 centroids search the dense N cloud
        edge, _ = label_aware_knn_features(coor, f, coor_dense1, f_dense1, K)
        f_att   = self.attn1(edge)                       # [B, 64, M1]
        f = f_att                                        # stage-1 output has dim 64

        # ── Stage 2: FPS (M1 → M2), KNN searches M1 cloud ────────────────────
        coor_dense2 = coor                               # dense M1 source
        f_dense2    = f
        coor, f, fps_idx_2 = self._fps_downsample(coor, f, self.num_center[-1])

        # KNN: M2 centroids search the M1 cloud
        edge, _ = label_aware_knn_features(coor, f, coor_dense2, f_dense2, K)
        f_att   = self.attn2(edge)                       # [B, 128, M2]
        f = f_att                                        # final output has dim 128

        if len(self.num_center) == 3:
            return coor, f, (fps_idx_extra, fps_idx_1, fps_idx_2)
        else:
            return coor, f, (fps_idx_1, fps_idx_2)
