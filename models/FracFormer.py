import torch
from torch import nn, einsum
from models.FAPE import DGCNN_FAPE
from timm.models.layers import DropPath, trunc_normal_
import argparse
import torch.nn.functional as F

def knn_indices(ref, query, k):
    ref_t = ref.transpose(0, 1).unsqueeze(0)   # (1, N_ref, 3)
    query_t = query.transpose(0, 1).unsqueeze(0) # (1, N_query, 3)
    dist = torch.cdist(query_t, ref_t) # (1, N_query, N_ref)
    _, idx = torch.topk(dist, k, dim=-1, largest=False, sorted=True) # (1, N_query, k)
    return idx[0].transpose(0, 1).contiguous() # (k, N_query)

def knn_point(nsample, xyz, new_xyz):
    """
    Input:
        nsample: max sample number in local region
        xyz: all points, [B, N, C]
        new_xyz: query points, [B, S, C]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=False)
    return group_idx
def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    src^T * dst = xn * xm + yn * ym + zn * zm;
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst
    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def get_knn_index(coor_q, coor_k=None):
    coor_k = coor_k if coor_k is not None else coor_q
    # coor: bs, 3, np
    batch_size, _, num_points = coor_q.size()
    num_points_k = coor_k.size(2)

    with torch.no_grad():
        #         _, idx = knn(coor_k, coor_q)  # bs k np
        idx = knn_point(8, coor_k.transpose(-1, -2).contiguous(), coor_q.transpose(-1, -2).contiguous())  # B G M
        idx = idx.transpose(-1, -2).contiguous()
        idx_base = torch.arange(0, batch_size, device=coor_q.device).view(-1, 1, 1) * num_points_k
        idx = idx + idx_base
        idx = idx.view(-1)

    return idx  # bs*k*np


def get_knn_index_inter(coor_q, coor_k=None):
    k = 8
    coor_k = coor_k if coor_k is not None else coor_q
    batch_size, _, num_points_q = coor_q.shape
    num_points_k = coor_k.shape[2]
    with torch.no_grad():
        # Assume labels_q and labels_k are the last five dimensions of coor_q and coor_k (5 for one-hot dimension)
        labels_q = coor_q[:, 3:, :]  # [B, 5, npoints_q]
        labels_k = coor_k[:, 3:, :]  # [B, 5, npoints_k]

        # Initialize feature matrices for same-label and different-label neighbors
        all_neighbors_indices = torch.full((batch_size, num_points_q, k), -1, dtype=torch.int64, device=coor_q.device)
        all_neighbors_indices_other = torch.full((batch_size, num_points_q, k), -1, dtype=torch.int64, device=coor_q.device)

        for b in range(batch_size):
            # Identify active labels (labels that have points)
            active_labels = torch.any(labels_q[b].bool(), dim=1)

            for label in torch.where(active_labels)[0]:  # Iterate over labels with points
                mask_q = labels_q[b, label, :].bool()
                mask_k = labels_k[b, label, :].bool()

                coor_q_label = coor_q[b, :3, mask_q]
                coor_k_label = coor_k[b, :3, mask_k]

                # KNN for same-label points
                if mask_k.sum() >= k:
                    idx_knn_same = knn_indices(coor_k_label, coor_q_label, k)
                else:
                    repeat_times = (k // coor_k_label.size(1)) + 1
                    idx_knn_same = torch.arange(coor_k_label.size(1), device=coor_k_label.device).repeat(repeat_times)[:k]
                    idx_knn_same = idx_knn_same.unsqueeze(1).repeat(1, coor_q_label.size(1))

                extracted_indices_same = torch.where(mask_k)[0][idx_knn_same]
                all_neighbors_indices[b, mask_q, :] = extracted_indices_same.permute(1, 0)

                # KNN for different-label points
                mask_k_other = ~mask_k & torch.any(labels_k[b].bool(), dim=0)  # Select different-label points
                coor_k_other = coor_k[b, :3, mask_k_other]

                if mask_k_other.sum() >= k:
                    idx_knn_other = knn_indices(coor_k_other, coor_q_label, k)
                else:
                    repeat_times = (k // coor_k_other.size(1)) + 1
                    idx_knn_other = torch.arange(coor_k_other.size(1), device=coor_k_other.device).repeat(repeat_times)[:k]
                    idx_knn_other = idx_knn_other.unsqueeze(1).repeat(1, coor_q_label.size(1))

                extracted_indices_other = torch.where(mask_k_other)[0][idx_knn_other]
                all_neighbors_indices_other[b, mask_q, :] = extracted_indices_other.permute(1, 0)

        # Flatten indices for compatibility with the output format of `get_knn_index`
        idx_same = all_neighbors_indices.view(batch_size, -1)  # Flatten to [B, np*k]
        idx_other = all_neighbors_indices_other.view(batch_size, -1)  # Flatten to [B, np*k]

        # Adjust index with batch offset
        idx_base = torch.arange(0, batch_size, device=coor_q.device).view(-1, 1) * num_points_k
        idx_same += idx_base
        idx_other += idx_base

        # Flatten to 1D tensor
        idx_same = idx_same.view(-1)
        idx_other = idx_other.view(-1)

    return idx_same, idx_other  # Both indices in flattened format for same and different labels

def get_graph_feature(x, knn_index, x_q=None):
    # x: bs, np, c, knn_index: bs*k*np
    k = 8
    batch_size, num_points, num_dims = x.size()
    num_query = x_q.size(1) if x_q is not None else num_points
    feature = x.view(batch_size * num_points, num_dims)[knn_index, :]
    feature = feature.view(batch_size, k, num_query, num_dims)
    x = x_q if x_q is not None else x
    x = x.view(batch_size, 1, num_query, num_dims).expand(-1, k, -1, -1)
    feature = torch.cat((feature - x, x), dim=-1)
    return feature  # b k np c

# rebuild head
class SimpleRebuildFCLayer(nn.Module):
    def __init__(self, input_dims, step, hidden_dim=512):
        super().__init__()
        self.input_dims = input_dims
        self.step = step
        self.layer = Mlp(self.input_dims, hidden_dim, self.step*3)

    def forward(self, rec_feature):
        '''
        Input BNC
        '''
        batch_size = rec_feature.size(0)
        g_feature = rec_feature.max(1)[0]
        token_feature = rec_feature

        patch_feature = torch.cat([
            g_feature.unsqueeze(1).expand(-1, token_feature.size(1), -1),
            token_feature
        ], dim=-1)
        rebuild_pc = self.layer(patch_feature).reshape(batch_size, -1, self.step, 3)
        assert rebuild_pc.size(1) == rec_feature.size(1)
        return rebuild_pc


# Basic module
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Support masking for Fragment Transformer
        if mask is not None:
            # mask shape: (B, max_frags)
            # attn shape: (B, num_heads, N_query, N_key)
            # We need to broadcast the mask
            # Assuming N_query is the number of fragments (M) and N_key is also the number of fragments (M)
            # We mask invalid fragment positions
            attn = attn.masked_fill(~mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class EncoderBlock(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.knn_map_intra = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.merge_map = nn.Linear(dim * 2, dim)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, knn_index_intra=None):
        # x = x + self.drop_path(self.attn(self.norm1(x)))
        norm_x = self.norm1(x)
        x_1 = self.attn(norm_x)
        if knn_index_intra is not None:
            knn_f_intra = get_graph_feature(norm_x, knn_index_intra)
            knn_f_intra = self.knn_map_intra(knn_f_intra)
            knn_f_intra = knn_f_intra.max(dim=1, keepdim=False)[0]

            x_1 = torch.cat([x_1, knn_f_intra], dim=-1)

            x_1 = self.merge_map(x_1)

        x = x + self.drop_path(x_1)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class FragmentBlock(nn.Module):
    """Self-attention block for Fragment-level reasoning (replaces the old Decoder)"""
    def __init__(self, dim, num_heads, mlp_ratio=4., drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        # Using the updated Attention that supports masks!
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=False, attn_drop=0., proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)

    def forward(self, x, valid_mask):
        norm_x = self.norm1(x)
        # Pass the mask into attention
        x_1 = self.attn(norm_x, mask=valid_mask)
        x = x + x_1
        x = x + self.mlp(self.norm2(x))
        return x

class PoseHead(nn.Module):
    """Predicts 3D translation + 6D rotation per fragment"""
    def __init__(self, in_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 9)  # 3 (translation) + 6 (rotation)
        )
    def forward(self, x):
        return self.mlp(x)



# models Arc
class Fracformer(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        # params
        self.trans_dim = config.trans_dim
        self.knn_layer = config.knn_layer
        self.num_pred = config.num_pred
        self.num_query = config.num_query
        self.num_points = config.num_points
        self.num_features = self.embed_dim = config.trans_dim
        self.num_frag_classes = config.num_frag_classes   # fragment one-hot dims (e.g. 7)
        self.bone_id_dim = config.bone_id_dim             # bone one-hot dims (3 for SA/LI/RI)
        self.One_hot_dim = self.num_frag_classes + self.bone_id_dim  # total label dims
        self.in_chans = 3
        self.depth = [6,8]

        self.step = 2
        self.fold_step = int(pow(self.num_pred // self.num_query, 0.5) + 0.5)
        
        # Use ALL labels + bone_id as in_channels
        total_in_channels = self.in_chans + self.One_hot_dim
        # Dynamic FAPE downsampling
        if self.num_points > 2048:
            num_center = [self.num_query * 4, self.num_query * 2, self.num_query]
        else:
            num_center = [self.num_query * 2, self.num_query]
            
        self.FAPE = DGCNN_FAPE(
            num_center=num_center,
            in_channels=total_in_channels,
            num_frag_classes=self.num_frag_classes
        )
        
        # Embeding
        self.pos_embed = nn.Sequential(
            nn.Conv1d(self.in_chans+self.One_hot_dim, 128, 1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(128, self.embed_dim, 1)
        )
        self.input_proj = nn.Sequential(
            nn.Conv1d(128, self.embed_dim, 1),
            nn.BatchNorm1d(self.embed_dim),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(self.embed_dim, self.embed_dim, 1)
        )

        # Transformer encoder
        self.encoder = nn.ModuleList([
            EncoderBlock(dim=self.embed_dim, num_heads=6, mlp_ratio=2., qkv_bias=False, qk_scale=None,drop=0.2, attn_drop=0.2)
            for i in range(self.depth[0])])

        self.increase_dim_e = nn.Sequential(
            nn.Conv1d(self.embed_dim, 1024, 1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(1024, 1024, 1)
        )

        self.apply(self._init_weights)

        # Fragment Transformer (e.g., 4 layers)
        self.frag_transformer = nn.ModuleList([
            FragmentBlock(dim=self.embed_dim, num_heads=6, mlp_ratio=2., drop=0.2)
            for _ in range(4) 
        ])
        
        # Pose Regression Head
        self.pose_head = PoseHead(in_dim=self.embed_dim)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            nn.init.xavier_normal_(m.weight.data, gain=1)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight.data, 1)
            nn.init.constant_(m.bias.data, 0)


    def pool_by_fragment(self, x, global_frag_id, max_frags):
        """
        x: [B, 256, 384] - Center point features
        global_frag_id: [B, 256] - The integer ID (0 to 20) of each point
        """
        B, N, C = x.shape
        pooled = torch.zeros((B, max_frags, C), device=x.device, dtype=x.dtype)
        valid_mask = torch.zeros((B, max_frags), dtype=torch.bool, device=x.device)
        
        for b in range(B):
            # Find which fragments actually exist in this sample
            unique_frags = torch.unique(global_frag_id[b])
            for frag in unique_frags:
                # Find all points belonging to this fragment
                mask = (global_frag_id[b] == frag)
                # Max-pool those points' features
                pooled[b, frag, :] = x[b, mask].max(dim=0)[0]
                # Mark this slot as a valid fragment
                valid_mask[b, frag] = True
                
        return pooled, valid_mask
    

    def forward(self, xyz_label):

        # FAPE
        coor, f, fps_idx = self.FAPE(xyz_label.transpose(1, 2).contiguous())

        # Label-embeding
        pos = self.pos_embed(coor).transpose(1, 2)  # label embed
        x = self.input_proj(f).transpose(1, 2)

        # Geometry-aware transformer encoder
        knn_index = get_knn_index(coor)
        for i, blk in enumerate(self.encoder):
            if i < self.knn_layer:
                x = blk(x + pos, knn_index)  # B N C
            else:
                x = blk(x + pos)

        # 2. Extract Global Fragment IDs from the labels
        # coor[:, 3:10] is fragment one-hot, coor[:, 10:13] is bone one-hot
        frag_one_hot = coor[:, 3 : 3 + self.num_frag_classes, :].transpose(1, 2) # [B, 256, 7]
        bone_one_hot = coor[:, 3 + self.num_frag_classes : 3 + self.One_hot_dim, :].transpose(1, 2) # [B, 256, 3]
        
        frag_id = torch.argmax(frag_one_hot, dim=-1) # [B, 256] (0 to 6)
        bone_id = torch.argmax(bone_one_hot, dim=-1) # [B, 256] (0 to 2)
        
        # Combine them into a unique ID from 0 to 20
        global_frag_id = bone_id * self.num_frag_classes + frag_id # [B, 256]
        max_frags = self.bone_id_dim * self.num_frag_classes # 3 * 7 = 21
        # 3. Fragment Pooling (Points -> Fragments)
        # frag_tokens: [B, 21, 384], valid_mask: [B, 21]
        frag_tokens, valid_mask = self.pool_by_fragment(x, global_frag_id, max_frags)
        # 4. Fragment-Level Transformer Reasoning
        for blk in self.frag_transformer:
            frag_tokens = blk(frag_tokens, valid_mask) # [B, 21, 384]
        # 5. Predict Poses
        pose = self.pose_head(frag_tokens) # [B, 21, 9]
        # Zero out the predictions for padding fragments
        pose = pose * valid_mask.unsqueeze(-1).float()
        trans = pose[:, :, :3]
        rot_6d = pose[:, :, 3:]
        
        # Return valid_mask so your Loss Function knows which predictions to ignore!
        return trans, rot_6d, valid_mask

        


class PoseLoss(nn.Module):
    """Coordinate-space MSE loss — same approach as the Pengwin baseline.

    Instead of penalising rotation angles and translation vectors directly,
    we apply the predicted pose to each input point and measure the mean
    squared distance between the predicted assembled cloud and the GT
    assembled cloud. This loss is:
      - Naturally bounded by the point cloud's spatial extent (~0.0-0.1)
      - Scale-invariant (works in any normalised space)
      - A single unified number (no w_trans / w_rot weighting needed)
    """

    @staticmethod
    def _rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
        """Gram-Schmidt: (..., 6) -> (..., 3, 3)"""
        a1 = rot6d[..., :3]
        a2 = rot6d[..., 3:]
        b1 = F.normalize(a1, dim=-1)
        b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack([b1, b2, b3], dim=-1)   # (..., 3, 3)

    def forward(
        self,
        pred_trans:    torch.Tensor,   # [B, 21, 3]
        pred_rot6d:    torch.Tensor,   # [B, 21, 6]
        valid_mask:    torch.Tensor,   # [B, 21] bool  (from model)
        gt_T:          torch.Tensor,   # [B, 21, 4, 4] (normalised-space GT)
        gt_valid:      torch.Tensor,   # [B, 21] bool  (from dataloader)
        points:        torch.Tensor,   # [B, N, 3]     raw fractured input
        global_labels: torch.Tensor,   # [B, N]        per-point global frag id (0-20)
    ) -> tuple:
        """Returns (loss, loss, loss) — 3-value tuple kept for Train.py compatibility."""
        B, N, _ = points.shape

        R_pred = self._rot6d_to_matrix(pred_rot6d)   # [B, 21, 3, 3]
        R_gt   = gt_T[..., :3, :3]                    # [B, 21, 3, 3]
        t_pred = pred_trans                            # [B, 21, 3]
        t_gt   = gt_T[..., :3, 3]                     # [B, 21, 3]

        # Per-point validity mask
        valid_both = valid_mask & gt_valid             # [B, 21]

        # Vectorised gather: look up each point's fragment R and t
        lbl  = global_labels.clamp(0, 20)             # [B, N]
        bidx = torch.arange(B, device=lbl.device).unsqueeze(1).expand(B, N)

        R_pp = R_pred[bidx, lbl]                      # [B, N, 3, 3]
        t_pp = t_pred[bidx, lbl]                      # [B, N, 3]
        R_gp = R_gt[bidx, lbl]                        # [B, N, 3, 3]
        t_gp = t_gt[bidx, lbl]                        # [B, N, 3]

        # Apply transforms:  p_new = R @ p + t
        pred_assembled = (R_pp @ points.unsqueeze(-1)).squeeze(-1) + t_pp
        gt_assembled   = (R_gp @ points.unsqueeze(-1)).squeeze(-1) + t_gp

        # Mask out invalid fragment points
        pt_valid = valid_both[bidx, lbl].float()      # [B, N]
        n_valid  = pt_valid.sum().clamp(min=1)

        sq_err = ((pred_assembled - gt_assembled) ** 2).sum(dim=-1)  # [B, N]
        loss   = (sq_err * pt_valid).sum() / n_valid

        return loss, loss, loss

"""
#=============================================
Model Config
#=============================================
"""
def parse_arg(argv=None):
    parser = argparse.ArgumentParser('FracFormer')

    # Embed
    parser.add_argument('--num_points', default=2048, type=int, help='num of input points before FAPE')
    parser.add_argument('--num_pred', default=4096, type=int, help='num of output points')
    parser.add_argument('--num_query', default=256, type=int, help='num of FAPE center points / Transformer tokens')
    parser.add_argument('--knn_layer', default=1, type=int, help='how many Transformer layers use kNN attention')
    parser.add_argument('--trans_dim', default=384, type=int, help='Transformer embedding dimension')
    parser.add_argument('--embed_dim', default=768, type=int, help='intermediate embed dim')

    # Label dimensions
    # num_frag_classes: how many fragment one-hot slots (default 7 for up to 6 fragments)
    parser.add_argument('--num_frag_classes', default=7, type=int,
                        help='number of fragment ID one-hot dimensions')
    # bone_id_dim: 0 = single bone (no bone tag), 3 = SA/LI/RI pelvis
    parser.add_argument('--bone_id_dim', default=3, type=int,
                        help='number of bone-type one-hot dimensions (0 for single-bone, 3 for pelvis)')

    # Decoder
    args = parser.parse_args(argv)
    return args
