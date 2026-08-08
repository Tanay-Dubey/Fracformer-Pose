import torch
from torch import nn
import pytorch3d_pointnet2_utils as pointnet2_utils

def knn_indices(ref, query, k):
    ref_t = ref.transpose(0, 1).unsqueeze(0)   # (1, N_ref, 3)
    query_t = query.transpose(0, 1).unsqueeze(0) # (1, N_query, 3)
    dist = torch.cdist(query_t, ref_t) # (1, N_query, N_ref)
    _, idx = torch.topk(dist, k, dim=-1, largest=False, sorted=True) # (1, N_query, k)
    return idx[0].transpose(0, 1).contiguous() # (k, N_query)

def fps_label(pc_label, feat, num, num_frag_classes=7):
    # calculate label ratio — only use fragment labels, NOT bone_id channels
    encoded_label = pc_label[:, :, 3:3+num_frag_classes]
    label_counts = encoded_label.sum(dim=1)
    label_ratio = label_counts.float() / label_counts.sum(dim=1, keepdim=True)
    initial_sample_counts = torch.ceil(label_ratio * num).int()

    difference = initial_sample_counts.sum(dim=1) - num
    reduction = torch.min(difference, initial_sample_counts[:, 0] - 1)
    initial_sample_counts[:, 0] -= reduction

    # fps
    batch_size, num_points, _ = pc_label.shape
    #all_fps_points = []
    all_fps_indices = []
    pc_label = torch.cat((pc_label,feat.permute(0,2,1)), 2)
    num_classes = encoded_label.shape[2]

    for i in range(batch_size):
        fps_indices_per_batch = []
        for label in range(num_classes):
            mask = encoded_label[i, :, label].bool()
            current_pc_label = pc_label[i, mask]

            num_samples = initial_sample_counts[i, label].item()
            if num_samples > 0 and current_pc_label.shape[0] > 0:
                fps_idx = pointnet2_utils.furthest_point_sample(current_pc_label[:,:3].unsqueeze(0).contiguous(), num_samples)
                extracted_indices = torch.where(mask)[0][fps_idx]
                fps_indices_per_batch.append(extracted_indices.squeeze(0))

        if fps_indices_per_batch:
            all_fps_indices.append(torch.cat(fps_indices_per_batch, dim=0))

    #final_sampled_pc = torch.stack(all_fps_points)
    final_fps_indices = torch.stack(all_fps_indices).to(torch.int32)
    final_sampled_pc = pointnet2_utils.gather_operation(pc_label.transpose(1, 2).contiguous(),
                                                        final_fps_indices).transpose(1, 2).contiguous()
    return final_sampled_pc.transpose(1, 2).contiguous(),final_fps_indices

def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    src^T * dst = xn * xm + yn * ym + zn * zm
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

class DGCNN_FAPE(nn.Module):
    def __init__(self, num_center, in_channels=13, num_frag_classes=7):
        """
        Args:
            num_center: [coarse_centers, fine_centers] for the two FPS stages.
            in_channels: total input channels = 3 (XYZ) + frag_onehot + bone_onehot.
                         Default 10 = 3 + 7 (single-bone, no bone_id).
                         For 3-bone pelvis with bone_id: 3 + 7 + 3 = 13.
            num_frag_classes: number of fragment one-hot dimensions (NOT counting bone_id).
                              Used to correctly slice fragment labels for FPS and kNN masking.
                              Default 7.
        """
        self.num_center = num_center
        self.in_channels = in_channels
        self.num_frag_classes = num_frag_classes
        super().__init__()
        '''
        K has to be 16
        '''
        # input_trans projects raw input features; size must match in_channels
        self.input_trans = nn.Conv1d(in_channels, in_channels, 1)

        # Extra layer for when num_points > 2048 (4096 -> 2048)
        # Only created when 3-stage downsampling is used, so old checkpoints load cleanly
        if len(num_center) == 3:
            self.layer_extra = nn.Sequential(nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False),
                                             nn.GroupNorm(1, in_channels),
                                             nn.LeakyReLU(negative_slope=0.2)
                                             )

        # layer1 receives edge features [x_i - x_j, x_i], so 2 * in_channels
        self.layer1 = nn.Sequential(nn.Conv2d(in_channels * 2, 32, kernel_size=1, bias=False),
                                    nn.GroupNorm(4, 32),
                                    nn.LeakyReLU(negative_slope=0.2)
                                    )

        # Layers 2-4 always see 32/64-dim bottleneck features — no change needed
        self.layer2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=1, bias=False),
                                    nn.GroupNorm(4, 64),
                                    nn.LeakyReLU(negative_slope=0.2)
                                    )

        self.layer3 = nn.Sequential(nn.Conv2d(128, 64, kernel_size=1, bias=False),
                                    nn.GroupNorm(4, 64),
                                    nn.LeakyReLU(negative_slope=0.2)
                                    )

        self.layer4 = nn.Sequential(nn.Conv2d(128, 128, kernel_size=1, bias=False),
                                    nn.GroupNorm(4, 128),
                                    nn.LeakyReLU(negative_slope=0.2)
                                    )
        self.num_features = 128
    @staticmethod
    def fps_downsample_label(coor, x, num_group, num_frag_classes=7):
        B,C,N=coor.shape
        xyz = coor.transpose(1, 2).contiguous()  # b, n, 3

        new_combined_x,fps_idx = fps_label(xyz, x, num_group, num_frag_classes)

        new_coor = new_combined_x[:, :C]
        new_x = new_combined_x[:, C:]

        return new_coor, new_x ,fps_idx

    @staticmethod
    def get_label_neibour(coor_q, coor_k, num_frag_classes=7):
        k = 16
        batch_size, num_dims, num_points_q = coor_q.shape
        _, _, num_points_k = coor_k.shape

        labels_q = coor_q[:, 3:, :]  # [B, One_hot_dim, npoints_q]
        labels_k = coor_k[:, 3:, :]  # [B, One_hot_dim, npoints_k]

        # Compute spatial distance
        dist = torch.cdist(coor_q[:, :3, :].transpose(1, 2), coor_k[:, :3, :].transpose(1, 2))

        # Compute label matching mask
        inner_product = torch.matmul(labels_q.transpose(1, 2), labels_k)
        valid_mask = (inner_product > 1.5)

        # Mask out invalid distances
        dist.masked_fill_(~valid_mask, 1e10)

        # Top-k nearest neighbors
        dist_topk, idx_knn = torch.topk(dist, k, dim=-1, largest=False, sorted=True)

        # Fix fallback for points with < k valid neighbors
        first_valid = torch.argmax(valid_mask.int(), dim=-1, keepdim=True)
        invalid_knn = (dist_topk >= 1e9)
        idx_knn = torch.where(invalid_knn, first_valid.expand_as(idx_knn), idx_knn)

        return idx_knn

    @staticmethod
    def get_graph_feature_label(coor_q, x_q, coor_k, x_k, num_frag_classes=7):
        k = 16
        batch_size, num_dims, num_points_q = x_q.shape
        _, _, num_points_k = x_k.shape

        # Use ALL labels (frag + bone) for masking
        labels_q = coor_q[:, 3:, :]  # [B, One_hot_dim, npoints_q]
        labels_k = coor_k[:, 3:, :]  # [B, One_hot_dim, npoints_k]

        # Compute spatial distance
        dist = torch.cdist(coor_q[:, :3, :].transpose(1, 2), coor_k[:, :3, :].transpose(1, 2))

        # Compute label matching mask
        inner_product = torch.matmul(labels_q.transpose(1, 2), labels_k)
        valid_mask = (inner_product > 1.5)

        # Mask out invalid distances
        dist.masked_fill_(~valid_mask, 1e10)

        # Top-k nearest neighbors
        dist_topk, idx_knn = torch.topk(dist, k, dim=-1, largest=False, sorted=True)

        # Fix fallback for points with < k valid neighbors
        first_valid = torch.argmax(valid_mask.int(), dim=-1, keepdim=True)
        invalid_knn = (dist_topk >= 1e9)
        idx_knn = torch.where(invalid_knn, first_valid.expand_as(idx_knn), idx_knn)

        # Gather features
        idx_knn_flat = idx_knn.view(batch_size, -1)
        idx_knn_flat = idx_knn_flat.unsqueeze(1).expand(-1, num_dims, -1)
        gathered_x_k = torch.gather(x_k, 2, idx_knn_flat).view(batch_size, num_dims, num_points_q, k)

        x_q_expanded = x_q.unsqueeze(3).expand(-1, -1, -1, k)
        x_diff = gathered_x_k - x_q_expanded
        combined_feature = torch.cat([x_diff, x_q_expanded], dim=1)

        return combined_feature, idx_knn

    def forward(self, x):
        # x: bs, in_channels, np
        nfc = self.num_frag_classes

        coor = x
        f = self.input_trans(x)

        # Optional Extra Downsampling Stage (e.g., 4096 -> 2048)
        if len(self.num_center) == 3:
            f, _ = self.get_graph_feature_label(coor, f, coor, f, nfc)
            f = self.layer_extra(f)
            f = f.max(dim=-1, keepdim=False)[0]
            
            coor_q, f_q, fps_idx_extra = self.fps_downsample_label(coor, f, self.num_center[0], nfc)
            coor = coor_q
            f = f_q
        
        # Standard DGCNN Pipeline
        f,_ = self.get_graph_feature_label(coor, f, coor, f, nfc)
        f = self.layer1(f)
        f = f.max(dim=-1, keepdim=False)[0]

        coor_q, f_q,fps_idx_1 = self.fps_downsample_label(coor, f, self.num_center[-2], nfc)
        f,_ = self.get_graph_feature_label(coor_q, f_q, coor, f, nfc)
        f = self.layer2(f)
        f = f.max(dim=-1, keepdim=False)[0]
        coor = coor_q

        f,_ = self.get_graph_feature_label(coor, f, coor, f, nfc)
        f = self.layer3(f)
        f = f.max(dim=-1, keepdim=False)[0]

        coor_q, f_q,fps_idx_2 = self.fps_downsample_label(coor, f, self.num_center[-1], nfc)
        f,nei_idx = self.get_graph_feature_label(coor_q, f_q, coor, f, nfc)
        f = self.layer4(f)
        f = f.max(dim=-1, keepdim=False)[0]
        coor = coor_q

        if len(self.num_center) == 3:
            return coor, f, (fps_idx_extra, fps_idx_1, fps_idx_2)
        else:
            return coor, f, (fps_idx_1, fps_idx_2)
