import torch

def furthest_point_sample(xyz, npoint):
    """Return indices of farthest points.

    Args:
        xyz: (B, N, 3)
        npoint: int
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.ones(B, N, device=device) * 1e10
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids


def gather_operation(features, idx):
    """Gather features at indices.

    Args:
        features: (B, C, N)
        idx: (B, npoint)
    """
    idx = idx.long()
    idx_expand = idx.unsqueeze(1).expand(-1, features.size(1), -1)
    return torch.gather(features, 2, idx_expand)


def grouping_operation(features, idx):
    """Group features by indices.

    Args:
        features: (B, C, N)
        idx: (B, npoint, nsample)
    """
    idx = idx.long()
    idx_expand = idx.unsqueeze(1).expand(-1, features.size(1), -1, -1)
    features_expand = features.unsqueeze(-1).expand(-1, -1, -1, idx.size(-1))
    return torch.gather(features_expand, 2, idx_expand)


def ball_query(radius, nsample, xyz, new_xyz):
    """Query neighbors within radius.

    Args:
        radius: float
        nsample: int
        xyz: (B, N, 3)
        new_xyz: (B, npoint, 3)
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    
    # Compute pairwise squared distance: (B, S, N)
    sqrdists = torch.cdist(new_xyz, xyz) ** 2
    
    # Sort distances to get the nearest ones first
    sorted_dists, sorted_indices = torch.sort(sqrdists, dim=-1)
    
    # Check which points are within radius
    mask = sorted_dists < radius ** 2
    
    # Count how many valid neighbors each query has
    num_valid = mask.sum(dim=-1)
    
    # Clamp helper to select nearest valid neighbor or default to 0
    r = torch.arange(nsample, device=device).view(1, 1, nsample)
    limit = torch.clamp(num_valid.unsqueeze(-1) - 1, min=0) # (B, S, 1)
    gather_idx = torch.minimum(r, limit) # (B, S, nsample)
    
    # Gather from sorted_indices
    group_idx = torch.gather(sorted_indices, -1, gather_idx)
    
    # For queries with 0 valid neighbors, set all indices to 0
    zero_mask = (num_valid == 0).unsqueeze(-1).expand(-1, -1, nsample)
    group_idx[zero_mask] = 0
    
    return group_idx


def three_nn(xyz1, xyz2):
    """Find 3 nearest neighbors from xyz2 for each point in xyz1.

    Args:
        xyz1: (B, N1, 3)
        xyz2: (B, N2, 3)
    """
    dists = torch.cdist(xyz1, xyz2) # (B, N1, N2)
    dists, idx = torch.topk(dists, 3, dim=-1, largest=False, sorted=True) # (B, N1, 3)
    return dists ** 2, idx


def three_interpolate(points, idx, weight):
    """Interpolate features using 3-NN.

    Args:
        points: (B, C, N2)
        idx: (B, N1, 3)
        weight: (B, N1, 3)
    """
    idx = idx.long()
    points_expand = points.unsqueeze(2).expand(-1, -1, idx.size(1), -1)
    idx_expand = idx.unsqueeze(1).expand(-1, points.size(1), -1, -1)
    gathered = torch.gather(points_expand, 3, idx_expand)
    return (gathered * weight.unsqueeze(1)).sum(dim=3)
