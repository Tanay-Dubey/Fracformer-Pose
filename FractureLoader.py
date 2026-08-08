import os
from torch.utils.data import Dataset
import numpy as np
import copy
from scipy.spatial.transform import Rotation

def list_file_names(directory):
    """Return a sorted list of .txt/.csv file paths in the given directory."""
    file_names = [os.path.join(directory, f) for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
    # Filter to only include valid text/csv point clouds and ignore hidden files
    file_names = [f for f in file_names if (f.endswith('.txt') or f.endswith('.csv')) and not os.path.basename(f).startswith('.')]
    return file_names

def farthest_point_sample(point, npoint):
    """Iteratively select the farthest point from those already chosen. Returns indices of the sampled points."""
    N, D = point.shape
    xyz = point[:,:3]
    centroids = np.zeros((npoint,))
    distance = np.ones((N,)) * 1e10
    farthest = np.random.randint(0, N)
    for i in range(npoint):
        centroids[i] = farthest
        centroid = xyz[farthest, :]
        dist = np.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance, -1)
    return centroids.astype(np.int32)

def pc_normalize_params(pc):
    """Center the point cloud at the origin and scale it so the farthest point has unit distance. Returns (normalized_pc, centroid, scale)."""
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc,centroid,m

def randomMatrix(points,max_angle=30,max_tran=30,type='normal'):
    """Generate a random 4x4 rigid transformation (rotation + translation) applied around the centroid of the given points."""
    if type =='uniform':
        random_angles = np.random.uniform(-max_angle, max_angle, size=(3))
        random_translations = np.random.uniform(-max_tran, max_tran, size=(3)) # 正态分布
    else:
        random_angles = np.random.normal(loc=0, scale=max_angle, size=(3))  # 正态分布
        random_translations = np.random.normal(loc=0, scale=max_tran, size=(3))  # 正态分布
    random_rotations = Rotation.from_euler('xyz', random_angles, degrees=True).as_matrix()

    Trandom = np.eye(4)
    Trandom[:3, :3] = random_rotations
    Trandom[:3, 3] = random_translations

    center = np.mean(points, axis=0)
    Tcenter = np.identity(4)
    Tcenter[:3, 3]= -center

    Trandom = np.dot(np.linalg.inv(Tcenter),np.dot(Trandom,Tcenter))
    return Trandom


# ─────────────────────────────────────────────────────────────────────────────
# Noise Scheduling
# ─────────────────────────────────────────────────────────────────────────────
# Tier definitions: (max_angle_deg, max_tran_mm, cumulative_probability_boundary)
_NOISE_TIERS = [
    # (max_angle, max_tran, upper cumulative prob)
    (30.0, 15.0, 0.30),   # Heavy  — 30 % of samples
    (15.0,  8.0, 0.70),   # Medium — 40 % of samples
    ( 3.0,  2.0, 1.00),   # Fine   — 30 % of samples
]

def sample_noise_schedule():
    """Randomly draw (max_angle, max_tran) according to the three-tier noise schedule.

    Returns
    -------
    (max_angle, max_tran) : tuple of float
        The rotation and translation limits to use for this training sample.
    """
    r = np.random.random()
    for max_angle, max_tran, cumprob in _NOISE_TIERS:
        if r < cumprob:
            return max_angle, max_tran
    # Fallback (should never be reached)
    return _NOISE_TIERS[-1][0], _NOISE_TIERS[-1][1]


def apply_transform(deformShape,Trand):
    """Apply a 4x4 homogeneous transformation matrix to an Nx3 point cloud and return the transformed Nx3 result."""
    N = deformShape.shape[0]
    deformShape_homogeneous = np.hstack((deformShape, np.ones((N, 1))))

    deformShape_transformed = np.dot(Trand, deformShape_homogeneous.T).T

    deformShape_transformed = deformShape_transformed[:, :3]

    return deformShape_transformed

def FracturePose(Target, Labelsample, fixed_frag_id=0, max_angle=30.0, max_tran=15.0):
    """Simulate fracture displacement by applying a random rigid transform to each
    fragment independently, based on its label.

    Parameters
    ----------
    max_angle : float
        Maximum rotation magnitude (degrees) passed to randomMatrix.
        When noise scheduling is active, this is sampled per training step.
    max_tran : float
        Maximum translation magnitude (mm) passed to randomMatrix.
    """
    deformShape = copy.deepcopy(Target)

    unique_frags = np.unique(Labelsample)
    transforms = {}

    for frag_id in unique_frags:
        indices = Labelsample == frag_id
        if not np.any(indices):
            continue

        if frag_id == fixed_frag_id:
            Tramdom = np.eye(4)
        else:
            Tramdom = randomMatrix(deformShape[indices],
                                   max_angle=max_angle,
                                   max_tran=max_tran,
                                   type='uniform')
            deformShape[indices] = apply_transform(deformShape[indices], Tramdom)

        transforms[frag_id] = Tramdom

    return deformShape, transforms


def preprocess(Fratures,Target,Labelsample,npoints):
    """Subsample to 8000 points, shuffle, run FPS to npoints, and normalize. Returns (Fractures, Target, Labels, fps_indices, Target_labels)."""
    sampleIDX = np.random.choice(Target.shape[0], size=8000, replace=True)
    Fratures = Fratures[sampleIDX, :]
    Labelsample = Labelsample[sampleIDX]
    Target = Target[sampleIDX, :]

    perm = np.random.permutation(len(Labelsample))
    Fratures = Fratures[perm, :]
    Labelsample = Labelsample[perm]
    Target = Target[perm, :]

    # ADD THIS LINE: Snapshot labels BEFORE FPS so they align with the 10000-pt Target
    Target_label = Labelsample.copy()

    sampleIDX2 = farthest_point_sample(Fratures, npoints)
    Fratures = Fratures[sampleIDX2, :]
    Labelsample = Labelsample[sampleIDX2]

    Fratures, center, scale = pc_normalize_params(Fratures)
    Target = (Target - center) / scale

    # CHANGE THIS RETURN to include Target_label
    return Fratures, Target, Labelsample, sampleIDX2, Target_label


def random_rotation_matrix():
    """Generate a random 3x3 rotation matrix by sampling uniform angles for X, Y, and Z axes."""
    theta_x = np.random.uniform(0, 2 * np.pi)
    theta_y = np.random.uniform(0, 2 * np.pi)
    theta_z = np.random.uniform(0, 2 * np.pi)

    Rx = np.array([[1, 0, 0],
                   [0, np.cos(theta_x), -np.sin(theta_x)],
                   [0, np.sin(theta_x), np.cos(theta_x)]])

    Ry = np.array([[np.cos(theta_y), 0, np.sin(theta_y)],
                   [0, 1, 0],
                   [-np.sin(theta_y), 0, np.cos(theta_y)]])

    Rz = np.array([[np.cos(theta_z), -np.sin(theta_z), 0],
                   [np.sin(theta_z), np.cos(theta_z), 0],
                   [0, 0, 1]])
    return Rz @ Ry @ Rx

def randSheer(scale_range=0,shear_range=0):
    """Generate a random 3x3 scale + shear matrix for data augmentation."""
    scale_x = 1.0 + np.random.uniform(-scale_range, scale_range)
    scale_y = 1.0 + np.random.uniform(-scale_range, scale_range)
    scale_z = 1.0 + np.random.uniform(-scale_range, scale_range)

    shear_x = np.random.uniform(-shear_range, shear_range)
    shear_y = np.random.uniform(-shear_range, shear_range)
    shear_z = np.random.uniform(-shear_range, shear_range)
    transformation_matrix = np.array([[scale_x, shear_x, 0],
                                      [shear_y, scale_y, 0],
                                      [shear_z, shear_z, scale_z]])
    return transformation_matrix

def global_deform(points, scale_range=0.1, shear_range=0.2):
    """Apply a random global deformation (rotation + scale/shear) to the entire point cloud for data augmentation."""
    center = np.mean(points,axis=0)
    centered_points = points - center

    rotation_matrix = random_rotation_matrix()
    rotated_points = centered_points @ rotation_matrix.T

    shear_matrix = randSheer(scale_range, shear_range)
    transformed_points = rotated_points @ shear_matrix.T

    inverse_rotation_matrix = np.linalg.inv(rotation_matrix)
    transformed_points = transformed_points @ inverse_rotation_matrix.T

    final_points = transformed_points + center

    return final_points

def add_jitter_all(points, jitter_level=0.5, probability=0.3):
    """Add Gaussian noise to a random subset of points as a data augmentation technique."""
    num_points = points.shape[0]
    jitter = np.random.randn(num_points, 3) * jitter_level
    mask = np.random.rand(num_points) < probability
    points[mask] += jitter[mask]
    return points

def sort_labels_by_frequency(label):
    """Remap fragment labels so that the most frequent fragment gets label 0, the next gets 1, etc. Returns (remapped_labels, num_unique)."""
    unique_labels, counts = np.unique(label, return_counts=True)

    sorted_indices = np.argsort(-counts)
    sorted_labels = unique_labels[sorted_indices]

    label_mapping = {old_label: new_label for new_label, old_label in enumerate(sorted_labels)}

    sorted_label_array = np.vectorize(label_mapping.get)(label)

    return sorted_label_array,len(unique_labels)
def load_fracture_file(filepath):
    """Load a raw .txt/.csv point cloud file. Returns an Nx4 array (x, y, z, fragment_label)."""
    points = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Try comma separation first, fallback to space separation
            if ',' in line:
                parts = line.split(',')
            else:
                parts = line.split()
                
            if len(parts) >= 4:
                try:
                    points.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])
                except ValueError:
                    pass
            elif len(parts) == 3:
                try:
                    points.append([float(parts[0]), float(parts[1]), float(parts[2]), 0.0])
                except ValueError:
                    pass
    
    out_array = np.array(points, dtype=np.float64)
    if out_array.ndim != 2:
        raise RuntimeError(f"Failed to load valid point cloud from: {filepath}. Array shape is {out_array.shape}. File might be empty or improperly formatted.")
    return out_array



def load_downsampled_file(filepath: str):
    """Load a preprocessed .npz pelvis file. Returns (xyz, labels, bone_ids)."""
    data = np.load(filepath)                          # fast binary load
    xyz      = data['xyz'].astype(np.float64)         # (N, 3)
    labels   = data['labels'].astype(np.int64)        # (N,)
    bone_ids = data['bone_ids'].astype(np.int64)      # (N,)
    return xyz, labels, bone_ids



class PelvisDataLoader(Dataset):
    """Multi-bone PyTorch Dataset for combined SA+LI+RI pelvis. Loads .npz files from preprocess_fps.py and applies the same online augmentation pipeline as the single-bone DataLoader."""
    FRAGS_PER_BONE = 7   # must match the value used in preprocess_fps.py
    def __init__(self, split='train', npoints=2048,
                 downsampled_root='downsampled_data_8000'):

        self.npoints = npoints
        self.split   = split
        self.Tinit   = (split == 'train')
        self.Elastic = (split == 'train')
        self.jitter  = (split == 'train')
        # ── Collect all pre-processed files ──────────────────────────────
        if not os.path.isdir(downsampled_root):
            raise FileNotFoundError(
                f"Downsampled data folder not found: '{downsampled_root}'\n"
                f"Run  preprocess_fps.py  first to generate it."
            )
        all_files = sorted([
            os.path.join(downsampled_root, f)
            for f in os.listdir(downsampled_root)
            if f.endswith('.npz')
            and not f.startswith('.')
        ])
        if len(all_files) == 0:
            raise RuntimeError(
                f"No .npz files found in '{downsampled_root}'.\n"
                f"Run  preprocess_fps.py  first to generate them."
            )
        # ── 80 / 10 / 10 deterministic split ─────────────────────────────
        n         = len(all_files)
        train_end = int(n * 0.7)
        val_end   = int(n * 0.9)
        if split == 'train':
            self.file_list = all_files[:train_end]
        elif split == 'val':
            self.file_list = all_files[train_end:val_end]
        elif split == 'test':
            self.file_list = all_files[val_end:]
        else:
            raise ValueError(f"Unknown split '{split}'. Use 'train', 'val', or 'test'.")
        self.Datalen = len(self.file_list)
        print(f"PelvisDataLoader [{split}]: {self.Datalen} samples "
              f"(from {n} total files in '{downsampled_root}')")
    # ─────────────────────────────────────────────────────────────────────
    def __len__(self):
        return self.Datalen
    # ─────────────────────────────────────────────────────────────────────
    def _get_item(self, idx):
        while True:
            try:
                filepath = self.file_list[idx]
                # ── 1. Load pre-downsampled pelvis ─────────────────────────
                xyz, Labels, BoneIds = load_downsampled_file(filepath)
                # xyz    : (N, 3)
                # Labels : (N,) fragment labels 0-6
                # BoneIds: (N,) 0=SA, 1=LI, 2=RI
                # ── 2. Augment the INTACT assembled cloud ─────────────────
                if self.Elastic:
                    xyz = global_deform(xyz, scale_range=0.1, shear_range=0.1)
                if self.Tinit:
                    T   = randomMatrix(xyz, max_angle=30, max_tran=30)
                    xyz = apply_transform(xyz, T)
                if self.jitter:
                    xyz = add_jitter_all(xyz, probability=0.1)
                # ── 3. Ground truth = augmented-but-assembled cloud ────────
                Target = copy.deepcopy(xyz)
                # ── 4. Scatter fragments (FracturePose) ───────────────────────
                #    Offset labels so FracturePose treats fragments from
                #    different bones independently.
                Labels_offset = Labels + BoneIds * self.FRAGS_PER_BONE
                # Noise scheduling: sample scatter magnitude per training item
                if self.Tinit:
                    sched_angle, sched_tran = sample_noise_schedule()
                else:
                    sched_angle, sched_tran = 30.0, 15.0
                Fractures, transforms = FracturePose(
                    xyz, Labels_offset,
                    max_angle=sched_angle,
                    max_tran=sched_tran,
                )

                # ── 5. Build GT pose tensor indexed by global_frag_id ─────────
                # transforms: {Labels_offset_key -> T_frac}
                # Labels_offset_key = local_label + bone_id * FRAGS_PER_BONE
                # global_frag_id    = bone_id * FRAGS_PER_BONE + local_label
                #                   → same value, so key == global_frag_id directly.
                max_frags = self.FRAGS_PER_BONE * 3   # 21 slots (0-20)
                gt_transforms = np.eye(4, dtype=np.float32)[np.newaxis].repeat(max_frags, axis=0)
                gt_valid_mask = np.zeros(max_frags, dtype=bool)

                for frag_id, T_frac in transforms.items():
                    gid = int(frag_id)
                    if gid >= max_frags:
                        continue
                    gt_transforms[gid] = np.linalg.inv(T_frac).astype(np.float32)
                    gt_valid_mask[gid] = True

                num_frags = int(gt_valid_mask.sum())

                # ── 6. Random subsample ───────────────────────────────────────
                N = Target.shape[0]
                sampleIDX = np.random.choice(N, size=8000, replace=True)
                Fractures   = Fractures[sampleIDX, :]
                Target      = Target[sampleIDX, :]
                Labels_sub  = Labels[sampleIDX]
                BoneIds_sub = BoneIds[sampleIDX]
                perm = np.random.permutation(len(Labels_sub))
                Fractures   = Fractures[perm, :]
                Target      = Target[perm, :]
                Labels_sub  = Labels_sub[perm]
                BoneIds_sub = BoneIds_sub[perm]
                Target_label     = Labels_sub.copy()   # (8000,)
                Target_BoneLabel = BoneIds_sub.copy()  # (8000,)

                # ── 7. Online FPS to npoints ──────────────────────────────────
                fps_0 = farthest_point_sample(Fractures, self.npoints)
                Fractures   = Fractures[fps_0, :]
                Labels_fps  = Labels_sub[fps_0]
                BoneIds_fps = BoneIds_sub[fps_0]

                # ── 8. Normalize by fractured-cloud stats ─────────────────────
                Fractures, center, scale = pc_normalize_params(Fractures)
                Target = (Target - center) / scale

                # ── 9. Normalize GT translations into unit-sphere space ────────
                # Rotation is scale-invariant; only the translation column scales.
                gt_transforms_norm = gt_transforms.copy()
                gt_transforms_norm[:, :3, 3] = gt_transforms[:, :3, 3] / scale

                # ── 10. Remap fragment labels → 0-based by frequency ───────────
                Labels_out, _ = sort_labels_by_frequency(Labels_fps)

                return {
                    'idx':              idx,
                    'Fractures':        Fractures.astype(np.float32),         # (2048, 3) normalized
                    'Target':           Target.astype(np.float32),             # (8000, 3) normalized
                    'Label':            Labels_out.astype(np.int64),           # (2048,)
                    'fps_0':            fps_0.astype(np.int32),                # (2048,)
                    'Target_label':     Target_label.astype(np.int64),         # (8000,)
                    'Target_BoneLabel': Target_BoneLabel.astype(np.int64),     # (8000,)
                    'BoneLabel':        BoneIds_fps.astype(np.int64),          # (2048,)
                    # GT pose indexed by global_frag_id (0-20)
                    # Slot k holds the 4x4 reassembly matrix for global_frag_id k.
                    # Translation column is already in normalized-space units.
                    'gt_transforms':    gt_transforms_norm.astype(np.float32), # (21, 4, 4)
                    'gt_valid_mask':    gt_valid_mask,                          # (21,) bool
                    'num_frags':        np.int64(num_frags),
                    # Normalization params — needed to convert back to world mm for metrics
                    'norm_center':      center.astype(np.float32),             # (3,)
                    'norm_scale':       np.float32(scale),                     # scalar
                }

            except Exception as e:
                print(f"\n[Warning] Skipping bad pelvis sample {idx}: {e}")
                idx = np.random.randint(0, self.Datalen)
    # ─────────────────────────────────────────────────────────────────────
    def __getitem__(self, index):
        return self._get_item(index)
