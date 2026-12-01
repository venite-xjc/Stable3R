# Adapted from Pi3 / StreamVGGT reconstruction evaluation utilities.
# See PROVENANCE.md and the retained upstream licenses.

import os
import os.path as osp
import random
from collections import deque

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as SciRotation

from .base import BaseStereoViewDataset
from .image import imread_cv2
from . import cropping

def shuffle_deque(dq, seed=None):
    # Set the random seed for reproducibility
    if seed is not None:
        random.seed(seed)

    # Convert deque to list, shuffle, and convert back
    shuffled_list = list(dq)
    random.shuffle(shuffled_list)
    return deque(shuffled_list)


class SevenScenes(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        test_id=None,
        tuple_list=None,
        seq_id=None,
        rebuttal=False,
        shuffle_seed=-1,
        kf_every=1,
        max_frames=None,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        self.num_seq = num_seq
        self.test_id = test_id
        self.kf_every = kf_every
        self.max_frames = max_frames
        self.seq_id = seq_id
        self.rebuttal = rebuttal
        self.shuffle_seed = shuffle_seed

        # load all scenes
        self.load_all_tuples(tuple_list)
        self.load_all_scenes(ROOT)

    def __len__(self):
        if self.tuple_list is not None:
            return len(self.tuple_list)
        return len(self.scene_list) * self.num_seq

    def load_all_tuples(self, tuple_list):
        if tuple_list is not None:
            self.tuple_list = tuple_list

        else:
            self.tuple_list = None

    def load_all_scenes(self, base_dir):

        if self.tuple_list is not None:
            # Use pre-defined simplerecon scene_ids
            self.scene_list = [
                "stairs/seq-06",
                "stairs/seq-02",
                "pumpkin/seq-06",
                "chess/seq-01",
                "heads/seq-02",
                "fire/seq-02",
                "office/seq-03",
                "pumpkin/seq-03",
                "redkitchen/seq-07",
                "chess/seq-02",
                "office/seq-01",
                "redkitchen/seq-01",
                "fire/seq-01",
            ]
            print(f"Found {len(self.scene_list)} sequences in split {self.split}")
            return

        scenes = os.listdir(base_dir)

        file_split = {"train": "TrainSplit.txt", "test": "TestSplit.txt"}[self.split]

        self.scene_list = []
        for scene in scenes:
            if self.test_id is not None and scene != self.test_id:
                continue
            # read file split
            with open(osp.join(base_dir, scene, file_split)) as f:
                seq_ids = f.read().splitlines()

                for seq_id in seq_ids:
                    num_part = "".join(filter(str.isdigit, seq_id))
                    seq_id = f"seq-{num_part.zfill(2)}"
                    if self.seq_id is not None and seq_id != self.seq_id:
                        continue
                    self.scene_list.append(f"{scene}/{seq_id}")

        print(f"Found {len(self.scene_list)} sequences in split {self.split}")

    def _get_views(self, idx, resolution, rng):

        if self.tuple_list is not None:
            line = self.tuple_list[idx].split(" ")
            scene_id = line[0]
            img_idxs = line[1:]

        else:
            scene_id = self.scene_list[idx // self.num_seq]
            seq_id = idx % self.num_seq

            data_path = osp.join(self.ROOT, scene_id)
            num_files = len([name for name in os.listdir(data_path) if "color" in name])
            img_idxs = [f"{i:06d}" for i in range(num_files)]
            img_idxs = img_idxs[:: self.kf_every]
            if self.max_frames is not None and self.max_frames > 0:
                img_idxs = img_idxs[: self.max_frames]

        # Intrinsics used in SimpleRecon
        fx, fy, cx, cy = 525, 525, 320, 240
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        views = []
        imgs_idxs = deque(img_idxs)
        if self.shuffle_seed >= 0:
            imgs_idxs = shuffle_deque(imgs_idxs)

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()
            impath = osp.join(self.ROOT, scene_id, f"frame-{im_idx}.color.png")
            depthpath = osp.join(self.ROOT, scene_id, f"frame-{im_idx}.depth.proj.png")
            posepath = osp.join(self.ROOT, scene_id, f"frame-{im_idx}.pose.txt")

            rgb_image = imread_cv2(impath)

            depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))

            depthmap[depthmap == 65535] = 0
            depthmap = np.nan_to_num(depthmap.astype(np.float32), 0.0) / 1000.0

            depthmap[depthmap > 10] = 0
            depthmap[depthmap < 1e-3] = 0

            camera_pose = np.loadtxt(posepath).astype(np.float32)

            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, (512, 384), rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics,
                    dataset="7scenes",
                    label=osp.join(scene_id, im_idx),
                    instance=impath,
                )
            )
        return views

class NRGBD(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        test_id=None,
        tuple_list=None,
        rebuttal=False,
        shuffle_seed=-1,
        kf_every=1,
        max_frames=None,
        *args,
        ROOT,
        **kwargs,
    ):

        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        self.num_seq = num_seq
        self.test_id = test_id
        self.kf_every = kf_every
        self.max_frames = max_frames
        self.rebuttal = rebuttal
        self.shuffle_seed = shuffle_seed

        # load all scenes
        self.load_all_tuples(tuple_list)
        self.load_all_scenes(ROOT)

    def __len__(self):
        if self.tuple_list is not None:
            return len(self.tuple_list)
        return len(self.scene_list) * self.num_seq

    def load_all_tuples(self, tuple_list):
        if tuple_list is not None:
            self.tuple_list = tuple_list

        else:
            self.tuple_list = None

    def load_all_scenes(self, base_dir):

        scenes = [
            d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))
        ]

        if self.test_id is not None:
            self.scene_list = [self.test_id]

        else:
            self.scene_list = scenes

        print(f"Found {len(self.scene_list)} sequences in split {self.split}")

    def load_poses(self, path):
        file = open(path, "r")
        lines = file.readlines()
        file.close()
        poses = []
        valid = []
        lines_per_matrix = 4
        for i in range(0, len(lines), lines_per_matrix):
            if "nan" in lines[i]:
                valid.append(False)
                poses.append(np.eye(4, 4, dtype=np.float32).tolist())
            else:
                valid.append(True)
                pose_floats = [
                    [float(x) for x in line.split()]
                    for line in lines[i : i + lines_per_matrix]
                ]
                poses.append(pose_floats)

        return np.array(poses, dtype=np.float32), valid

    def _get_views(self, idx, resolution, rng):

        if self.tuple_list is not None:
            line = self.tuple_list[idx].split(" ")
            scene_id = line[0]
            img_idxs = line[1:]

        else:
            scene_id = self.scene_list[idx // self.num_seq]

            num_files = len(os.listdir(os.path.join(self.ROOT, scene_id, "images")))
            img_idxs = [f"{i}" for i in range(num_files)]
            img_idxs = img_idxs[:: min(self.kf_every, len(img_idxs) // 2)]
            if self.max_frames is not None and self.max_frames > 0:
                img_idxs = img_idxs[: self.max_frames]

        fx, fy, cx, cy = 554.2562584220408, 554.2562584220408, 320, 240
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        posepath = osp.join(self.ROOT, scene_id, f"poses.txt")
        camera_poses, valids = self.load_poses(posepath)

        imgs_idxs = deque(img_idxs)
        if self.shuffle_seed >= 0:
            imgs_idxs = shuffle_deque(imgs_idxs)
        views = []

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()

            impath = osp.join(self.ROOT, scene_id, "images", f"img{im_idx}.png")
            depthpath = osp.join(self.ROOT, scene_id, "depth", f"depth{im_idx}.png")

            rgb_image = imread_cv2(impath)
            depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
            depthmap = np.nan_to_num(depthmap.astype(np.float32), 0.0) / 1000.0
            depthmap[depthmap > 10] = 0
            depthmap[depthmap < 1e-3] = 0

            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))

            camera_pose = camera_poses[int(im_idx)]
            # gl to cv
            camera_pose[:, 1:3] *= -1.0
            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, (512, 384), rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics,
                    dataset="nrgbd",
                    label=osp.join(scene_id, im_idx),
                    instance=impath,
                )
            )

        return views


def _tum_read_rgb90_dir(seq_root: str):
    """List rgb_90/*.png as (timestamp, path_relative_to_seq_root), sorted by time."""
    rgb90 = osp.join(seq_root, "rgb_90")
    if not osp.isdir(rgb90):
        return []
    out = []
    for name in os.listdir(rgb90):
        if not name.endswith(".png"):
            continue
        stem = name[:-4]
        try:
            t = float(stem)
        except ValueError:
            continue
        out.append((t, osp.join("rgb_90", name)))
    out.sort(key=lambda x: x[0])
    return out


def _tum_read_associate_file(path: str):
    """Parse TUM rgb.txt / depth.txt: timestamp relative_path."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            toks = line.split()
            if len(toks) < 2:
                continue
            out.append((float(toks[0]), toks[1]))
    return out


def _tum_associate_rgb_depth(rgb_list, depth_list, max_diff=0.02):
    """Match each RGB frame to nearest depth by timestamp (TUM associate style)."""
    if not rgb_list or not depth_list:
        return []
    depth_ts = np.array([t for t, _ in depth_list], dtype=np.float64)
    depth_paths = [p for _, p in depth_list]
    pairs = []
    for t_rgb, rgb_rel in rgb_list:
        j = int(np.argmin(np.abs(depth_ts - t_rgb)))
        if abs(float(depth_ts[j]) - t_rgb) <= max_diff:
            pairs.append((t_rgb, rgb_rel, float(depth_ts[j]), depth_paths[j]))
    return pairs


def _tum_read_groundtruth(path):
    """Rows: timestamp tx ty tz qx qy qz qw (camera pose, cam2world)."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            toks = line.split()
            if len(toks) < 8:
                continue
            rows.append(
                (
                    float(toks[0]),
                    float(toks[1]),
                    float(toks[2]),
                    float(toks[3]),
                    float(toks[4]),
                    float(toks[5]),
                    float(toks[6]),
                    float(toks[7]),
                )
            )
    rows.sort(key=lambda r: r[0])
    return rows


def _tum_pose_cam2world_nearest(gt_rows, t_query):
    if not gt_rows:
        return np.eye(4, dtype=np.float32)
    ts = np.array([r[0] for r in gt_rows], dtype=np.float64)
    i = int(np.argmin(np.abs(ts - t_query)))
    _, tx, ty, tz, qx, qy, qz, qw = gt_rows[i]
    Rm = SciRotation.from_quat([qx, qy, qz, qw]).as_matrix().astype(np.float32)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = Rm
    T[:3, 3] = (tx, ty, tz)
    return T


class TUMDynamics(BaseStereoViewDataset):
    """TUM RGB-D dynamics (freiburg3): uses rgb_90/ + depth association + groundtruth_90.txt only."""

    # Freiburg 3 / Kinect-style intrinsics (640x480), TUM RGB-D calibration.
    _FR3_FX = 517.306408
    _FR3_FY = 516.469215
    _FR3_CX = 318.643040
    _FR3_CY = 255.313989
    _DEPTH_SCALE = 5000.0

    def __init__(
        self,
        num_seq=1,
        shuffle_seed=-1,
        kf_every=10,
        max_frames=None,
        associate_max_diff=0.02,
        rebuttal=False,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        self.num_seq = num_seq
        self.shuffle_seed = shuffle_seed
        self.kf_every = max(1, int(kf_every))
        self.max_frames = max_frames
        self.associate_max_diff = float(associate_max_diff)
        self.rebuttal = rebuttal
        self._assoc_cache = {}
        self._gt_cache = {}
        self._load_scene_list(ROOT)

    def __len__(self):
        return len(self.scene_list) * self.num_seq

    def _load_scene_list(self, base_dir):
        if not osp.isdir(base_dir):
            raise FileNotFoundError(f"TUMDynamics ROOT not found: {base_dir}")
        names = sorted(
            d
            for d in os.listdir(base_dir)
            if osp.isdir(osp.join(base_dir, d)) and d.startswith("rgbd_dataset_")
        )
        self.scene_list = names
        print(f"[TUMDynamics] Found {len(self.scene_list)} sequences under {base_dir}")

    def _get_associated_pairs(self, scene_id):
        if scene_id in self._assoc_cache:
            return self._assoc_cache[scene_id]
        seq_root = osp.join(self.ROOT, scene_id)
        rgb_list = _tum_read_rgb90_dir(seq_root)
        if not rgb_list:
            raise FileNotFoundError(
                f"TUMDynamics: missing or empty rgb_90/ under {seq_root} "
                f"(expected rotated/subset RGB only)."
            )
        depth_list = _tum_read_associate_file(osp.join(seq_root, "depth.txt"))
        pairs = _tum_associate_rgb_depth(
            rgb_list, depth_list, max_diff=self.associate_max_diff
        )
        self._assoc_cache[scene_id] = pairs
        return pairs

    def _get_gt_rows(self, scene_id):
        if scene_id in self._gt_cache:
            return self._gt_cache[scene_id]
        gt_path = osp.join(self.ROOT, scene_id, "groundtruth_90.txt")
        if not osp.isfile(gt_path):
            raise FileNotFoundError(
                f"TUMDynamics: groundtruth_90.txt not found for {scene_id} at {gt_path}"
            )
        rows = _tum_read_groundtruth(gt_path)
        self._gt_cache[scene_id] = rows
        return rows

    def _get_views(self, idx, resolution, rng):
        scene_id = self.scene_list[idx // self.num_seq]
        pairs = self._get_associated_pairs(scene_id)
        if not pairs:
            raise RuntimeError(f"TUMDynamics: no rgb-depth pairs for {scene_id}")
        pairs = pairs[:: self.kf_every]
        if self.max_frames is not None and self.max_frames > 0:
            pairs = pairs[: self.max_frames]

        imgs_idxs = deque(range(len(pairs)))
        if self.shuffle_seed >= 0:
            rng_py = random.Random(self.shuffle_seed)
            order = list(imgs_idxs)
            rng_py.shuffle(order)
            imgs_idxs = deque(order)

        fx, fy, cx, cy = self._FR3_FX, self._FR3_FY, self._FR3_CX, self._FR3_CY
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        gt_rows = self._get_gt_rows(scene_id)
        seq_root = osp.join(self.ROOT, scene_id)
        views = []

        while len(imgs_idxs) > 0:
            k = imgs_idxs.popleft()
            t_rgb, rgb_rel, t_dep, dep_rel = pairs[k]
            impath = osp.join(seq_root, rgb_rel)
            depthpath = osp.join(seq_root, dep_rel)

            rgb_image = imread_cv2(impath)
            depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
            depthmap = np.nan_to_num(depthmap.astype(np.float32), 0.0) / self._DEPTH_SCALE
            depthmap[depthmap > 10] = 0.0
            depthmap[depthmap < 1e-3] = 0.0

            if rgb_image.shape[:2] != depthmap.shape[:2]:
                rgb_image = cv2.resize(
                    rgb_image, (depthmap.shape[1], depthmap.shape[0]), interpolation=cv2.INTER_LINEAR
                )

            camera_pose = _tum_pose_cam2world_nearest(gt_rows, t_rgb)

            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, (512, 384), rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx_ = W // 2
                cy_ = H // 2
                l, t = cx_ - 112, cy_ - 112
                r, b = cx_ + 112, cy_ + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics,
                    dataset="tum_dynamics",
                    label=osp.join(scene_id, f"{t_rgb:.6f}"),
                    instance=impath,
                )
            )

        return views

