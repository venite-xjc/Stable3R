# Retained evaluation sources

These files are adapted evaluation utilities, not a new permissively licensed
implementation. Original copyright headers are retained. See the adjacent
`LICENSE_CC_BY_NC_SA_4.0.txt` and `LICENSE_PI3.txt` for the upstream notices.

| Files | Source | Adaptation |
| --- | --- | --- |
| `base.py`, `cropping.py` | DUSt3R-derived `eval/mv_recon` utilities in the Pi3/StreamPi3 evaluation tree | Relative package imports only. Naver CC BY-NC-SA 4.0 notices retained. |
| `geometry.py`, `misc.py`, `image.py` | DUSt3R-derived utility functions distributed in StreamVGGT `src/dust3r/utils` | Only functions required by this evaluation were retained; imports localized. |
| `camera.py` | StreamVGGT `src/dust3r/utils/camera.py` | Only translation/quaternion pose decoding and quaternion conversion retained. |
| `data.py` | Pi3/StreamPi3 `eval/mv_recon/data.py` | Only 7Scenes, NeuralRGBD, and TUM dynamics readers and their helpers retained; unnecessary dataset imports removed. |
| `criterion.py` | Pi3/StreamPi3 `eval/mv_recon/criterion.py` | Imports localized; numerical implementation retained. |
| `utils.py` | Pi3/StreamPi3 `eval/mv_recon/utils.py` | KD-tree metric functions retained; unused torch import removed. |
| `../pointcloud.py` | StreamPi3 `eval/mv_recon/pointcloud_worker.py` | Import localized and structured metrics/metadata added; point selection, Umeyama, ICP and normal estimation retained. |
| `../pose_evo.py` | Pi3/StreamPi3 `eval/relpose/evo_utils.py` | Only the GT readers, trajectory constructor, and original evo ATE/RPE metrics retained. |
| `../pose_preprocess.py` | StreamPi3 `eval/relpose_unified/preprocess.py` | Original Pi3 and VGGT image preprocessing retained with no external model dependency. |

The Pi3 upstream notice describes non-commercial use and requires retention of
its copyright notice and redistribution conditions. StreamVGGT and the
DUSt3R-derived files carry CC BY-NC-SA 4.0 terms. A top-level license for new
project code does not replace these retained upstream terms.

For numerical parity, median statistics use `torch.nanmedian` and run over the
full input point maps **before** the final center 224 crop. Crop/resize retains
the OpenCV/Colmap half-pixel intrinsics conversion, RGB Lanczos/bicubic resize,
and nearest-neighbor depth resize. No confidence threshold, voxel reduction,
or new frame selection strategy is introduced.
