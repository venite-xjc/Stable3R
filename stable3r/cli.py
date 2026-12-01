"""Command-line entry points for inference and evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path


def parser():
    root = argparse.ArgumentParser(prog="stable3r")
    sub = root.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download-weights", help="download and SHA-256 verify the official checkpoint")
    download.add_argument("--output", default="weights/Stable3R")
    download.add_argument("--revision", default="main", help="HF commit/tag; downloaded bytes are always SHA-256 checked")
    doctor = sub.add_parser("doctor", help="check dependencies, CUDA, optional checkpoint and CUDA RoPE")
    doctor.add_argument("--weights")
    doctor.add_argument("--require-cuda-rope", action="store_true")
    evaluate = sub.add_parser("evaluate", help="evaluate a configured model on one explicit protocol")
    evaluate.add_argument("--config", required=True, help="machine-local dataset and model paths YAML")
    evaluate.add_argument("--protocol", required=True, help="named protocol YAML")
    evaluate.add_argument("--model", default="stable3r")
    evaluate.add_argument("--datasets", help="defaults to the datasets defined by the selected protocol")
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--device", help="overrides model-local device; default cuda")
    evaluate.add_argument("--precision", choices=("bf16", "fp16", "fp32"),
                          help="overrides model-local precision; CUT3R/TTT3R default fp32, others bf16")
    evaluate.add_argument("--workers", type=int, default=2)
    evaluate.add_argument("--kdtree-workers", type=int, default=1)
    evaluate.add_argument("--resolution", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    evaluate.add_argument("--max-scenes", type=int, default=0, help="evaluate the first N scenes; 0 evaluates all scenes")
    evaluate.add_argument("--resume", action="store_true")
    infer = sub.add_parser("infer", help="stream an RGB image folder, optionally with bounded KV memory")
    infer.add_argument("--images", required=True)
    infer.add_argument("--weights", required=True)
    infer.add_argument("--output", required=True)
    infer.add_argument("--backend", choices=("reference", "triton"), default="reference")
    infer.add_argument("--device", default="cuda")
    infer.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    infer.add_argument("--memory", choices=("full", "bounded"), default="full")
    infer.add_argument("--mid-mem", type=int, default=16)
    infer.add_argument("--sparse-mem", type=int, default=4)
    infer.add_argument("--recent-mem", type=int, default=0)
    infer.add_argument("--anchor-gap", type=int, default=50)
    infer.add_argument("--tau-phi", type=float, default=0)
    infer.add_argument("--tau-nu", type=float, default=0)
    infer.add_argument("--lookahead-window", type=int, default=100)
    infer.add_argument("--max-frames", type=int, default=0)
    return root


def infer_images(args):
    import time
    import numpy as np
    from PIL import Image, ImageOps
    import torch
    from .models import MemoryConfig, infer, load_stable3r
    from .provenance import file_hash, resolve_checkpoint, versions, write_json
    paths = sorted(path for path in Path(args.images).iterdir()
                   if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    if args.max_frames:
        paths = paths[:args.max_frames]
    if not paths:
        raise ValueError("no RGB images found")
    memory_config = None
    if args.memory == "bounded":
        if args.backend != "reference":
            raise ValueError("bounded-memory inference requires backend=reference")
        memory_config = MemoryConfig(
            mid_mem=args.mid_mem, sparse_mem=args.sparse_mem,
            recent_mem=args.recent_mem, anchor_gap_G=args.anchor_gap,
            tau_phi=args.tau_phi, tau_nu=args.tau_nu)
    weights = resolve_checkpoint(args.weights)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("inference output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    model = load_stable3r(weights, args.device, backend=args.backend,
                         lookahead_window=args.lookahead_window)
    frames, rgb = [], []
    for path in paths:
        with Image.open(path) as image:
            # Resize and center-crop demo RGB frames to the model input size.
            image = ImageOps.fit(image.convert("RGB"), (504, 280), method=Image.Resampling.BICUBIC)
            array = np.asarray(image).astype(np.float32) / 255
        rgb.append(array)
        frames.append(torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).to(args.device))
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
    started = time.perf_counter()
    result, memory_stats = infer(
        model, frames, memory_mode=args.memory, memory=memory_config,
        autocast_dtype=None if args.precision == "fp32" else dtype,
        return_cache_stats=True)
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize()
    arrays = {key: value.detach().float().cpu().numpy() for key, value in result.items() if isinstance(value, torch.Tensor)}
    np.savez(output / "reconstruction.npz", **arrays)
    import open3d as o3d
    points = arrays["points"].reshape(-1, 3)
    colors = np.stack(rgb).reshape(-1, 3)
    valid = np.isfinite(points).all(-1)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points[valid])
    cloud.colors = o3d.utility.Vector3dVector(colors[valid])
    o3d.io.write_point_cloud(str(output / "reconstruction.ply"), cloud)
    write_json(output / "manifest.json", {
        "frame_ids": [p.name for p in paths], "frame_count": len(paths),
        "checkpoint_sha256": file_hash(weights), "options": vars(args),
        "memory_stats": memory_stats,
        "elapsed_s": time.perf_counter()-started, "environment": versions(),
        "pose_convention": "C2W", "demo_preprocessing": "PIL bicubic fit 504x280"})
    print(f"Saved {len(paths)} frames to {output}")
    return 0


def main():
    args = parser().parse_args()
    if args.command == "download-weights":
        from .weights import download_weights
        download_weights(args.output, revision=args.revision)
        return 0
    if args.command == "doctor":
        from .doctor import doctor
        return doctor(weights=args.weights, require_cuda_rope=args.require_cuda_rope)
    if args.command == "evaluate":
        if args.workers < 0 or args.kdtree_workers == 0 or args.kdtree_workers < -1 or args.max_scenes < 0:
            parser().error("workers/max-scenes must be nonnegative; kdtree-workers must be -1 or positive")
        from .benchmark import read_yaml, run_benchmark
        from .protocols import protocol_path
        protocol = read_yaml(protocol_path(args.protocol))
        if args.datasets is None:
            args.datasets = ",".join(protocol["sampling"]["stride"])
        if protocol.get("paper_table") == 3:
            from .evaluation.pose import run_pose_benchmark
            run_pose_benchmark(args)
        else:
            run_benchmark(args)
        return 0
    if args.max_frames < 0:
        parser().error("max-frames must be nonnegative")
    return infer_images(args)


if __name__ == "__main__":
    raise SystemExit(main())
