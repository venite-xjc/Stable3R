"""Portable pose benchmark runner for the audited legacy Table 3 protocol."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import torch

from .pose_data import pose_dataset_spec, preflight_pose_dataset
from .pose_metrics import evaluate_camera_poses, save_c2w_trajectory
from .pose_preprocess import load_stack_pi3_family, load_stack_vggt_mv_recon_resolution, load_stack_vggt_like_pose_evaluation


def _dataset_root(local, name):
    roots = dict(local.get("datasets", {}))
    roots.update(local.get("pose_datasets", {}))
    aliases = {"tum": ("tum", "tum-dynamics"), "scannet": ("scannet", "scannetv2"), "sintel": ("sintel",)}
    for key in aliases[name]:
        if key in roots:
            return roots[key]
    raise ValueError(f"machine-local config needs pose_datasets.{name} or datasets.{name}")


def _load_pose_images(paths, preprocess, device):
    style = preprocess["style"]
    if style == "pi3_family":
        return load_stack_pi3_family(paths, int(preprocess["width"]), device,
                                     spatial_round=int(preprocess.get("spatial_round", 14)))
    if style == "mv_recon":
        return load_stack_vggt_mv_recon_resolution(paths, device,
                                                  width=int(preprocess["width"]), height=int(preprocess["height"]))
    if style == "pose_eval_load_fn":
        return load_stack_vggt_like_pose_evaluation(paths, device,
                                                   mode=preprocess.get("mode", "crop"), target_size=int(preprocess["size"]))
    raise ValueError(f"unsupported audited pose preprocessing style {style!r}")


@torch.no_grad()
def _predict_stable3r_c2w(adapter, images, memory):
    from ..models import infer, MemoryConfig

    if images.ndim != 5:
        images = images.unsqueeze(0)
    frames = [images[:, index].float().contiguous() for index in range(images.shape[1])]
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[adapter.precision]
    if adapter.device.type == "cuda":
        torch.cuda.synchronize(adapter.device)
    started = time.perf_counter()
    memory_config = None
    mode = "full" if memory["mode"] == "full" else "bounded"
    if mode == "bounded":
        memory_config = MemoryConfig(
            mid_mem=int(memory["mid_mem"]), sparse_mem=int(memory["sparse_mem"]),
            recent_mem=int(memory.get("recent_mem", 0)), anchor_gap_G=int(memory.get("anchor_gap", 50)),
            tau_phi=float(memory.get("tau_phi", 0)), tau_nu=float(memory.get("tau_nu", 0)),
            anchor_policy=memory.get("anchor_policy", "incremental"),
            mid_policy=memory.get("mid_policy", "global_rebuild"))
    result, memory_stats = infer(
        adapter.model, frames, memory_mode=mode, memory=memory_config,
        return_stacked=True, autocast_dtype=dtype, return_cache_stats=True)
    if adapter.device.type == "cuda":
        torch.cuda.synchronize(adapter.device)
    elapsed = time.perf_counter() - started
    if "camera_poses" not in result:
        raise KeyError("Stable3R inference did not return its canonical C2W camera_poses")
    poses = result["camera_poses"].detach().float().cpu().numpy()
    metadata = {"elapsed_s": elapsed, "fps": len(frames) / max(elapsed, 1e-12),
                "pose_convention": "C2W", "memory": memory, "memory_stats": memory_stats,
                "resolution_hw": list(images.shape[-2:])}
    del result
    return poses, metadata


def run_pose_benchmark(args):
    """Run configured C2W models; datasets and external model roots are explicit.

    Required arguments match the reconstruction CLI: config, protocol, model,
    datasets, output, device, precision, max_scenes, resume. Root CLI dispatch
    may call this function; it also has a standalone module entry point.
    """
    from ..benchmark import Stable3RAdapter, read_yaml
    from ..provenance import (apply_numerical_settings, canonical_hash, checkpoint_hash,
                              code_hash, device_identity, external_code_identity, input_file_identity, numerical_settings,
                              referenced_config_identity, resolve_checkpoint,
                              resolve_model_execution, versions, write_json)
    from ..protocols import protocol_path, validate_pose_protocol

    local, protocol = read_yaml(args.config), read_yaml(protocol_path(args.protocol))
    validate_pose_protocol(protocol)
    apply_numerical_settings(protocol.get("numerics", {}))
    sampling = protocol["sampling"]
    if sampling["strategy"] != "legacy_preprocessed_sequences":
        raise ValueError("pose benchmark requires an audited legacy_preprocessed_sequences protocol")
    if args.model not in protocol["preprocess"]:
        raise ValueError(f"Pose protocol needs an explicit preprocess.{args.model} configuration")
    aliases = {"tum-dynamics": "tum", "scannetv2": "scannet"}
    datasets = [aliases.get(name.strip().lower(), name.strip().lower()) for name in args.datasets.split(",") if name.strip()]
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("pose datasets must be a nonempty list without duplicates")
    manifests_by_dataset = {}
    for name in datasets:
        if name not in sampling["stride"]:
            raise ValueError(f"pose dataset {name!r} is not defined by the selected protocol")
        spec = pose_dataset_spec(name, _dataset_root(local, name))
        manifests = preflight_pose_dataset(spec, stride=int(sampling["stride"][name]),
                                           max_frames=sampling.get("max_frames", 250), max_scenes=args.max_scenes,
                                           scene_ids=sampling.get("scene_ids", {}).get(name))
        for manifest in manifests:
            manifest.update(input_sha256=input_file_identity(manifest["paths"], manifest["gt_path"]),
                            input_identity_method="selected_rgb_and_gt_source_file_bytes")
        expected = sampling.get("expected_source_frames", {}).get(name)
        if expected:
            mismatches = [f"{manifest['scene_id']}={manifest['source_frame_count']}" for manifest in manifests
                          if manifest["source_frame_count"] not in expected]
            if mismatches:
                raise ValueError(f"{name} preprocessed source-frame counts differ from protocol {expected}: {mismatches}")
        manifests_by_dataset[name] = manifests

    model_key = "streamvggt" if args.model == "framevggt" else args.model
    options = dict(local["models"][model_key])
    options.update(protocol.get("model_options", {}).get(args.model, {}))
    args.device, args.precision = resolve_model_execution(
        args.model, options, device=args.device, precision=args.precision)
    weights = resolve_checkpoint(options["weights"])
    options["weights"] = str(weights)
    environment = versions()
    environment["evo"] = importlib.metadata.version("evo")
    experiment = {
        "task": "pose", "model": args.model, "protocol": protocol, "model_options": options,
        "checkpoint_sha256": checkpoint_hash(weights, Path(args.output) / ".checkpoint_hashes"), "precision": args.precision,
        "code_sha256": code_hash(), "environment": environment, "partial_max_scenes": args.max_scenes,
        "dataset_roots": {name: str(Path(_dataset_root(local, name)).expanduser().resolve()) for name in datasets},
        "numerical_settings": numerical_settings(),
        "external_source": external_code_identity(options["repo_root"]) if args.model != "stable3r" else None,
        "execution_device": device_identity(args.device),
        "referenced_configs": referenced_config_identity(options),
    }
    experiment_id = canonical_hash(experiment)
    experiment["experiment_id"] = experiment_id
    out = Path(args.output).expanduser().resolve() / args.model / protocol["id"]
    out.mkdir(parents=True, exist_ok=True)
    run_path = out / "run.json"
    if run_path.is_file():
        previous = json.loads(run_path.read_text())
        if not args.resume:
            raise FileExistsError(f"pose output already has a run; use --resume or another --output: {out}")
        if previous.get("experiment_id") != experiment_id:
            raise ValueError("pose resume fingerprint differs from checkpoint/protocol/code/environment/options")
    write_json(run_path, experiment)
    memory = dict(protocol.get("memory", {"mode": "full"}))
    if args.model == "stable3r":
        adapter = Stable3RAdapter(options, memory, args.device, args.precision)
    else:
        from ..adapters import create_adapter
        extra = {key: value for key, value in options.items()
                 if key not in {"weights", "repo_root", "input_range", "device", "precision"}}
        extra["input_range"] = "zero_to_one"
        adapter = create_adapter(args.model, repo_root=options.get("repo_root"), weights=str(weights),
                                 device=args.device, precision=args.precision, **extra)
    preprocess = protocol["preprocess"][args.model]
    for name, manifests in manifests_by_dataset.items():
        folder = out / name
        folder.mkdir(exist_ok=True)
        results = []
        for index, manifest in enumerate(manifests):
            scene = manifest["scene_id"]
            metric_json = folder / f"{scene}.metrics.json"
            if args.resume and metric_json.is_file():
                previous = json.loads(metric_json.read_text())
                if previous.get("experiment_id") != experiment_id or previous.get("frame_manifest") != manifest:
                    raise ValueError(f"stale pose result for {name}/{scene}")
                results.append(previous)
                continue
            scene_folder = folder / scene
            scene_folder.mkdir(exist_ok=True)
            write_json(scene_folder / "frames.json", manifest)
            try:
                images = _load_pose_images(manifest["paths"], preprocess, torch.device(args.device))
                if args.model == "stable3r":
                    poses, metadata = _predict_stable3r_c2w(adapter, images, memory)
                else:
                    if images.ndim == 5:
                        images = images[0]
                    views = [{"img": images[i:i+1], "label": [manifest["frame_ids"][i]],
                              "dataset": [name], "instance": [manifest["paths"][i]], "idx": torch.tensor([i])}
                             for i in range(len(images))]
                    predicted = adapter.predict(views)
                    poses = predicted.camera_poses_c2w
                    metadata = predicted.metadata
                    if poses is None:
                        raise ValueError(f"{args.model} adapter did not expose camera_poses_c2w")
                save_c2w_trajectory(scene_folder / "pred_traj.txt", poses)
                result = evaluate_camera_poses(
                    poses, gt_path=manifest["gt_path"], gt_format=manifest["gt_format"],
                    scene_id=scene, metric_path=folder / f"{scene}_eval_metric.txt", frame_manifest=manifest)
                result.update(experiment_id=experiment_id, model=args.model, dataset=name,
                              protocol=protocol["id"], inference=metadata)
                write_json(metric_json, result)
                results.append(result)
                print(f"[pose] {name} {index+1}/{len(manifests)} {scene} frames={manifest['frame_count']} {result['metrics']}", flush=True)
                del images, poses
                if args.model != "stable3r":
                    del predicted, views
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as exc:
                write_json(folder / "failure.json", {"scene_id": scene, "error": repr(exc), "experiment_id": experiment_id})
                raise RuntimeError(f"pose evaluation failed for {name}/{scene}") from exc
        metrics = {key: float(np.mean([result["metrics"][key] for result in results]))
                   for key in ("ate", "rpe_trans", "rpe_rot")}
        summary = {
            "task": "pose", "model": args.model, "protocol": protocol["id"], "dataset": name,
            "experiment_id": experiment_id, "metrics": metrics, "scene_count": len(results),
            "expected_scene_count": len(manifests), "complete": len(results) == len(manifests),
            "partial": bool(args.max_scenes), "scenes": [manifest["scene_id"] for manifest in manifests],
            "actual_frames": {result["scene_id"]: result["frame_count"] for result in results},
        }
        write_json(folder / "summary.json", summary)
        (folder / "dataset_average.txt").write_text(
            f"ATE {metrics['ate']:.6f}\nRPE_trans {metrics['rpe_trans']:.6f}\nRPE_rot {metrics['rpe_rot']:.6f}\n")
        print(f"[pose complete] {name}: {metrics}", flush=True)
    return out
