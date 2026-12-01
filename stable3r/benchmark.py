"""Explicit single-model, single-protocol reconstruction benchmark."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
import yaml

from .provenance import (apply_numerical_settings, canonical_hash, checkpoint_hash, code_hash,
                         device_identity, external_code_identity, input_tensor_identity, numerical_settings,
                         referenced_config_identity, resolve_checkpoint,
                         resolve_model_execution, semantic_input_tensor_identity,
                         SEMANTIC_INPUT_IDENTITY_METHOD, versions, write_json)
from .protocols import dataset_settings, protocol_path, validate_reconstruction_protocol


def read_yaml(path):
    with Path(path).open() as source:
        return yaml.safe_load(source)


def _to_device(views, device):
    # Move only tensors needed for inference and geometric evaluation. Frame
    # labels remain host strings, exactly as in the original evaluator.
    return [{key: value.to(device) if isinstance(value, torch.Tensor) else value
             for key, value in view.items()} for view in views]


def resume_frame_manifests_match(saved, current):
    """Compare saved/current frame manifests using versioned tensor identities."""
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False
    for manifest in (saved, current):
        total = manifest.get("input_sha256")
        if not isinstance(total, str) or not re.fullmatch(r"[0-9a-f]{64}", total):
            return False
        if manifest.get("input_identity_method") != "preprocessed_cpu_tensor_bytes":
            return False
    semantic_fields = ("semantic_input_sha256", "semantic_input_identity_method")
    has_semantic = any(key in manifest for manifest in (saved, current) for key in semantic_fields)
    if has_semantic:
        for manifest in (saved, current):
            semantic = manifest.get("semantic_input_sha256")
            if (not isinstance(semantic, str) or not re.fullmatch(r"[0-9a-f]{64}", semantic)
                    or manifest.get("semantic_input_identity_method") != SEMANTIC_INPUT_IDENTITY_METHOD):
                return False
        saved = {key: value for key, value in saved.items() if key != "input_sha256"}
        current = {key: value for key, value in current.items() if key != "input_sha256"}
    # Dict equality conflates True/1 and 1/1.0. Manifests are JSON evidence;
    # compare their strict canonical representation without default=str or NaN.
    try:
        return (json.dumps(saved, sort_keys=True, separators=(",", ":"), allow_nan=False)
                == json.dumps(current, sort_keys=True, separators=(",", ":"), allow_nan=False))
    except (TypeError, ValueError):
        return False


class Stable3RAdapter:
    resolution = (504, 280)

    def __init__(self, options, memory, device, precision):
        from .models import load_stable3r
        self.device = torch.device(device)
        self.precision = precision
        self.options = options
        self.memory = memory
        self.model = load_stable3r(options["weights"], self.device,
                                  backend=options.get("backend", "reference"),
                                  lookahead_window=int(options.get("lookahead_window", 100)))
        if (self.device.type == "cuda" and options.get("require_cuda_rope", True)
                and type(self.model.rope).__name__ != "cuRoPE2D"):
            raise RuntimeError("Paper reproduction requires compiled CUDA RoPE; see README installation. "
                               "Set require_cuda_rope: false only for an explicitly different experiment.")

    @torch.no_grad()
    def predict(self, views):
        from .evaluation import points_to_predictions
        from .models import MemoryConfig, infer
        images = torch.stack([v["img"] for v in views], dim=1)
        images = ((images + 1.0) * 0.5).clamp(0, 1)
        frames = [images[:, i].contiguous() for i in range(images.shape[1])]
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[self.precision]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        mem = self.memory
        mode = "full" if mem["mode"] == "full" else "bounded"
        config = None if mode == "full" else MemoryConfig(
            mid_mem=int(mem["mid_mem"]), sparse_mem=int(mem["sparse_mem"]),
            recent_mem=int(mem["recent_mem"]), anchor_gap_G=int(mem["anchor_gap"]),
            tau_phi=float(mem["tau_phi"]), tau_nu=float(mem["tau_nu"]),
            anchor_policy=mem["anchor_policy"], mid_policy=mem["mid_policy"])
        result, memory_stats = infer(
            self.model, frames, memory_mode=mode, memory=config,
            autocast_dtype=None if self.precision == "fp32" else dtype,
            return_cache_stats=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        return points_to_predictions(result["points"]), views, {
            "elapsed_s": elapsed, "fps": len(views) / elapsed,
            "point_source": "point_head", "pose_convention": "C2W",
            "memory": self.memory, "memory_stats": memory_stats,
            "rope_implementation": type(self.model.rope).__name__,
            "returned_rgb_range": "minus_one_to_one",
        }


def run_benchmark(args):
    from .evaluation import (evaluate_saved_pointcloud, frame_manifest, load_dataset,
                             prepare_pointcloud_payload, save_pointcloud_payload,
                             summarize_scene_metrics)
    local = read_yaml(args.config)
    protocol = read_yaml(protocol_path(args.protocol))
    validate_reconstruction_protocol(protocol)
    apply_numerical_settings(protocol.get("numerics", {}))
    if protocol["sampling"]["strategy"] != "legacy_stride":
        raise ValueError("unsupported frame selection; provide an audited named protocol")
    datasets = [name.strip().lower() for name in args.datasets.split(",") if name.strip()]
    if not datasets or len(set(datasets)) != len(datasets) or any(name not in protocol["sampling"]["stride"] for name in datasets):
        raise ValueError("dataset is not defined in this protocol")
    if args.model == "framevggt" and protocol["memory"]["mode"] == "full":
        raise ValueError("FrameVGGT* requires explicit frame-retention memory; use StreamVGGT for full cache")
    model_key = "streamvggt" if args.model == "framevggt" else args.model
    options = dict(local["models"][model_key])
    options.update(protocol.get("model_options", {}).get(args.model, {}))
    args.device, args.precision = resolve_model_execution(
        args.model, options, device=args.device, precision=args.precision)
    weights = resolve_checkpoint(options["weights"])
    options["weights"] = str(weights)
    print(f"[identity] verifying checkpoint {weights.name}", flush=True)
    checkpoint_sha = checkpoint_hash(weights, Path(args.output) / ".checkpoint_hashes")
    print(f"[identity] sha256={checkpoint_sha}", flush=True)
    experiment = {
        "model": args.model, "protocol": protocol,
        "model_options": options, "checkpoint_sha256": checkpoint_sha,
        "precision": args.precision, "code_sha256": code_hash(),
        "environment": versions(),
        "partial_max_scenes": args.max_scenes,
        "cli_resolution_wh": list(args.resolution) if args.resolution else None,
        "dataset_roots": {name: str(Path(local["datasets"][name]).expanduser().resolve()) for name in datasets},
        "numerical_settings": numerical_settings(),
        "external_source": external_code_identity(options["repo_root"]) if args.model != "stable3r" else None,
        "execution_device": device_identity(args.device),
        "referenced_configs": referenced_config_identity(options),
    }
    experiment_id = canonical_hash(experiment)
    experiment["experiment_id"] = experiment_id
    out = Path(args.output).expanduser().resolve() / args.model / protocol["id"]
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "run.json"
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text())
        if not args.resume:
            raise FileExistsError(f"output already has a run; use --resume or a new --output: {out}")
        if previous.get("experiment_id") != experiment_id:
            raise ValueError("resume fingerprint differs (checkpoint/protocol/code/environment/options)")
    write_json(manifest_path, experiment)
    memory = dict(protocol["memory"])
    if args.model == "stable3r":
        adapter = Stable3RAdapter(options, memory, args.device, args.precision)
    else:
        from .adapters import create_adapter
        extra = {key: value for key, value in options.items()
                 if key not in {"weights", "repo_root", "device", "precision"}}
        if args.model == "framevggt":
            extra.update(memory_mid=memory.get("mid_mem", 16), memory_sparse=memory.get("sparse_mem", 4),
                         memory_recent=memory.get("recent_mem", 0), anchor_gap=memory.get("anchor_gap", 50),
                         tau_phi=memory.get("tau_phi", 0), tau_nu=memory.get("tau_nu", 0))
        adapter = create_adapter(args.model, repo_root=options.get("repo_root"), weights=str(weights),
                                 device=args.device, precision=args.precision, **extra)
    resolution = tuple(args.resolution) if args.resolution else tuple(getattr(adapter, "resolution", (518, 392)))
    failures = []
    pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) if args.workers else None
    try:
        for name in datasets:
            root = local["datasets"][name]
            settings = dataset_settings(protocol, args.model, name)
            dataset = load_dataset(name, root, resolution,
                                   protocol["sampling"]["stride"][name], settings["max_frames"])
            selected = list(range(len(dataset)))
            if args.max_scenes:
                selected = selected[:args.max_scenes]
            dataset_out = out / name
            dataset_out.mkdir(exist_ok=True)
            pending, completed, scene_ids = {}, [], []
            def collect(result, scene_id, frame_info):
                result["scene_id"] = scene_id
                result["frame_manifest"] = frame_info
                result["experiment_id"] = experiment_id
                write_json(dataset_out / (scene_id.replace("/", "_") + ".metrics.json"), result)
                completed.append(result)
                print(f"[metrics] {name}/{scene_id}: {result['line']}", flush=True)
            for index in selected:
                views = default_collate([dataset[index]])
                frame_info = frame_manifest(views)
                frame_info.update(input_sha256=input_tensor_identity(views),
                                  input_identity_method="preprocessed_cpu_tensor_bytes",
                                  semantic_input_sha256=semantic_input_tensor_identity(views),
                                  semantic_input_identity_method=SEMANTIC_INPUT_IDENTITY_METHOD)
                scene_id = frame_info["scene_id"]
                scene_ids.append(scene_id)
                stem = scene_id.replace("/", "_")
                metric_path = dataset_out / (stem + ".metrics.json")
                if args.resume and metric_path.is_file():
                    old = json.loads(metric_path.read_text())
                    if (old.get("experiment_id") != experiment_id
                            or not resume_frame_manifests_match(old.get("frame_manifest"), frame_info)):
                        raise ValueError(f"stale scene result for {name}/{scene_id}")
                    completed.append(old)
                    continue
                views = _to_device(views, args.device)
                prediction = adapter.predict(views)
                if hasattr(prediction, "preds"):
                    preds, predicted_views, metadata = prediction.preds, prediction.views, prediction.metadata
                else:
                    preds, predicted_views, metadata = prediction
                payload = prepare_pointcloud_payload(predicted_views, preds,
                                                     protocol={**protocol, "effective_settings": settings},
                                                     rgb_range=metadata.get("returned_rgb_range", "minus_one_to_one"))
                # The adapter may change only the RGB range in its returned
                # views. Keep the dataset-side identity used for resume checks.
                payload["frame_manifest"] = frame_info
                npy = dataset_out / (stem + ".npy")
                save_pointcloud_payload(npy, payload)
                write_json(dataset_out / (stem + ".inference.json"), metadata)
                print(f"[inference] {name} {index+1}/{len(selected)} {scene_id} frames={len(views)} fps={metadata.get('fps')}", flush=True)
                kwargs = dict(npy_path=str(npy), save_path=str(dataset_out), scene_id=scene_id,
                              threshold=protocol["evaluation"]["icp_threshold"], write_aligned=True,
                              kdtree_workers=args.kdtree_workers, alignment=settings["alignment"])
                if pool:
                    pending[pool.submit(evaluate_saved_pointcloud, **kwargs)] = (scene_id, frame_info)
                else:
                    collect(evaluate_saved_pointcloud(**kwargs), scene_id, frame_info)
                # Persist finished CPU results during inference rather than
                # keeping every completed metric only in a future until the
                # last GPU scene. This also makes an interrupted run resumable.
                for future in list(pending):
                    if future.done():
                        done_scene, done_frames = pending.pop(future)
                        collect(future.result(), done_scene, done_frames)
                del payload, views, preds, predicted_views, prediction
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            for future in as_completed(pending):
                scene_id, frame_info = pending[future]
                try:
                    collect(future.result(), scene_id, frame_info)
                except Exception as exc:
                    failures.append({"dataset": name, "scene_id": scene_id, "error": repr(exc)})
                    write_json(out / "failures.json", failures)
                    raise RuntimeError(f"pointcloud evaluation failed for {name}/{scene_id}") from exc
            summary = summarize_scene_metrics(completed)
            summary.update(dataset=name, model=args.model, protocol=protocol["id"], experiment_id=experiment_id,
                           expected_scene_count=len(selected), complete=len(completed)==len(selected),
                           partial=bool(args.max_scenes), scenes=scene_ids,
                           effective_settings=settings,
                           actual_frames={r["scene_id"]:r["frame_manifest"]["frame_count"] for r in completed})
            write_json(dataset_out / "summary.json", summary)
            lines = [r["line"] for r in sorted(completed, key=lambda r:r["scene_id"])]
            lines.append("mean: " + " | ".join(f"{k}: {v:.6f}" for k,v in summary["metrics"].items()))
            (dataset_out / "logs_all.txt").write_text("\n".join(lines) + "\n")
            print(f"[complete] {name}: {summary}", flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True)
    return out
