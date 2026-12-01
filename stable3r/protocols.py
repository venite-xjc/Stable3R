"""Locate bundled protocols and resolve explicit per-model legacy settings."""
from pathlib import Path
import sys


def resource_path(name):
    path = Path(name).expanduser()
    if path.is_file():
        return path.resolve()
    if path.is_absolute():
        raise FileNotFoundError(path)
    root = Path(__file__).resolve().parents[1]
    for candidate in (root / path, Path(sys.prefix) / "share" / "stable3r" / path):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot find resource {name}; pass its explicit path")


def protocol_path(name):
    if str(name) in {"sparse", "mid", "long", "pose"}:
        name = f"configs/protocols/{name}.yaml"
    elif str(name) in {"paper/sparse", "paper/mid", "paper/long", "paper/pose"}:
        name = f"configs/protocols/{name}.yaml"
    return resource_path(name)


def dataset_settings(protocol, model, dataset):
    """Resolve dataset settings and per-model protocol overrides."""
    sampling = protocol["sampling"]
    overrides = protocol.get("model_dataset_overrides", {}).get(model, {}).get(dataset, {})
    max_frames = overrides.get("max_frames", sampling["max_frames"])
    if max_frames is not None and (isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 0):
        raise ValueError("max_frames must be nonnegative or null; zero/null means uncapped")
    alignment = overrides.get("alignment", protocol["evaluation"].get("alignment", "sim3_icp"))
    if alignment not in {"sim3_icp", "icp_only"}:
        raise ValueError(f"unsupported point-cloud alignment {alignment!r}")
    return {"max_frames": max_frames, "alignment": alignment}


def validate_reconstruction_protocol(protocol):
    if not isinstance(protocol, dict):
        raise ValueError("Reconstruction protocol must be a mapping")
    for key in ("sampling", "memory", "evaluation"):
        if not isinstance(protocol.get(key), dict):
            raise ValueError(f"Reconstruction protocol.{key} must be a mapping")
    sampling = protocol["sampling"]
    strides = sampling.get("stride", {})
    if (sampling.get("strategy") != "legacy_stride" or not isinstance(strides, dict) or not strides
            or any(type(value) is not int or value < 1 for value in strides.values())):
        raise ValueError("Reconstruction sampling requires legacy_stride and positive integer strides")
    for dataset in strides:
        dataset_settings(protocol, "stable3r", dataset)
    evaluation = protocol["evaluation"]
    if evaluation.get("crop_size", 224) != 224 or evaluation.get("downsample", False):
        raise ValueError("Only the audited center-224, non-downsampled evaluator is supported")
    if evaluation.get("aggregation", "scene_macro_average") != "scene_macro_average":
        raise ValueError("Only equal-weight scene aggregation is supported")
    if protocol["memory"]["mode"] not in {"full", "frame_retention", "bounded"}:
        raise ValueError("Unsupported memory mode")
    if type(evaluation.get("icp_threshold")) not in {int, float} or not 0 < evaluation["icp_threshold"] < float("inf"):
        raise ValueError("ICP threshold must be finite and positive")
    if protocol["memory"]["mode"] != "full":
        from .models import MemoryConfig
        memory = protocol["memory"]
        MemoryConfig(mid_mem=memory["mid_mem"], sparse_mem=memory["sparse_mem"],
                     recent_mem=memory.get("recent_mem", 0), anchor_gap_G=memory.get("anchor_gap", 50),
                     tau_phi=memory.get("tau_phi", 0), tau_nu=memory.get("tau_nu", 0),
                     anchor_policy=memory.get("anchor_policy", "incremental"),
                     mid_policy=memory.get("mid_policy", "global_rebuild"))


def validate_pose_protocol(protocol):
    """Validate sampling, full-memory inference and pose metric settings."""
    if not isinstance(protocol, dict):
        raise ValueError("Pose protocol must be a mapping")
    for key in ("sampling", "memory", "evaluation"):
        if not isinstance(protocol.get(key), dict):
            raise ValueError(f"Pose protocol.{key} must be a mapping")
    sampling = protocol["sampling"]
    if sampling.get("strategy") != "legacy_preprocessed_sequences":
        raise ValueError("Pose sampling.strategy must be legacy_preprocessed_sequences")
    strides = sampling.get("stride", {})
    if not isinstance(strides, dict) or not strides or set(strides) - {"sintel", "tum", "scannet"}:
        raise ValueError("Pose sampling.stride must name sintel, tum and/or scannet")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in strides.values()):
        raise ValueError("Pose sampling.stride values must be positive integers")
    maximum = sampling.get("max_frames", 250)
    if maximum is not None and (isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 0):
        raise ValueError("Pose sampling.max_frames must be nonnegative or null (zero/null is uncapped)")
    source_counts = sampling.get("expected_source_frames", {})
    if not isinstance(source_counts, dict) or set(source_counts) - set(strides):
        raise ValueError("Pose expected_source_frames must refer only to configured datasets")
    for name, values in source_counts.items():
        if (not isinstance(values, list) or not values
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 3 for value in values)):
            raise ValueError(f"Pose expected_source_frames.{name} must contain integer counts >=3")
    scene_lists = sampling.get("scene_ids", {})
    if not isinstance(scene_lists, dict) or set(scene_lists) - set(strides):
        raise ValueError("Pose scene_ids must refer only to configured datasets")
    for name, values in scene_lists.items():
        if (not isinstance(values, list) or not values
                or any(not isinstance(scene, str) or scene in {"", ".", ".."}
                       or "/" in scene or "\\" in scene for scene in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"Pose scene_ids.{name} must contain unique plain scene names")
    if protocol.get("memory", {}).get("mode") != "full":
        raise ValueError("Only audited pose memory.mode=full is supported; bounded memory is a separate protocol")
    evaluation = protocol.get("evaluation", {})
    expected = {
        "ate": {"alignment": "sim3", "relation": "translation_part", "statistic": "rmse"},
        "rpe": {"alignment": "sim3", "delta": 1, "delta_unit": "frames", "all_pairs": True,
                "relative_delta_tolerance": 0.01},
        "timestamp_rule": "legacy_equal_length_replacement",
        "aggregation": "scene_macro_average",
    }
    for key, value in expected.items():
        if evaluation.get(key) != value:
            raise ValueError(f"Unsupported pose evaluation.{key}: the audited evaluator requires {value!r}")
    rpe = evaluation["rpe"]
    if type(rpe["delta"]) is not int or type(rpe["all_pairs"]) is not bool:
        raise ValueError("Pose RPE delta must be integer 1 and all_pairs must be boolean true")
    if set(evaluation) - set(expected):
        raise ValueError(f"Unsupported pose evaluation fields: {sorted(set(evaluation) - set(expected))}")
