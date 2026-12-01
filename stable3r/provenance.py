"""Content identities for checkpoints, configurations and release code."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform


def external_code_identity(repo_root: str | Path) -> dict:
    """Fingerprint external source, including local edits and non-Git clones.

    Includes source-file contents and local edits alongside the Git revision.
    """
    import os
    import subprocess
    root = Path(repo_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    excluded = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                ".venv", "venv", "node_modules", "build", "dist"}
    artifacts = {"outputs", "output", "checkpoints", "ckpts", "ckpt", "weights", "data", "datasets"}
    suffixes = {".py", ".cpp", ".cu", ".c", ".h", ".hpp", ".yaml", ".yml", ".json"}
    source_files = []
    for folder, directories, filenames in os.walk(root, followlinks=False):
        ignored = excluded | artifacts if Path(folder) == root else excluded
        directories[:] = sorted(name for name in directories if name not in ignored)
        for name in sorted(filenames):
            path = Path(folder) / name
            if path.suffix in suffixes and path.is_file():
                source_files.append(path)
    if not source_files:
        raise ValueError(f"No external source files found under {root}")
    digest = hashlib.sha256()
    for path in sorted(source_files):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    revision, dirty = None, None
    try:
        command = ["git", "-c", f"safe.directory={root}", "-C", str(root)]
        revision = subprocess.run(command + ["rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(command + ["status", "--porcelain", "--untracked-files=normal"],
                                    capture_output=True, text=True, check=True, timeout=10).stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    return {"revision": revision, "dirty_checkout": dirty,
            "source_sha256": digest.hexdigest(), "source_file_count": len(source_files),
            "source_scope": "source/config files excluding datasets, outputs, weights and build directories"}


def resolve_model_execution(model: str, options: dict, *, device=None, precision=None) -> tuple[str, str]:
    """CLI overrides local options, then explicit family defaults are applied."""
    effective_precision = precision or options.get("precision") or ("fp32" if model in {"cut3r", "ttt3r"} else "bf16")
    if effective_precision not in {"bf16", "fp16", "fp32"}:
        raise ValueError("Model precision must be bf16, fp16 or fp32")
    if model in {"cut3r", "ttt3r"} and effective_precision != "fp32":
        raise ValueError("Audited CUT3R/TTT3R inference disables AMP; use precision=fp32")
    return str(device or options.get("device") or "cuda"), effective_precision


def referenced_config_identity(options: dict) -> dict[str, str]:
    """Hash explicit config files even when they live outside the model checkout."""
    result = {}
    def visit(value, key):
        if isinstance(value, dict):
            for name, child in value.items():
                visit(child, f"{key}.{name}" if key else str(name))
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, f"{key}[{index}]")
        elif isinstance(value, (str, Path)):
            path = Path(value).expanduser()
            if path.suffix.lower() in {".yaml", ".yml", ".json", ".toml"} and path.is_file():
                result[key] = file_hash(path)
    visit(options, "")
    return result


def device_identity(device: str) -> dict:
    import torch
    selected = torch.device(device)
    result = {"requested": str(selected), "type": selected.type}
    if selected.type == "cuda":
        properties = torch.cuda.get_device_properties(selected)
        result.update(name=properties.name, compute_capability=[properties.major, properties.minor],
                      total_memory_bytes=properties.total_memory)
    return result


def input_tensor_identity(views) -> str:
    """Hash evaluated CPU input tensor shapes, dtypes and contents."""
    import torch
    digest = hashlib.sha256()
    for index, view in enumerate(views):
        digest.update(str(index).encode() + b"\0")
        for key, value in sorted(view.items()):
            if not isinstance(value, torch.Tensor):
                continue
            tensor = value.detach().cpu().contiguous()
            digest.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}".encode() + b"\0")
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


SEMANTIC_INPUT_IDENTITY_METHOD = "preprocessed_cpu_tensor_bytes_excluding_rng_v2"


def semantic_input_tensor_identity(views) -> str:
    """Hash every input tensor except the legacy dataset's RNG audit token.

    The versioned identity covers RGB, depth, camera, GT and mask tensors;
    ``view['rng']`` is loader bookkeeping.
    """
    return input_tensor_identity([{key: value for key, value in view.items() if key != "rng"}
                                  for view in views])


def input_file_identity(paths, gt_path) -> str:
    """Hash selected pose RGB files and the actual GT files read by the evaluator."""
    gt = Path(gt_path)
    gt_files = sorted(gt.glob("*.cam")) if gt.is_dir() else [gt]
    if not gt_files:
        raise ValueError(f"No Sintel GT camera files under {gt}")
    digest = hashlib.sha256()
    for kind, files in (("rgb", [Path(path) for path in paths]), ("gt", gt_files)):
        for index, path in enumerate(files):
            digest.update(f"{kind}:{index}:{path.name}".encode() + b"\0")
            digest.update(file_hash(path).encode() + b"\0")
    return digest.hexdigest()


def canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_checkpoint(path: str | Path) -> Path:
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        candidates = [p for p in (path / "pytorch_model.bin", path / "model.safetensors") if p.is_file()]
        if len(candidates) != 1:
            raise ValueError("Checkpoint directory needs exactly one supported model file; otherwise pass a file")
        path = candidates[0]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def numerical_settings() -> dict:
    import torch
    return {"cuda_runtime": torch.version.cuda,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def apply_numerical_settings(settings: dict) -> None:
    """Apply configured numerical settings to the current process."""
    import torch
    allowed = {"float32_matmul_precision", "matmul_allow_tf32", "cudnn_allow_tf32"}
    if set(settings) - allowed:
        raise ValueError(f"Unsupported numerical settings: {set(settings) - allowed}")
    if "float32_matmul_precision" in settings:
        torch.set_float32_matmul_precision(settings["float32_matmul_precision"])
    if "matmul_allow_tf32" in settings:
        torch.backends.cuda.matmul.allow_tf32 = settings["matmul_allow_tf32"]
    if "cudnn_allow_tf32" in settings:
        torch.backends.cudnn.allow_tf32 = settings["cudnn_allow_tf32"]


def checkpoint_hash(path: str | Path, cache_directory: str | Path) -> str:
    """Hash once per unchanged checkpoint, with a cross-process file lock.

    The cache records resolved path, size, inode and nanosecond modification time.
    Changing any of them forces a fresh content read. It accelerates repeated
    dataset runs of the same multi-gigabyte checkpoint on network storage.
    """
    import fcntl
    path = Path(path).resolve()
    info = path.stat()
    identity = {"path": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns,
                "device": info.st_dev, "inode": info.st_ino}
    directory = Path(cache_directory)
    directory.mkdir(parents=True, exist_ok=True)
    key = canonical_hash(str(path))
    record = directory / (key + ".json")
    with (directory / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if record.is_file():
            cached = json.loads(record.read_text())
            if cached.get("identity") == identity:
                return cached["sha256"]
        value = file_hash(path)
        write_json(record, {"identity": identity, "sha256": value})
        return value


def code_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for folder in ("stable3r", "pi3", "castle"):
        for path in sorted(p for p in (root / folder).rglob("*")
                           if p.suffix in {".py", ".cpp", ".cu", ".h", ".hpp"}):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def versions() -> dict[str, str]:
    packages = ("torch", "torchvision", "triton", "numpy", "scipy", "open3d", "Pillow", "opencv-python", "safetensors")
    result = {"python": platform.python_version()}
    for name in packages:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def write_json(path: str | Path, payload: object) -> None:
    import os
    import uuid
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n")
    temporary.replace(path)
