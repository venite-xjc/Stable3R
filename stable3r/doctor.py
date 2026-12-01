"""Non-inference installation checks with actionable errors."""
import importlib
import importlib.metadata
import json
import sys


def doctor(*, weights=None, require_cuda_rope=False):
    result = {"python": sys.version.split()[0], "packages": {}, "errors": []}
    for name, module in [("torch", "torch"), ("torchvision", "torchvision"),
                         ("numpy", "numpy"), ("scipy", "scipy"), ("Pillow", "PIL"),
                         ("opencv-python", "cv2"),
                         ("safetensors", "safetensors"), ("huggingface-hub", "huggingface_hub"),
                         ("PyYAML", "yaml"), ("open3d", "open3d")]:
        try:
            importlib.import_module(module)
            result["packages"][name] = importlib.metadata.version(name)
        except (ImportError, OSError, RuntimeError) as exc:
            result["errors"].append(f"{name}: {type(exc).__name__}; reinstall the documented dependencies")
    if "torch" in result["packages"]:
        import torch
        result["cuda_available"] = torch.cuda.is_available()
        result["torch_cuda"] = torch.version.cuda
        if not result["cuda_available"]:
            result["errors"].append("CUDA is unavailable; paper inference/evaluation requires an NVIDIA CUDA GPU")
        else:
            result["gpu"] = torch.cuda.get_device_name(0)
            result["bf16_supported"] = torch.cuda.is_bf16_supported()
            if not result["bf16_supported"]:
                result["errors"].append("Default BF16 requires an Ampere-or-newer GPU; FP16 is a separate non-paper setting")
        from .models._vendor_guard import ensure_release_vendor_packages
        try:
            ensure_release_vendor_packages()
        except RuntimeError as exc:
            result["errors"].append(str(exc))
        try:
            from pi3.models.curope import cuRoPE2D
            result["cuda_rope"] = cuRoPE2D.__name__
        except (ImportError, OSError, RuntimeError) as exc:
            result["cuda_rope"] = False
            if require_cuda_rope:
                result["errors"].append(f"CUDA RoPE unavailable ({type(exc).__name__}); build pi3/models/curope first")
    if weights:
        from .provenance import resolve_checkpoint, file_hash
        from .weights import CHECKPOINT_SHA256
        try:
            path = resolve_checkpoint(weights)
            actual = file_hash(path)
            result["checkpoint_sha256"] = actual
            if actual != CHECKPOINT_SHA256:
                result["errors"].append("Checkpoint differs from the released paper checkpoint")
        except (OSError, ValueError) as exc:
            result["errors"].append(f"Checkpoint: {exc}")
    print(json.dumps(result, indent=2))
    return 1 if result["errors"] else 0
