"""Model adapters with explicit external repository and checkpoint configuration."""

from __future__ import annotations

from .base import Adapter, PredictionBatch, import_factory


ADAPTER_SUPPORT = {
    "streamvggt": "implemented: official cached streaming inference",
    "framevggt": "implemented: official StreamVGGT with paper frame-level memory bridge",
    "vggt": "implemented: official forward or legacy inference interface",
    "cut3r": "implemented: upstream ARCroco3DStereo recurrent forward",
    "ttt3r": "implemented: upstream ARCroco3DStereo with TTT3R update",
    "longstream": "implemented: upstream keyframe refresh inference",
    "lingbotmap": "implemented: upstream streaming depth with public benchmark C2W convention",
    "infinitevggt": "implemented: upstream token-budget streaming",
    "ovggt": "implemented: upstream token-budget streaming",
}


def _token_baseline_options(options, defaults):
    """Preserve explicit constructor settings and require retained predictions."""
    model_options = dict(options.pop("model_options", {}) or {})
    for key, default in defaults.items():
        if key in options:
            if key in model_options:
                raise ValueError(f"Configure {key!r} either at model level or in model_options, not both")
            model_options[key] = options.pop(key)
        elif default is not None:
            model_options.setdefault(key, default)
    inference_options = dict(options.pop("inference_options", {}) or {})
    if inference_options.get("cache_results", True) is not True:
        raise ValueError("Reconstruction evaluation requires cache_results=True; use a separate efficiency runner to discard predictions")
    inference_options.setdefault("cache_results", True)
    return model_options, inference_options


def create_adapter(name: str, *, repo_root=None, weights=None, factory=None, **options) -> Adapter:
    """Construct a built-in adapter or an explicitly configured third-party factory.

    External factories receive ``repo_root``, ``weights`` and all model options.
    Their object implements ``predict(views) -> PredictionBatch``.
    """
    normalized = name.lower().replace("-", "").replace("_", "").replace("*", "")
    aliases = {"streamvggtferm": "framevggt", "lingbot": "lingbotmap"}
    normalized = aliases.get(normalized, normalized)
    if factory:
        adapter = import_factory(factory)(repo_root=repo_root, weights=weights, **options)
        if not callable(getattr(adapter, "predict", None)):
            raise TypeError("External factory must return an object with predict(views)")
        return adapter
    if normalized in ADAPTER_SUPPORT and (repo_root is None or weights is None):
        raise ValueError(f"{name} requires explicit repo_root and weights")
    if normalized in {"streamvggt", "framevggt", "vggt", "infinitevggt", "ovggt"}:
        if repo_root is None or weights is None:
            raise ValueError(f"{name} requires explicit repo_root and weights")
        from .streamvggt import StreamVGGTAdapter

        if normalized == "infinitevggt":
            optional_defaults = {
                "prune_camera_tokens": True, "prune_register_tokens": True,
                "prune_patch_tokens": True, "only_prune_camera_tokens": False,
            }
            model_options, inference_options = _token_baseline_options(
                options, {"total_budget": 1200000, **{key: None for key in optional_defaults}},
            )
            options.setdefault("point_source", "depth")
            options.setdefault("reset_auxiliary_state", True)
            return StreamVGGTAdapter(
                repo_root=repo_root, weights=weights, package="streamvggt",
                display_name="InfiniteVGGT", model_options=model_options,
                optional_model_defaults=optional_defaults,
                inference_options=inference_options, **options,
            )
        if normalized == "ovggt":
            model_options, inference_options = _token_baseline_options(
                options, {"total_budget": 200000, "camera_budget": 384},
            )
            return StreamVGGTAdapter(
                repo_root=repo_root, weights=weights, package="ovggt", model_class_name="OVGGT",
                display_name="OVGGT", model_options=model_options,
                inference_options=inference_options, **options,
            )
        return StreamVGGTAdapter(
            repo_root=repo_root,
            weights=weights,
            memory=normalized == "framevggt",
            package="vggt" if normalized == "vggt" else "streamvggt",
            **options,
        )
    if normalized in {"cut3r", "ttt3r", "longstream", "lingbotmap"}:
        from .external_models import LingBotMapAdapter, LongStreamAdapter, RecurrentCrocoAdapter

        classes = {"longstream": LongStreamAdapter, "lingbotmap": LingBotMapAdapter}
        if normalized in {"cut3r", "ttt3r"}:
            return RecurrentCrocoAdapter(repo_root=repo_root, weights=weights, variant=normalized, **options)
        return classes[normalized](repo_root=repo_root, weights=weights, **options)
    raise ValueError(f"Unknown adapter {name!r}; available names: {', '.join(ADAPTER_SUPPORT)}")


__all__ = ["Adapter", "PredictionBatch", "ADAPTER_SUPPORT", "create_adapter"]
