"""Explicit, checksum-verified download of the paper checkpoint."""
from pathlib import Path

REPO_ID = "venite/Stable3R"
FILENAME = "pytorch_model.bin"
CHECKPOINT_SHA256 = "47a5afa5c1fa61c89ab5843261a453259d676f932bf60b616f80d2000ac47567"


def download_weights(output="weights/Stable3R", *, revision="main"):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    from .provenance import file_hash

    try:
        hf_hub_download(
            repo_id=REPO_ID, filename="config.json", revision=revision,
            local_dir=str(Path(output).expanduser()),
        )
    except EntryNotFoundError:
        pass
    path = Path(hf_hub_download(
        repo_id=REPO_ID, filename=FILENAME, revision=revision,
        local_dir=str(Path(output).expanduser()),
    ))
    actual = file_hash(path)
    if actual != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: expected {CHECKPOINT_SHA256}, got {actual}")
    print(f"Verified Stable3R checkpoint: {path}")
    return path
