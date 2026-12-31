# 20 fps is a local experimental sampling rate. Reference videos keep their own clock.
GENERATION_FPS = (12.5, 20.0, 25.0)


def integrated_cuda(device):
    """NVIDIA integrated GPUs allocate from system RAM, including GB10."""
    import torch
    if torch.device(device).type != "cuda" or torch.version.hip:
        return False
    props = torch.cuda.get_device_properties(device)
    if hasattr(props, "is_integrated"):
        return bool(props.is_integrated)
    return (props.major, props.minor) == (12, 1)


def cuda_device_fault(exc):
    """Context failures can surface in a later, unrelated optional kernel."""
    message = str(exc).lower()
    return any(reason in message for reason in (
        "illegal memory access", "device-side assert", "misaligned address",
        "unspecified launch failure", "device has been lost", "context is destroyed"))


def allow_pinned_memory(device):
    # Standalone checks must not import ComfyUI or initialize another device.
    import sys
    mm = sys.modules.get("comfy.model_management")
    return not getattr(mm, "DISABLE_PINNED_MEMORY", False) and not integrated_cuda(device)


def turing(device):
    """Turing can store BF16 data but cannot run native BF16 tensor-core GEMMs."""
    import torch
    return (torch.device(device).type == "cuda" and not torch.version.hip
            and torch.cuda.get_device_capability(device) == (7, 5))


def compute_dtype(device):
    import torch
    return torch.float16 if turing(device) else torch.bfloat16


def audio_stats_path(root):
    from pathlib import Path
    root = Path(root)
    name = "audio_latent_stats.safetensors"
    if (root / name).is_file():
        return root / name
    # The published W4A8 repository keeps this tiny file next to w4a8_sharded.
    if root.name.casefold() == "w4a8_sharded" and (root.parent / name).is_file():
        return root.parent / name
    raise FileNotFoundError(f"Missing {name} in {root}. For w4a8_sharded it can also sit beside the folder.")

