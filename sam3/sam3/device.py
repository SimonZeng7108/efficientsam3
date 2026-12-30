"""Device utilities for cross-platform support (CUDA, MPS, CPU)."""

import torch


def get_device() -> torch.device:
    """Return the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_autocast_device_type(device) -> str:
    """Return a device type string suitable for ``torch.autocast``.

    Returns the device type directly for CUDA and MPS (both support
    ``torch.autocast``). Falls back to ``"cpu"`` for other devices.
    """
    device_type = device.type if isinstance(device, torch.device) else device
    if device_type in ("cuda", "mps"):
        return device_type
    return "cpu"


def get_autocast_dtype(device) -> torch.dtype:
    """Return a suitable autocast dtype for the given device.

    CUDA supports bfloat16; MPS requires float16; CPU uses bfloat16.
    """
    device_type = device.type if isinstance(device, torch.device) else device
    if device_type == "mps":
        return torch.float16
    return torch.bfloat16


def synchronize_device(device) -> None:
    """Synchronize asynchronous device execution for accurate timing (CUDA/MPS)."""
    device_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device_type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def get_device_memory_stats(device) -> dict:
    """Return memory usage statistics in bytes across CUDA, MPS, and CPU."""
    device_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    if device_type == "cuda" and torch.cuda.is_available():
        return {
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        }
    if device_type == "mps" and torch.backends.mps.is_available():
        allocated = int(torch.mps.current_allocated_memory()) if hasattr(torch.mps, "current_allocated_memory") else 0
        driver = int(torch.mps.driver_allocated_memory()) if hasattr(torch.mps, "driver_allocated_memory") else allocated
        return {
            "allocated_bytes": allocated,
            "reserved_bytes": driver,
            "peak_allocated_bytes": max(allocated, driver),
        }
    try:
        import psutil

        rss = int(psutil.Process().memory_info().rss)
    except (ImportError, OSError):
        rss = 0
    return {
        "allocated_bytes": rss,
        "reserved_bytes": rss,
        "peak_allocated_bytes": rss,
    }
