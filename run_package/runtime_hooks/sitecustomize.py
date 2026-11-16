"""Opt-in PyTorch allocator cap for package-launched generator processes only."""
import os
if os.environ.get("SAFESG_ALLOCATOR_CAP_GIB"):
    try:
        import torch
        total = torch.cuda.get_device_properties(0).total_memory
        cap = float(os.environ["SAFESG_ALLOCATOR_CAP_GIB"]) * 1024**3
        if not 0 < cap < total:
            raise RuntimeError("Generator cap must leave device memory headroom")
        torch.cuda.set_per_process_memory_fraction(cap / total, 0)
    except Exception as exc:
        # Python otherwise prints and ignores sitecustomize failures.
        import sys
        print(f"MEMORY CAP FAILED: {exc}", file=sys.stderr, flush=True)
        os._exit(78)
