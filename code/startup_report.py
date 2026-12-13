"""Startup report: free space, cache paths in effect, temp-on-D test."""
import envguard  # noqa: F401  (must be first)

import os

import diskguard


def main() -> None:
    fs = diskguard.check("startup")
    print(f"Free space: {fs}")
    print("Cache/temp paths in effect (process-local):")
    for k, v in envguard.APPLIED.items():
        print(f"  {k} = {v}")
    for note in envguard.check_activate_script():
        print("  activate check:", note)
    name = envguard.verify_temp_on_d()
    print(f"Temp test: wrote and deleted {name} -> on D: OK")
    import torch

    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
    x = torch.randn(1000, 1000, device="cuda")
    print("cuda matmul ok:", float((x @ x).abs().mean()) > 0)
    print("CUDA_CACHE_PATH =", os.environ["CUDA_CACHE_PATH"])


if __name__ == "__main__":
    main()
