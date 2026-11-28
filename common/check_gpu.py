"""
Verify that PyTorch with CUDA is installed and the NVIDIA GPU is accessible.

Exits with a non-zero status code and a clear error message if CUDA is not
available, so the pipeline never silently falls back to CPU.
"""

# --- Block 1: Imports ---
import sys
import torch


# --- Block 2: CUDA availability & device inspection ---
def check_gpu() -> None:
    """Print PyTorch/CUDA build details, verify GPU visibility, and run a test op."""
    print(f"PyTorch version     : {torch.__version__}")
    print(f"CUDA build version  : {torch.version.cuda}")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available      : {cuda_available}")

    # Fail loudly instead of silently falling back to slow CPU execution.
    if not cuda_available:
        print(
            "\nERROR: CUDA is not available to PyTorch.\n"
            "Possible causes:\n"
            "  1. NVIDIA driver/library version mismatch (check `nvidia-smi`).\n"
            "  2. CPU-only PyTorch was installed instead of a CUDA wheel.\n"
            "  3. System needs a reboot after an NVIDIA driver update.\n"
            "Stopping instead of falling back to CPU.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Query hardware name and total VRAM (converted from bytes to GiB) for device 0.
    device_idx = 0
    gpu_name = torch.cuda.get_device_name(device_idx)
    props = torch.cuda.get_device_properties(device_idx)
    total_vram_gb = props.total_memory / (1024 ** 3)

    print(f"GPU device          : {gpu_name}")
    print(f"Total VRAM          : {total_vram_gb:.2f} GB")

    # --- Block 3: End-to-end CUDA kernel smoke test ---
    # Allocate two 2x2 tensors directly in GPU VRAM and multiply them to prove kernels execute.
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda")
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device="cuda")
    c = torch.matmul(a, b)
    # Wait for asynchronous CUDA stream completion before reading the scalar result back to CPU.
    torch.cuda.synchronize()
    print(f"GPU test matmul sum : {c.sum().item():.1f} (expected 134.0)")
    print("GPU check PASSED.")


if __name__ == "__main__":
    check_gpu()
