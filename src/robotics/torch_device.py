import torch


def pick_device(label="torch"):
    """Use the first CUDA GPU when torch can see one, otherwise the CPU (and say why)."""
    if torch.cuda.is_available():
        print(f"[{label}] Using GPU: {torch.cuda.get_device_name(0)} "
              f"(torch {torch.__version__}, CUDA {torch.version.cuda})")
        return "cuda:0"

    if torch.version.cuda is None:
        reason = "this torch build has no CUDA support (CPU-only wheel)"
    else:
        reason = (f"torch was built for CUDA {torch.version.cuda} but cannot use this GPU. "
                  "On a Jetson that usually means a desktop/server torch wheel instead of NVIDIA's JetPack build")
    print(f"[{label}] WARNING: running on CPU, {reason}. torch {torch.__version__}")
    return "cpu"
