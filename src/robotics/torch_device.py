import os

import torch

# set ROBOT_TORCH_DEVICE=cpu (or cuda:0) to skip the automatic choice
DEVICE_ENV = "ROBOT_TORCH_DEVICE"

_checked = {}


def _gpu_really_works():
    """
    torch.cuda.is_available() only says a GPU exists. A torch build for other GPUs (for example the
    PyPI/pytorch.org ARM wheels on a Jetson Orin, compute capability 8.7) still says True, then
    fails on the first real kernel. So run a tiny real computation and see if it works.
    """
    if "ok" not in _checked:
        try:
            x = torch.randn(16, 16, device="cuda:0")
            y = torch.nn.functional.relu(x @ x).sum()
            torch.cuda.synchronize()
            _checked["ok"], _checked["error"] = bool(torch.isfinite(y).item()), None
        except Exception as e:  # "no kernel image is available for execution on the device" and friends
            _checked["ok"], _checked["error"] = False, str(e).splitlines()[0]
    return _checked["ok"], _checked["error"]


def pick_device(label="torch"):
    """Use the first CUDA GPU when torch can actually run on it, otherwise the CPU (and say why)."""
    forced = os.environ.get(DEVICE_ENV)
    if forced:
        print(f"[{label}] Using {forced} ({DEVICE_ENV} is set)")
        return forced

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        ok, error = _gpu_really_works()
        if ok:
            print(f"[{label}] Using GPU: {name} (torch {torch.__version__}, CUDA {torch.version.cuda})")
            return "cuda:0"
        print(f"[{label}] WARNING: running on CPU. torch sees the GPU ({name}, compute capability "
              f"{major}.{minor}) but this torch build can't run on it: {error}. "
              f"torch {torch.__version__} was built for {', '.join(torch.cuda.get_arch_list()) or 'unknown'}. "
              "On a Jetson, install NVIDIA's JetPack build of torch to use the GPU")
        return "cpu"

    if torch.version.cuda is None:
        reason = "this torch build has no CUDA support (CPU-only wheel)"
    else:
        reason = (f"torch was built for CUDA {torch.version.cuda} but cannot use this GPU. "
                  "On a Jetson that usually means a desktop/server torch wheel instead of NVIDIA's JetPack build")
    print(f"[{label}] WARNING: running on CPU, {reason}. torch {torch.__version__}")
    return "cpu"
