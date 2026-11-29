"""Monocular depth estimation with Intel MiDaS."""
import cv2
import numpy as np


_CACHE = {}


def _load(model_type, device):
    import torch

    if model_type not in _CACHE:
        model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True).to(device).eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        _CACHE[model_type] = (model, transforms)
    return _CACHE[model_type]


def estimate_depth(image_bgr, model_type="DPT_Large", near=1.0, far=10.0):
    """Predict a *relative* depth map from a single RGB image.

    MiDaS outputs inverse relative depth (larger value = closer). We flip it so
    that larger value = farther, and rescale to [near, far] pseudo-metres.
    The scale is NOT metric; it is only consistent within one image.

    Returns a float32 array of shape (H, W) matching the input image.
    """
    import torch  # lazy import so other modules work without torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    midas, transforms = _load(model_type, device)
    transform = (
        transforms.small_transform
        if model_type == "MiDaS_small"
        else transforms.dpt_transform
    )

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    batch = transform(rgb).to(device)

    with torch.no_grad():
        pred = midas(batch)
        # Resize prediction back to the original image resolution
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    inv = pred.cpu().numpy().astype(np.float32)
    inv = (inv - inv.min()) / (inv.max() - inv.min() + 1e-8)  # 0 (far) .. 1 (near)
    return near + (far - near) * (1.0 - inv)
