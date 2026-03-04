import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


# ---------------------------
# Bicubic interpolation core
# ---------------------------

def cubic_kernel(t: np.ndarray, a: float = -0.5) -> np.ndarray:
    """
    Keys cubic convolution kernel.
    a = -0.5 is a common bicubic choice.
    """
    t = np.abs(t)
    w = np.zeros_like(t, dtype=np.float64)

    mask1 = (t <= 1)
    mask2 = (t > 1) & (t < 2)

    w[mask1] = (a + 2) * t[mask1]**3 - (a + 3) * t[mask1]**2 + 1
    w[mask2] = a * t[mask2]**3 - 5*a * t[mask2]**2 + 8*a * t[mask2] - 4*a
    return w


def _reflect_index(i: int, n: int) -> int:
    """Reflect padding index into [0, n-1]."""
    if n <= 1:
        return 0
    while i < 0 or i >= n:
        if i < 0:
            i = -i - 1
        else:
            i = 2*n - i - 1
    return i


def bicubic_resize_2x(img: np.ndarray, a: float = -0.5) -> np.ndarray:
    """
    Bicubic upsample by exactly 2x in each spatial dimension.
    Supports:
      - 2D grayscale: (H, W)
      - 3D multi-channel: (H, W, C)

    Returns float64 array with shape (2H, 2W) or (2H, 2W, C)
    """
    if img.ndim == 2:
        img_in = img[..., None]  # (H, W, 1)
    elif img.ndim == 3:
        img_in = img
    else:
        raise ValueError("img must be 2D (H,W) or 3D (H,W,C)")

    img_in = img_in.astype(np.float64)
    H, W, C = img_in.shape
    scale = 2
    outH, outW = H * scale, W * scale
    out = np.zeros((outH, outW, C), dtype=np.float64)

    for oy in range(outH):
        y = (oy + 0.5) / scale - 0.5
        y0 = int(np.floor(y))
        dy = y - y0
        ys = [y0 - 1, y0, y0 + 1, y0 + 2]
        wy = cubic_kernel(np.array([dy + 1, dy, 1 - dy, 2 - dy]), a=a)

        for ox in range(outW):
            x = (ox + 0.5) / scale - 0.5
            x0 = int(np.floor(x))
            dx = x - x0
            xs = [x0 - 1, x0, x0 + 1, x0 + 2]
            wx = cubic_kernel(np.array([dx + 1, dx, 1 - dx, 2 - dx]), a=a)

            w2 = wy[:, None] * wx[None, :]  # (4,4)

            patch = np.zeros((4, 4, C), dtype=np.float64)
            for j, yy in enumerate(ys):
                ry = _reflect_index(yy, H)
                for i, xx in enumerate(xs):
                    rx = _reflect_index(xx, W)
                    patch[j, i, :] = img_in[ry, rx, :]

            out[oy, ox, :] = (patch * w2[:, :, None]).sum(axis=(0, 1))

    if img.ndim == 2:
        return out[..., 0]
    return out


# ---------------------------
# Metrics
# ---------------------------

def rmse(x: np.ndarray, xhat: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    xhat = np.asarray(xhat, dtype=np.float64)
    if x.shape != xhat.shape:
        raise ValueError(f"Shape mismatch: {x.shape} vs {xhat.shape}")
    return float(np.sqrt(np.mean((x - xhat) ** 2)))


def peak_vector_rmse(x: np.ndarray, xhat: np.ndarray) -> float:
    """
    Peak Vector RMSE (VRMSE_max):
    - For each pixel, treat channels as a vector and compute its L2 norm error
    - Return the maximum over all pixels
    For grayscale (2D), this becomes max absolute error.
    """
    x = np.asarray(x, dtype=np.float64)
    xhat = np.asarray(xhat, dtype=np.float64)
    if x.shape != xhat.shape:
        raise ValueError(f"Shape mismatch: {x.shape} vs {xhat.shape}")

    err = x - xhat
    if err.ndim == 2:
        return float(np.max(np.abs(err)))
    elif err.ndim == 3:
        per_pixel = np.sqrt(np.sum(err**2, axis=2))
        return float(np.max(per_pixel))
    else:
        raise ValueError("x must be 2D or 3D")


# ---------------------------
# Main demo pipeline
# ---------------------------

def main():
    # 1) Put your image in the SAME folder as this script.
    #    Change the filename below if needed:
    image_path = "test.jpeg"  # <- rename to match your file

    # 2) Load -> grayscale (2D)
    img = Image.open(image_path).convert("L")

    # 3) Resize to manageable "ground truth" resolution (512x512)
    gt_img = img.resize((512, 512), Image.BICUBIC)
    gt = np.array(gt_img, dtype=np.float64)

    # 4) Downsample by 2 to simulate low-res (256x256)
    lr_img = gt_img.resize((256, 256), Image.BICUBIC)
    lr = np.array(lr_img, dtype=np.float64)

    # 5) Bicubic upsample back to 512x512 using YOUR implementation
    up = bicubic_resize_2x(lr)

    # 6) Metrics vs "ground truth"
    print("Shapes:")
    print("  Ground truth:", gt.shape)
    print("  Low-res:", lr.shape)
    print("  Upscaled:", up.shape)
    print()
    print("RMSE:", rmse(gt, up))
    print("Peak Vector RMSE:", peak_vector_rmse(gt, up))

    # 7) Save output image
    up_uint8 = np.clip(up, 0, 255).astype(np.uint8)
    Image.fromarray(up_uint8).save("upscaled_bicubic.png")
    print("\nSaved: upscaled_bicubic.png")

    # 8) Visualize side-by-side
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.title("Ground Truth (512x512)")
    plt.imshow(gt, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Low-Res (256x256)")
    plt.imshow(lr, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Bicubic Upscaled (512x512)")
    plt.imshow(up, cmap="gray")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()