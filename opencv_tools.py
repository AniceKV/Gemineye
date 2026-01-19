import cv2
import numpy as np
import torch

# Check GPU availability
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_GPU = torch.cuda.is_available()

if USE_GPU:
    print(f"✅ GPU acceleration enabled: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ GPU not available, using CPU")

def _to_tensor(image):
    """Convert OpenCV image (BGR) to PyTorch tensor on GPU if available."""
    if USE_GPU:
        # Convert BGR to RGB and normalize to [0, 1]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).float() / 255.0
        return tensor.to(DEVICE).permute(2, 0, 1)  # HWC -> CHW
    return image

def _from_tensor(tensor_or_image):
    """Convert PyTorch tensor back to OpenCV image (BGR)."""
    if USE_GPU and isinstance(tensor_or_image, torch.Tensor):
        # CHW -> HWC, denormalize, RGB -> BGR
        img = tensor_or_image.permute(1, 2, 0).cpu().numpy()
        img = (img * 255.0).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return tensor_or_image

# --- 1. Light Adjustments ---

def adjust_exposure(image, value=0.0):
    """
    Adjusts the overall exposure (brightness).
    value: float, -50.0 to 50.0.
    """
    if USE_GPU:
        tensor = _to_tensor(image)
        # Add brightness (value normalized to [0, 1])
        tensor = tensor + (value / 255.0)
        tensor = torch.clamp(tensor, 0, 1)
        return _from_tensor(tensor)
    return cv2.convertScaleAbs(image, alpha=1.0, beta=value)

def adjust_contrast(image, value=1.0):
    """
    Adjusts the overall contrast.
    value: float, 0.5 to 1.5.
    """
    if USE_GPU:
        tensor = _to_tensor(image)
        # Contrast adjustment: (pixel - 0.5) * value + 0.5
        tensor = (tensor - 0.5) * value + 0.5
        tensor = torch.clamp(tensor, 0, 1)
        return _from_tensor(tensor)
    return cv2.convertScaleAbs(image, alpha=value, beta=0)

def _adjust_masked(image, value, threshold, mode):
    """Helper function for highlights/shadows/whites/blacks."""
    if USE_GPU:
        tensor = _to_tensor(image)
        # Convert to HSV-like representation
        # For simplicity, use luminance: 0.299*R + 0.587*G + 0.114*B
        r, g, b = tensor[0], tensor[1], tensor[2]

        # Create mask
        threshold_norm = threshold / 255.0
        if mode == 'highlight':
            mask = (r > threshold_norm).float()
        elif mode == 'shadow':
            mask = (r < threshold_norm).float()

        # Apply adjustment to all channels
        adjustment = (value / 255.0) * mask.unsqueeze(0)
        tensor = tensor + adjustment
        tensor = torch.clamp(tensor, 0, 1)
        return _from_tensor(tensor)
    else:
        # CPU fallback (original code)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        if mode == 'highlight':
            mask = cv2.threshold(v, threshold, 255, cv2.THRESH_BINARY)[1]
        elif mode == 'shadow':
            mask = cv2.threshold(v, threshold, 255, cv2.THRESH_BINARY_INV)[1]
        v_float = v.astype(np.float32)
        v_float[mask > 0] += value
        v = np.clip(v_float, 0, 255).astype(np.uint8)
        final_hsv = cv2.merge((h, s, v))
        return cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)

def adjust_highlights(image, value=-10.0):
    """
    Adjusts the brightness of the brightest parts.
    value: float, -50.0 to 50.0. (Negative recovers, positive brightens)
    """
    return _adjust_masked(image, value, 200, 'highlight')

def adjust_shadows(image, value=10.0):
    """
    Adjusts the brightness of the darkest parts.
    value: float, -50.0 to 50.0. (Positive lifts, negative darkens)
    """
    return _adjust_masked(image, value, 80, 'shadow')

def adjust_whites(image, value=0.0):
    """
    Adjusts the white clipping point.
    value: float, -50.0 to 50.0.
    """
    return _adjust_masked(image, value, 230, 'highlight')

def adjust_blacks(image, value=0.0):
    """
    Adjusts the black clipping point.
    value: float, -50.0 to 50.0.
    """
    return _adjust_masked(image, value, 40, 'shadow')


# --- 2. Color Adjustments ---

def adjust_temp_tint(image, temp=0.0, tint=0.0):
    """
    Adjusts Color Temperature (Blue-Yellow) and Tint (Green-Magenta).
    temp: float, -50.0 to 50.0. (>0 Yellow, <0 Blue)
    tint: float, -50.0 to 50.0. (>0 Magenta, <0 Green)
    """
    if USE_GPU:
        tensor = _to_tensor(image)
        # Convert RGB to LAB-like adjustment
        # Simplified: adjust blue-yellow (temp) and green-magenta (tint)
        r, g, b = tensor[0], tensor[1], tensor[2]

        # Temperature: adjust blue-yellow balance
        temp_adj = temp / 255.0
        b = torch.clamp(b - temp_adj * 0.5, 0, 1)  # Cooler (more blue)
        r = torch.clamp(r + temp_adj * 0.3, 0, 1)  # Warmer (more yellow)

        # Tint: adjust green-magenta balance
        tint_adj = tint / 255.0
        g = torch.clamp(g - tint_adj * 0.5, 0, 1)  # Less green
        r = torch.clamp(r + tint_adj * 0.3, 0, 1)  # More magenta

        tensor = torch.stack([r, g, b])
        return _from_tensor(tensor)
    else:
        # CPU fallback (original code)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        a_float = a.astype(np.float32) + tint
        a = np.clip(a_float, 0, 255).astype(np.uint8)
        b_float = b.astype(np.float32) + temp
        b = np.clip(b_float, 0, 255).astype(np.uint8)
        final_lab = cv2.merge((l, a, b))
        return cv2.cvtColor(final_lab, cv2.COLOR_LAB2BGR)

def adjust_saturation(image, scale=1.0):
    """
    Adjusts color saturation uniformly.
    scale: float, 0.5 to 1.5. (1.0 is neutral)
    """
    if USE_GPU:
        tensor = _to_tensor(image)
        # Convert to grayscale and blend
        r, g, b = tensor[0], tensor[1], tensor[2]
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        # Apply saturation
        r = gray + (r - gray) * scale
        g = gray + (g - gray) * scale
        b = gray + (b - gray) * scale
        tensor = torch.stack([r, g, b])
        tensor = torch.clamp(tensor, 0, 1)
        return _from_tensor(tensor)
    else:
        # CPU fallback (original code)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        s_float = s.astype(np.float32)
        s_float *= scale
        s = np.clip(s_float, 0, 255).astype(np.uint8)
        final_hsv = cv2.merge((h, s, v))
        return cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)

def adjust_vibrance(image, strength=0.5):
    """
    Adjusts saturation, affecting less-saturated colors more.
    strength: float, 0.0 to 1.0.
    """
    if USE_GPU:
        tensor = _to_tensor(image)
        r, g, b = tensor[0], tensor[1], tensor[2]
        gray = 0.299 * r + 0.587 * g + 0.114 * b

        # Calculate saturation per pixel
        sat = torch.sqrt((r - gray)**2 + (g - gray)**2 + (b - gray)**2)
        sat_norm = sat / (torch.max(sat) + 1e-6)

        # Vibrance mask: stronger for less saturated pixels
        vibrance_mask = 1.0 - sat_norm

        # Apply adjustment
        scale = 1.0 + strength * vibrance_mask
        r = gray + (r - gray) * scale
        g = gray + (g - gray) * scale
        b = gray + (b - gray) * scale

        tensor = torch.stack([r, g, b])
        tensor = torch.clamp(tensor, 0, 1)
        return _from_tensor(tensor)
    else:
        # CPU fallback (original code)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        s_float = s.astype(np.float32) / 255.0
        vibrance_mask = 1.0 - s_float
        s_change = strength * vibrance_mask * s_float * 255.0
        s_new = s.astype(np.float32) + s_change
        s = np.clip(s_new, 0, 255).astype(np.uint8)
        final_hsv = cv2.merge((h, s, v))
        return cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)


# --- 3. Color Mixer (HSL) ---
def adjust_color_mixer(
    image,
    red=None,
    orange=None,
    yellow=None,
    green=None,
    cyan=None,
    blue=None,
    purple=None
):
    """
    Adjusts the Hue, Saturation, and Luminance for multiple color channels at once.
    Each channel argument is optional, and should be a dict:
       { "hue_shift": int, "sat_scale": float, "lum_scale": float }
    Example:
       adjust_color_mixer(image, red={"hue_shift":5, "sat_scale":1.1}, blue={"lum_scale":0.9})
    """
    params = {
        "red": red,
        "orange": orange,
        "yellow": yellow,
        "green": green,
        "cyan": cyan,
        "blue": blue,
        "purple": purple
    }

    # GPU path — reuse your original code but apply loop
    if USE_GPU:
        tensor = _to_tensor(image)
        r, g, b = tensor[0], tensor[1], tensor[2]

        # Convert RGB → simplified hue
        max_val = torch.max(torch.stack([r, g, b]), dim=0)[0]
        min_val = torch.min(torch.stack([r, g, b]), dim=0)[0]
        delta = max_val - min_val
        h = torch.zeros_like(r)
        mask_r = (max_val == r) & (delta != 0)
        mask_g = (max_val == g) & (delta != 0)
        mask_b = (max_val == b) & (delta != 0)
        h[mask_r] = (((g[mask_r] - b[mask_r]) / (delta[mask_r] + 1e-6)) % 6) / 6.0
        h[mask_g] = (((b[mask_g] - r[mask_g]) / (delta[mask_g] + 1e-6)) + 2) / 6.0
        h[mask_b] = (((r[mask_b] - g[mask_b]) / (delta[mask_b] + 1e-6)) + 4) / 6.0
        h = h * 180.0

        ranges = {
            'red': (h <= 10) | (h >= 170),
            'orange': (h >= 11) & (h <= 25),
            'yellow': (h >= 26) & (h <= 34),
            'green': (h >= 35) & (h <= 85),
            'cyan': (h >= 86) & (h <= 100),
            'blue': (h >= 101) & (h <= 130),
            'purple': (h >= 131) & (h <= 169)
        }

        # Loop for each requested color channel
        for channel, cfg in params.items():
            if cfg is None:
                continue
            mask = ranges[channel]

            hue_shift = cfg.get("hue_shift", 0)
            sat_scale = cfg.get("sat_scale", 1.0)
            lum_scale = cfg.get("lum_scale", 1.0)

            hue_shift_norm = hue_shift / 180.0
            if hue_shift_norm != 0:
                angle = hue_shift_norm * 2 * 3.14159
                cos_a, sin_a = torch.cos(angle), torch.sin(angle)
                r_new = r * cos_a - g * sin_a
                g_new = r * sin_a + g * cos_a
                r = torch.where(mask, r_new, r)
                g = torch.where(mask, g_new, g)

            gray = 0.299 * r + 0.587 * g + 0.114 * b
            r = torch.where(mask, gray + (r - gray) * sat_scale * lum_scale, r)
            g = torch.where(mask, gray + (g - gray) * sat_scale * lum_scale, g)
            b = torch.where(mask, gray + (b - gray) * sat_scale * lum_scale, b)

        tensor = torch.stack([r, g, b])
        tensor = torch.clamp(tensor, 0, 1)
        return _from_tensor(tensor)

    # CPU path
    hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
    h, l, s = cv2.split(hls)

    ranges = {
        'red': (h <= 10) | (h >= 170),
        'orange': (h >= 11) & (h <= 25),
        'yellow': (h >= 26) & (h <= 34),
        'green': (h >= 35) & (h <= 85),
        'cyan': (h >= 86) & (h <= 100),
        'blue': (h >= 101) & (h <= 130),
        'purple': (h >= 131) & (h <= 169)
    }

    for channel, cfg in params.items():
        if cfg is None:
            continue
        mask = ranges[channel]

        hue_shift = cfg.get("hue_shift", 0)
        sat_scale = cfg.get("sat_scale", 1.0)
        lum_scale = cfg.get("lum_scale", 1.0)

        h_float = h.astype(np.float32)
        h_float[mask] = (h_float[mask] + hue_shift) % 180
        h = h_float.astype(np.uint8)

        s_float = s.astype(np.float32)
        s_float[mask] *= sat_scale
        s = np.clip(s_float, 0, 255).astype(np.uint8)

        l_float = l.astype(np.float32)
        l_float[mask] *= lum_scale
        l = np.clip(l_float, 0, 255).astype(np.uint8)

    final_hls = cv2.merge((h, l, s))
    return cv2.cvtColor(final_hls, cv2.COLOR_HLS2BGR)

