import os
import cv2
import json
import time
import shutil
import torch

import gemini_agent
import opencv_tools

# ---------------------------------
# ENV CHECK
# ---------------------------------
if torch.cuda.is_available():
    print(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ Running on CPU")

# ---------------------------------
# CONFIG
# ---------------------------------
USER_PROMPT = "emulate nigh environment"

INPUT_IMAGE_PATH = "images/kid.jpg"
OUTPUT_DIR = "images/output"

MAX_ITERATIONS = 5
VLM_PREVIEW_WIDTH = 256

# ---------------------------------
# TOOLBOX (SAFE + CREATIVE)
# ---------------------------------
TOOLBOX = {
    # Global / safe tools
    "adjust_exposure": opencv_tools.adjust_exposure,
    "adjust_contrast": opencv_tools.adjust_contrast,
    "adjust_highlights": opencv_tools.adjust_highlights,
    "adjust_shadows": opencv_tools.adjust_shadows,
    "adjust_whites": opencv_tools.adjust_whites,
    "adjust_blacks": opencv_tools.adjust_blacks,
    "adjust_temp_tint": opencv_tools.adjust_temp_tint,
    "adjust_saturation": opencv_tools.adjust_saturation,
    "adjust_vibrance": opencv_tools.adjust_vibrance,
    "adjust_color_mixer": opencv_tools.adjust_color_mixer,
}

SAFE_ORDER = [
    "adjust_exposure",
    "adjust_contrast",
    "adjust_highlights",
    "adjust_shadows",
    "adjust_whites",
    "adjust_blacks",
    "adjust_temp_tint",
    "adjust_saturation",
    "adjust_vibrance",
    "adjust_color_mixer",
]

# ---------------------------------
# SETUP OUTPUT DIR
# ---------------------------------
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

original_copy_path = os.path.join(OUTPUT_DIR, "00_original.jpg")
shutil.copy(INPUT_IMAGE_PATH, original_copy_path)

original_image = cv2.imread(original_copy_path)
if original_image is None:
    raise RuntimeError("❌ Failed to read original image")

# ---------------------------------
# UTILITIES
# ---------------------------------
def make_vlm_preview(path, width=256):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f"Could not read image: {path}")
    h, w = img.shape[:2]
    if w > width:
        scale = width / w
        img = cv2.resize(img, (width, int(h * scale)), interpolation=cv2.INTER_AREA)
    preview_path = path.replace(".jpg", "_preview.jpg")
    cv2.imwrite(preview_path, img)
    return preview_path


def clamp_params(params):
    """Defensive clamping before OpenCV ops."""
    def c(v, mn, mx, d):
        try:
            return max(mn, min(mx, float(v)))
        except:
            return d

    out = {}

    out["adjust_exposure"] = {"value": c(params.get("adjust_exposure", {}).get("value", 0), -50, 50, 0)}
    out["adjust_contrast"] = {"value": c(params.get("adjust_contrast", {}).get("value", 1), 0.5, 1.5, 1)}
    out["adjust_highlights"] = {"value": c(params.get("adjust_highlights", {}).get("value", 0), -50, 50, 0)}
    out["adjust_shadows"] = {"value": c(params.get("adjust_shadows", {}).get("value", 0), -50, 50, 0)}
    out["adjust_whites"] = {"value": c(params.get("adjust_whites", {}).get("value", 0), -50, 50, 0)}
    out["adjust_blacks"] = {"value": c(params.get("adjust_blacks", {}).get("value", 0), -50, 50, 0)}

    tt = params.get("adjust_temp_tint", {})
    out["adjust_temp_tint"] = {
        "temp": c(tt.get("temp", 0), -50, 50, 0),
        "tint": c(tt.get("tint", 0), -50, 50, 0),
    }

    out["adjust_saturation"] = {"scale": c(params.get("adjust_saturation", {}).get("scale", 1), 0.5, 1.5, 1)}
    out["adjust_vibrance"] = {"strength": c(params.get("adjust_vibrance", {}).get("strength", 0), 0, 1, 0)}

    mixer = params.get("adjust_color_mixer", {})
    clean_mixer = {}
    for ch in ["red", "orange", "yellow", "green", "cyan", "blue", "purple"]:
        cfg = mixer.get(ch, {})
        clean_mixer[ch] = {
            "hue_shift": int(c(cfg.get("hue_shift", 0), -179, 179, 0)),
            "sat_scale": c(cfg.get("sat_scale", 1), 0.8, 1.2, 1),
            "lum_scale": c(cfg.get("lum_scale", 1), 0.8, 1.2, 1),
        }
    out["adjust_color_mixer"] = clean_mixer

    return out


def apply_panel_to_original(original, panel):
    """CRITICAL: Always apply to ORIGINAL image."""
    img = original.copy()
    panel = clamp_params(panel)

    for tool in SAFE_ORDER:
        try:
            img = TOOLBOX[tool](img, **panel[tool])
        except Exception as e:
            print(f"⚠️ Tool failed: {tool} → {e}")

    return img


# ---------------------------------
# INITIAL PREVIEW FOR MODEL
# ---------------------------------
vlm_preview_path = make_vlm_preview(original_copy_path, VLM_PREVIEW_WIDTH)

history = []

# ---------------------------------
# MAIN ITERATION LOOP
# ---------------------------------
print("\n🚀 PhotoArtAgent started")
print(f"Prompt: {USER_PROMPT}\n")

final_image_path = None

for i in range(1, MAX_ITERATIONS + 1):
    print(f"\n--- ITERATION {i}/{MAX_ITERATIONS} ---")
    t0 = time.time()

    response = gemini_agent.get_next_step(
        user_prompt=USER_PROMPT,
        original_image_path=vlm_preview_path,
        history=history,
    )

    with open(os.path.join(OUTPUT_DIR, f"response_{i:02d}.json"), "w") as f:
        json.dump(response, f, indent=2)

    params = response.get("parameters", {})
    reason = response.get("reason", "no reason")
    status = response.get("status", "in_progress")

    print(f"Status: {status}")
    print(f"Reason: {reason}")

    # 🔴 APPLY TO ORIGINAL (NOT STACKED)
    out_img = apply_panel_to_original(original_image, params)

    out_path = os.path.join(OUTPUT_DIR, f"{i:02d}_final.jpg")
    cv2.imwrite(out_path, out_img)

    preview_path = make_vlm_preview(out_path, VLM_PREVIEW_WIDTH)

    history.append({
        "iteration": i,
        "parameters": params,
        "image_path": preview_path,
        "reason": reason,
    })

    final_image_path = out_path
    print(f"Saved → {out_path}")
    print(f"Time: {time.time() - t0:.2f}s")

    if status == "satisfactory":
        print("✅ Agent marked result satisfactory. Stopping.")
        break

# ---------------------------------
# DONE
# ---------------------------------
print("\n✅ PROCESS COMPLETE")
print(f"Final image: {final_image_path}")
print(f"All outputs saved in: {OUTPUT_DIR}")
