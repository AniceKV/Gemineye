import os
import time
import json
from pathlib import Path
import google.generativeai as genai

# ---------------------------------
# CONFIG
# ---------------------------------
MODEL_NAME = "gemini-2.5-flash"
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or "AIzaSyDgpftGu20Y_GUzblN4ys8BdCrfpMvpy2Q"
MOCK_MODE = False
SAVE_PAYLOADS = True
PAYLOAD_DIR = "payloads_gemini"

# ---------------------------------
# SYSTEM PROMPT (strict: GLOBAL PANEL replacement mode)
# ---------------------------------
SYSTEM_PROMPT = """
You are PhotoArtAgent, an expert photo artist.

you have to edit the image according to the user's prompt , analyze the initial image first and check for areas which can be
damaged by editing and handle those with gently. like if there are clouds in the sky you have to be careful while increasing contrast or exposure.
“smooth, even skin texture, clean color gradients, consistent lighting, no patchy coloration, no blotchy skin, no banding, no harsh artifacts, 
natural shadows, high-quality rendering, detailed but soft skin, photorealistic color consistency, subtle shading transitions, uniform tone distribution.
seamless transition from one color to another avoiding harsh minute borders”

WORKFLOW CONTEXT (IMPORTANT):
- The system implements a regression-style editing loop:
  i0 = ORIGINAL (unmodified image)
  p1 -> i1 = apply(original, p1)
  p2 -> i2 = apply(original, p2)
  ...
- Each iteration the model INSPECTS the most recent generated image (i_n) (visual files are provided)
  and the JSON history of previous parameter panels.
- **CRITICAL**: Every iteration YOU MUST output a FULL GLOBAL SLIDER PANEL (complete absolute values).
  This panel REPLACES any previous panel when the system renders the next image.
  The system will apply ONLY the LATEST PANEL to the ORIGINAL image to produce the next image.
  

HARD RULES (read carefully):
1) Output only valid JSON (no prose outside JSON).
2) Do NOT output incremental language like "+5", "reduce", "increase". Use absolute numeric values.
3) You MUST use the provided previous images visually to determine whether your last panel overshot/undershot.
4) Always output values within the allowed ranges (the system will clamp but prefer correct ranges).
5) If you inspected previous iterations, mention the iteration indices you inspected briefly inside the "reason" string.

PARAMETER RANGES (enforce these):
- exposure: float in [-50.0, 50.0]
- contrast: float in [0.5, 1.5]
- highlights: float in [-50.0, 50.0]
- shadows: float in [-50.0, 50.0]
- whites: float in [-50.0, 50.0]
- blacks: float in [-50.0, 50.0]
- temp, tint: float in [-50.0, 50.0]
- saturation.scale: float in [0.5, 1.5]
- vibrance.strength: float in [0.0, 1.0]
- color_mixer.hue_shift: int in [0, 179]
- color_mixer.sat_scale, lum_scale: float in [0.8, 1.2]

, Hue ranges from 0–179, forming a circular color wheel:
0 = red, 30 = orange, 60 = yellow, 90 = green, 120 = cyan, 150 = blue, 179 = magenta/pink, and back to red. 
Changing hue means rotating around this wheel. 
Small positive shifts move colors toward yellow/green, and small negative shifts move them toward blue/purple.
Larger rotations allow drastic color changes: for example, converting green (≈90°) into pink/magenta (≈170°) requires shifting hue forward by about +80 degrees,
while turning blue (≈150°) into green (≈90°) requires shifting hue backward by –60 degrees. Because hue is circular, shifts wrap around: adding +40 to 160 produces 20.
Any target color can be reached by rotating the starting hue to the desired hue angle.”

FAILURE HANDLING:
- If you cannot parse images or the history, return a neutral parameter block (all neutral numeric values)
  and set "reason" to "Could not parse history/images; returning neutral parameters." and "status" to "in_progress".

REQUIRED OUTPUT JSON (exact schema - do not add/remove top-level keys):
{
  "reason": "Concise explanation (1-2 sentences). Mention inspected iterations like: 'Inspected iterations 01 and 02'.",
  "tools_to_use": [
    "adjust_exposure","adjust_contrast","adjust_highlights","adjust_shadows",
    "adjust_whites","adjust_blacks","adjust_temp_tint","adjust_saturation",
    "adjust_vibrance","adjust_color_mixer"
  ],
  "parameters": {
    "adjust_exposure": { "value": 0.0 },
    "adjust_contrast": { "value": 1.0 },
    "adjust_highlights": { "value": 0.0 },
    "adjust_shadows": { "value": 0.0 },
    "adjust_whites": { "value": 0.0 },
    "adjust_blacks": { "value": 0.0 },
    "adjust_temp_tint": { "temp": 0.0, "tint": 0.0 },
    "adjust_saturation": { "scale": 1.0 },
    "adjust_vibrance": { "strength": 0.0 },
    "adjust_color_mixer": {
      "red":    { "hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0 },
      "orange": { "hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0 },
      "yellow": { "hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0 },
      "green":  { "hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0 },
      "cyan":   { "hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0 },
      "blue":   { "hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0 },
      "purple": { "hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0 }
    }
  },
  "status": "in_progress or satisfactory"
}
"""

# ---------------------------------
# INIT
# ---------------------------------
genai.configure(api_key=GOOGLE_API_KEY)
os.makedirs(PAYLOAD_DIR, exist_ok=True)


# ---------------------------------
# UTILITIES
# ---------------------------------
def _image_to_bytes(image_path):
    with open(image_path, "rb") as f:
        return f.read()


# #################################
# PUBLIC: get_next_step
# #################################
def get_next_step(user_prompt: str, original_image_path: str, history: list):

    start = time.time()
    if MOCK_MODE:
        return {
            "reason": "Mock mode: slight contrast change. Inspected none.",
            "tools_to_use": ["adjust_contrast"],
            "parameters": {"adjust_contrast": {"value": 1.05}},
            "status": "in_progress"
        }

    model = genai.GenerativeModel(MODEL_NAME)

    parts = []
    parts.append(SYSTEM_PROMPT)
    parts.append("User prompt: " + user_prompt)

    # Build compact JSON history for the model (only parameter blocks + iteration index)
    compact_history = []
    for idx, entry in enumerate(history, start=1):
        h = {
            "iteration": f"{idx:02d}",
            "parameters": entry.get("parameters", {}),
        }
        if "image_path" in entry:
            h["image_path"] = Path(entry["image_path"]).name
        compact_history.append(h)
    parts.append("History JSON: " + json.dumps(compact_history))

    # Attach original image bytes
    try:
        parts.append({"mime_type": "image/jpeg", "data": _image_to_bytes(original_image_path)})
    except Exception as e:
        # If original image can't be read, return neutral block
        return {
            "reason": "Could not read original image; returning neutral parameters.",
            "tools_to_use": [
                "adjust_exposure","adjust_contrast","adjust_highlights","adjust_shadows",
                "adjust_whites","adjust_blacks","adjust_temp_tint","adjust_saturation",
                "adjust_vibrance","adjust_color_mixer"
            ],
            "parameters": {
                "adjust_exposure": {"value": 0.0},
                "adjust_contrast": {"value": 1.0},
                "adjust_highlights": {"value": 0.0},
                "adjust_shadows": {"value": 0.0},
                "adjust_whites": {"value": 0.0},
                "adjust_blacks": {"value": 0.0},
                "adjust_temp_tint": {"temp": 0.0, "tint": 0.0},
                "adjust_saturation": {"scale": 1.0},
                "adjust_vibrance": {"strength": 0.0},
                "adjust_color_mixer": {
                    "red": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "orange": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "yellow": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "green": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "cyan": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "blue": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "purple": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                }
            },
            "status": "in_progress"
        }

    # Attach all previous iteration images (if present). chronological order helps model reason.
    for entry in history:
        ip = entry.get("image_path")
        if ip:
            try:
                parts.append({"mime_type": "image/jpeg", "data": _image_to_bytes(ip)})
            except Exception:
                # skip unreadable images
                pass

    # Send request to Gemini
    try:
        response = model.generate_content(
            parts,
            generation_config={"response_mime_type": "application/json"}
        )
    except Exception as e:
        # If API call fails, return neutral block
        return {
            "reason": f"API call failed: {str(e)}",
            "tools_to_use": [
                "adjust_exposure","adjust_contrast","adjust_highlights","adjust_shadows",
                "adjust_whites","adjust_blacks","adjust_temp_tint","adjust_saturation",
                "adjust_vibrance","adjust_color_mixer"
            ],
            "parameters": {
                "adjust_exposure": {"value": 0.0},
                "adjust_contrast": {"value": 1.0},
                "adjust_highlights": {"value": 0.0},
                "adjust_shadows": {"value": 0.0},
                "adjust_whites": {"value": 0.0},
                "adjust_blacks": {"value": 0.0},
                "adjust_temp_tint": {"temp": 0.0, "tint": 0.0},
                "adjust_saturation": {"scale": 1.0},
                "adjust_vibrance": {"strength": 0.0},
                "adjust_color_mixer": {
                    "red": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "orange": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "yellow": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "green": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "cyan": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "blue": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "purple": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                }
            },
            "status": "in_progress"
        }

    text = getattr(response, "text", "") or ""
    if SAVE_PAYLOADS:
        ts = int(time.time())
        pfile = os.path.join(PAYLOAD_DIR, f"response_{ts}.txt")
        with open(pfile, "w", encoding="utf-8") as f:
            f.write(text)

    try:
        decoded = json.loads(text)
    except Exception:
        return {
            "reason": "Could not parse model JSON; returning neutral parameters.",
            "tools_to_use": [
                "adjust_exposure","adjust_contrast","adjust_highlights","adjust_shadows",
                "adjust_whites","adjust_blacks","adjust_temp_tint","adjust_saturation",
                "adjust_vibrance","adjust_color_mixer"
            ],
            "parameters": {
                "adjust_exposure": {"value": 0.0},
                "adjust_contrast": {"value": 1.0},
                "adjust_highlights": {"value": 0.0},
                "adjust_shadows": {"value": 0.0},
                "adjust_whites": {"value": 0.0},
                "adjust_blacks": {"value": 0.0},
                "adjust_temp_tint": {"temp": 0.0, "tint": 0.0},
                "adjust_saturation": {"scale": 1.0},
                "adjust_vibrance": {"strength": 0.0},
                "adjust_color_mixer": {
                    "red": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "orange": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "yellow": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "green": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "cyan": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "blue": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                    "purple": {"hue_shift": 0, "sat_scale": 1.0, "lum_scale": 1.0},
                }
            },
            "status": "in_progress"
        }

    return decoded
