import gradio as gr
import cv2
import numpy as np
import easyocr
from PIL import Image
import spaces
import tempfile
from gradio_client import Client, handle_file
import os

# Initialize the EasyOCR reader
reader = easyocr.Reader(['en'], gpu=True)

# =====================================================================
#  HF TOKEN SUPPORT (ZeroGPU quota കൂട്ടാൻ സഹായിക്കും)
# =====================================================================
HF_TOKEN = (
    os.environ.get("HF_TOKEN")
    or os.environ.get("HUGGINGFACE_TOKEN")
    or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    or None
)

# X-IP-Token കൈമാറ്റം ചെയ്യാനുള്ള ഗ്ലോബൽ വേരിയബിൾ
CURRENT_X_IP_TOKEN = None


def _extract_image(result):
    """gradio_client റിസൾട്ടിൽ നിന്ന് PIL ഇമേജ് എക്സ്ട്രാക്ട് ചെയ്യുന്നു."""
    if result is None:
        return None

    if isinstance(result, dict):
        for key in ("image", "output", "result", "path", "img"):
            if key in result:
                parsed = _extract_image(result[key])
                if parsed is not None:
                    return parsed
        return None

    if isinstance(result, (list, tuple)):
        for item in result:
            parsed = _extract_image(item)
            if parsed is not None:
                return parsed
        return None

    if isinstance(result, str) and os.path.exists(result):
        try:
            return Image.open(result).convert("RGB")
        except Exception:
            return None

    return None


class EnhancerEngine:
    """ഒരു HF Space എൻജിനെ പ്രതിനിധീകരിക്കുന്നു."""

    def __init__(self, name, space_id, api_name=None,
                 custom_params=None, param_overrides=None):
        self.name = name
        self.space_id = space_id
        self.api_name = api_name
        self.custom_params = custom_params
        self.param_overrides = param_overrides or {}
        self.client = None
        self.resolved_api = None
        self.schema = []
        self.last_error = None

    def _ensure_client(self):
        if self.client is not None:
            return True
        try:
            headers = {}
            if CURRENT_X_IP_TOKEN:
                headers["x-ip-token"] = CURRENT_X_IP_TOKEN
            if HF_TOKEN:
                self.client = Client(self.space_id, hf_token=HF_TOKEN, headers=headers)
            else:
                self.client = Client(self.space_id, headers=headers)
            return True
        except Exception as e:
            self.last_error = f"connect failed: {e}"
            self.client = None
            return False

    def _resolve_endpoint(self):
        if self.resolved_api:
            return True
        try:
            info = self.client.view_api(return_format="dict")
            named = info.get("named_endpoints") or {}
            if not named:
                self.last_error = "no named endpoints"
                return False

            if self.api_name and self.api_name in named:
                self.resolved_api = self.api_name
            else:
                prefs = ["/predict", "/process", "/inference", "/run",
                         "/generate", "/enhance", "/restore"]
                for pref in prefs:
                    if pref in named:
                        self.resolved_api = pref
                        break
                else:
                    self.resolved_api = next(iter(named.keys()))

            self.schema = named[self.resolved_api].get("parameters", []) or []
            return True
        except Exception as e:
            self.last_error = f"view_api failed: {e}"
            return False

    def _build_params(self, input_path):
        """Schema അനുസരിച്ച് kwargs നിർമ്മിക്കുന്നു."""
        kwargs = {}
        prompt = "high quality, sharp, clear, detailed, professional photography"
        neg = "blurry, low quality, distorted"

        for idx, p in enumerate(self.schema or []):
            name = p.get("parameter_name") or p.get("label") or f"arg_{idx}"
            lname = str(name).lower()
            ptype = str((p.get("python_type") or {}).get("type", "")).lower()
            has_default = p.get("parameter_has_default", False)

            if name in self.param_overrides:
                override = self.param_overrides[name]
                kwargs[name] = override(input_path) if callable(override) else override
                continue

            if ("file" in ptype or "upload" in ptype
                    or "image" in lname
                    or lname in ("img", "input", "input_image", "src", "source", "photo")):
                kwargs[name] = handle_file(input_path)
                continue

            if "negative" in lname and "prompt" in lname:
                kwargs[name] = neg
                continue
            if "prompt" in lname or "caption" in lname or "text" in lname:
                kwargs[name] = prompt
                continue
            if lname == "seed":
                kwargs[name] = 42
                continue

            if has_default:
                continue

            if "int" in ptype:
                kwargs[name] = 1
            elif "float" in ptype or "number" in ptype:
                kwargs[name] = 0.5
            elif "bool" in ptype:
                kwargs[name] = False
            elif "str" in ptype:
                kwargs[name] = ""

        return kwargs

    def run(self, input_path):
        self.last_error = None

        if not self._ensure_client():
            return None

        try:
            if self.custom_params is not None:
                params = self.custom_params(input_path)
                api = self.api_name or self.resolved_api
                result = self.client.predict(api_name=api, **params)
                return _extract_image(result)

            if not self._resolve_endpoint():
                return None

            params = self._build_params(input_path)
            if params:
                try:
                    result = self.client.predict(api_name=self.resolved_api, **params)
                    img = _extract_image(result)
                    if img is not None:
                        return img
                except Exception as e:
                    self.last_error = f"named-params failed: {e}"

            try:
                result = self.client.predict(handle_file(input_path), api_name=self.resolved_api)
                img = _extract_image(result)
                if img is not None:
                    return img
            except Exception as e:
                if self.last_error:
                    self.last_error += f" | positional failed: {e}"
                else:
                    self.last_error = f"positional failed: {e}"

            return None

        except Exception as e:
            self.last_error = f"run failed: {e}"
            self.client = None
            self.resolved_api = None
            self.schema = []
            return None


def _finegrain_params(input_path):
    return {
        "input_image": handle_file(input_path),
        "prompt": "high quality product photography, sharp, clear, detailed",
        "negative_prompt": "blurry, low quality, distorted",
        "seed": 42,
        "upscale_factor": 2,
        "controlnet_scale": 0.6,
        "controlnet_decay": 1.0,
        "condition_scale": 6,
        "tile_width": 112,
        "tile_height": 144,
        "denoise_strength": 0.35,
        "num_inference_steps": 18,
        "solver": "DDIM",
    }


ENGINES = [
    EnhancerEngine(
        "Finegrain",
        "finegrain/finegrain-image-enhancer",
        api_name="/process",
        custom_params=_finegrain_params,
    ),
    EnhancerEngine("CodeFormer", "sczhou/CodeFormer"),
    EnhancerEngine("GFPGAN", "randomtable/image-restoration-gfpgan"),
    EnhancerEngine("InstantIR", "fffiloni/instantir"),
    EnhancerEngine("GFPGAN-Upscale", "avans06/image-face-upscale-restoration-gfpgan"),
    EnhancerEngine("PMRF", "multimodalart/PMRF-ZeroGPU"),
]


@spaces.GPU
def process_image(input_image, request: gr.Request):
    global CURRENT_X_IP_TOKEN

    # X-IP-Token എക്സ്ട്രാക്ട് ചെയ്യുന്നു
    CURRENT_X_IP_TOKEN = None
    if request and request.headers:
        CURRENT_X_IP_TOKEN = request.headers.get("x-ip-token")

    if input_image is None:
        return None, "No image provided."

    # --- STEP 1: വാട്ടർമാർക്ക് കണ്ടെത്തി മാസ്ക് ഉണ്ടാക്കുന്നു ---
    img = np.array(input_image)

    if img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    height, width = img.shape[:2]
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    crop_y = int(height * 0.75)
    bottom_region = img[crop_y:height, 0:width]

    try:
        results = reader.readtext(
            bottom_region,
            detail=1,
            paragraph=False,
            text_threshold=0.3,
            low_text=0.2,
            link_threshold=0.3,
            contrast_ths=0.05,
            adjust_contrast=0.7
        )
    except Exception as e:
        results = []
        print(f"OCR failed: {e}")

    mask = np.zeros((height, width), dtype=np.uint8)

    for (bbox, text, prob) in results:
        if prob < 0.2:
            continue

        (top_left, top_right, bottom_right, bottom_left) = bbox
        tl_x, tl_y = int(top_left[0]), int(top_left[1]) + crop_y
        br_x, br_y = int(bottom_right[0]), int(bottom_right[1]) + crop_y

        pad = 15
        x1, y1 = max(0, tl_x - pad), max(0, tl_y - pad)
        x2, y2 = min(width, br_x + pad), min(height, br_y + pad)

        roi = gray_img[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        blur_roi = cv2.GaussianBlur(roi, (3, 3), 0)
        text_mask = cv2.adaptiveThreshold(
            blur_roi, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31, 5
        )

        text_mask = cv2.morphologyEx(
            text_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )

        char_kernel = np.ones((3, 3), np.uint8)
        text_mask = cv2.dilate(text_mask, char_kernel, iterations=2)

        mask[y1:y2, x1:x2] = cv2.bitwise_or(mask[y1:y2, x1:x2], text_mask)

    inpainted_img = cv2.inpaint(img, mask, 4, cv2.INPAINT_TELEA)

    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, "cleaned_temp.png")
    cv2.imwrite(temp_path, inpainted_img)

    cleaned_pil = Image.fromarray(cv2.cvtColor(inpainted_img, cv2.COLOR_BGR2RGB))

    # --- STEP 2: മൾട്ടി-എൻജിൻ ഫാൾബാക്ക് എൻഹാൻസ്മെന്റ് ---
    engine_logs = []

    for engine in ENGINES:
        try:
            enhanced = engine.run(temp_path)
        except Exception as e:
            enhanced = None
            engine.last_error = f"unexpected: {e}"

        if enhanced is not None:
            log = f"✅ Watermark Removed & Enhanced via {engine.name}!"
            if engine_logs:
                log += "\n↪ Fallbacks tried before success:\n  - " + \
                       "\n  - ".join(engine_logs)
            return enhanced, log

        engine_logs.append(f"{engine.name}: {engine.last_error or 'failed'}")

    tip = ""
    if any("ZeroGPU" in log or "quota" in log for log in engine_logs):
        tip = ("\n\n💡 TIP: ZeroGPU quota തീർന്നു. "
               "PRO HF token ഉപയോഗിച്ചാൽ ഇത് പരിഹരിക്കാം: "
               "`export HF_TOKEN=hf_xxxx` (PRO account)")

    return (
        cleaned_pil,
        "⚠️ All enhancer engines failed. Returning cleaned (non-enhanced) image.\n"
        "Engine attempts:\n  - " + "\n  - ".join(engine_logs) + tip
    )


interface = gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="pil", label="Original Product Image"),
    outputs=[
        gr.Image(type="pil", label="Processed High-Quality Image"),
        gr.Textbox(label="System Status Log")
    ],
    title="Pro Image Engine",
    description="Removes watermarks and enhances image quality using private Finegrain AI."
)

if __name__ == "__main__":
    interface.launch()