"""
RunPod Serverless worker: bonsAI (Anima) text-to-image generation.

Runs ComfyUI headless inside the worker and drives it through its local
HTTP API. The bonsAI checkpoint itself is downloaded from Civitai on
first start (Civitai requires an API token for downloads), so set the
endpoint environment variable CIVITAI_API_TOKEN. The Anima text encoder
and VAE are public on Hugging Face and are baked into the image, but are
also re-downloaded here if missing.

Job input:
  prompt          (str, required)  Danbooru tags and/or natural language
  negative_prompt (str)            default: quality/anatomy negatives
  width, height   (int)            multiples of 16, 512..1536
  steps           (int)            1..60,  default 25
  cfg             (float)          1..10,  default 5.5
  seed            (int)            -1 = random
  sampler_name    (str)            default "euler_ancestral"
  scheduler       (str)            default "simple"

Returns {"image": <base64 PNG>} or {"error": "..."}.
Errors are returned as job results; the worker never crash-loops.
"""

import base64
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

import runpod

COMFY_BASE = "http://127.0.0.1:8188"
COMFY_DIR = "/comfyui"
MODELS_DIR = os.path.join(COMFY_DIR, "models")

UNET_NAME = "bonsai_anima.safetensors"
TEXT_ENCODER_NAME = "qwen_3_06b_base.safetensors"
VAE_NAME = "qwen_image_vae.safetensors"

# Latest Anima version of bonsAI on Civitai ("Sleepless", model 2594596).
# Override with env BONSAI_DOWNLOAD_URL to use another version/file.
DEFAULT_BONSAI_URL = "https://civitai.com/api/download/models/3423559?fileId=3318088"
HF_BASE = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files"

DEFAULT_NEGATIVE = (
    "worst quality, low quality, score_1, score_2, score_3, bad anatomy, "
    "bad hands, missing fingers, extra fingers, extra arms, extra legs, "
    "duplicate, text, watermark, signature"
)

_state = {"ready": False, "proc": None}


_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


def _fetch_to_file(url, dest, headers):
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return tmp


def _download(url, dest, min_bytes, token=""):
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    # Civitai sits behind Cloudflare, which rejects the default
    # Python-urllib user agent with 403, so always send a browser UA.
    # For the token, try the Authorization header first and fall back
    # to the ?token= query parameter Civitai also accepts.
    attempts = []
    if token:
        attempts.append((url, {"User-Agent": _UA, "Authorization": f"Bearer {token}"}))
        sep = "&" if "?" in url else "?"
        attempts.append((f"{url}{sep}token={token}", {"User-Agent": _UA}))
    else:
        attempts.append((url, {"User-Agent": _UA}))

    last_error = None
    for attempt_url, headers in attempts:
        try:
            tmp = _fetch_to_file(attempt_url, dest, headers)
            size = os.path.getsize(tmp)
            if size < min_bytes:
                os.remove(tmp)
                raise RuntimeError(
                    f"Download too small ({size} bytes) for {os.path.basename(dest)}"
                )
            os.rename(tmp, dest)
            print(f"[worker] downloaded {dest} ({size} bytes)", flush=True)
            return
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            last_error = f"HTTP {exc.code} for {os.path.basename(dest)}: {body}"
            print(f"[worker] download attempt failed: {last_error}", flush=True)
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            print(f"[worker] download attempt failed: {last_error}", flush=True)
    raise RuntimeError(
        f"All download attempts failed for {os.path.basename(dest)}. "
        f"Last error: {last_error}. "
        "If this is the Civitai checkpoint, check CIVITAI_API_TOKEN."
    )


def _ensure_models():
    token = os.environ.get("CIVITAI_API_TOKEN", "")
    bonsai_url = os.environ.get("BONSAI_DOWNLOAD_URL", DEFAULT_BONSAI_URL)
    _download(
        f"{HF_BASE}/text_encoders/{TEXT_ENCODER_NAME}",
        os.path.join(MODELS_DIR, "text_encoders", TEXT_ENCODER_NAME),
        1_000_000_000,
    )
    _download(
        f"{HF_BASE}/vae/{VAE_NAME}",
        os.path.join(MODELS_DIR, "vae", VAE_NAME),
        200_000_000,
    )
    _download(
        bonsai_url,
        os.path.join(MODELS_DIR, "diffusion_models", UNET_NAME),
        3_500_000_000,
        token=token,
    )


def _http(method, path, payload=None, timeout=30):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        COMFY_BASE + path, data=data, headers=headers, method=method
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def _start_comfy():
    if _state["ready"]:
        return
    _ensure_models()
    if _state["proc"] is None:
        _state["proc"] = subprocess.Popen(
            [
                sys.executable,
                "main.py",
                "--listen",
                "127.0.0.1",
                "--port",
                "8188",
                "--disable-auto-launch",
            ],
            cwd=COMFY_DIR,
        )
    deadline = time.time() + 300
    while time.time() < deadline:
        if _state["proc"].poll() is not None:
            raise RuntimeError(
                f"ComfyUI exited early with code {_state['proc'].returncode}"
            )
        try:
            status, _ = _http("GET", "/system_stats", timeout=5)
            if status == 200:
                _state["ready"] = True
                print("[worker] ComfyUI is ready", flush=True)
                return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("ComfyUI did not become ready within 300 seconds")


def _workflow(inp):
    prompt = str(inp.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    negative = str(inp.get("negative_prompt") or DEFAULT_NEGATIVE)

    def _dim(name, default):
        v = int(inp.get(name, default))
        v = max(512, min(1536, v))
        return (v // 16) * 16

    width = _dim("width", 832)
    height = _dim("height", 1216)
    steps = max(1, min(60, int(inp.get("steps", 25))))
    cfg = max(1.0, min(10.0, float(inp.get("cfg", 5.5))))
    seed = int(inp.get("seed", -1))
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)
    sampler = str(inp.get("sampler_name") or "euler_ancestral")
    scheduler = str(inp.get("scheduler") or "simple")

    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": UNET_NAME, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": TEXT_ENCODER_NAME,
                "type": "stable_diffusion",
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": VAE_NAME},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": prompt},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": negative},
        },
        "6": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler,
                "scheduler": scheduler,
                "denoise": 1.0,
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"images": ["8", 0], "filename_prefix": "bonsai"},
        },
    }


def _generate(inp):
    _start_comfy()
    workflow = _workflow(inp)
    prompt_id = str(uuid.uuid4())
    _, body = _http(
        "POST", "/prompt", {"prompt": workflow, "client_id": prompt_id}, timeout=60
    )
    result = json.loads(body)
    if result.get("error"):
        raise RuntimeError(f"ComfyUI rejected the workflow: {result['error']}")
    prompt_id = result["prompt_id"]

    deadline = time.time() + 900
    entry = None
    while time.time() < deadline:
        _, body = _http("GET", f"/history/{prompt_id}", timeout=30)
        history = json.loads(body)
        if prompt_id in history:
            entry = history[prompt_id]
            break
        time.sleep(2)
    if entry is None:
        raise RuntimeError("Generation timed out after 900 seconds")

    status = entry.get("status", {})
    if status.get("status_str") == "error":
        messages = status.get("messages", [])
        raise RuntimeError(f"ComfyUI execution error: {messages}")

    outputs = entry.get("outputs", {})
    image_info = None
    for node_out in outputs.values():
        if node_out.get("images"):
            image_info = node_out["images"][0]
            break
    if image_info is None:
        raise RuntimeError(f"No image in ComfyUI outputs: {outputs}")

    query = urllib.parse.urlencode(
        {
            "filename": image_info["filename"],
            "subfolder": image_info.get("subfolder", ""),
            "type": image_info.get("type", "output"),
        }
    )
    _, img_bytes = _http("GET", f"/view?{query}", timeout=120)
    return base64.b64encode(img_bytes).decode("ascii")


def handler(job):
    try:
        return {"image": _generate(job.get("input") or {})}
    except Exception as exc:  # return as job result, never crash-loop
        return {"error": f"{type(exc).__name__}: {exc}"}


runpod.serverless.start({"handler": handler})
