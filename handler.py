"""
RunPod Serverless worker: WAI-illustrious-SDXL text-to-image generation.

Runs ComfyUI headless inside the worker and drives it through its local
HTTP API. The checkpoint is downloaded from Civitai on first start
(Civitai requires an API token for downloads), so set the endpoint
environment variable CIVITAI_API_TOKEN. The optional SDXL-Lightning
LoRA (for the fast mode) is public on Hugging Face.

Job input:
  prompt          (str, required)  Danbooru tags and/or natural language
  negative_prompt (str)            default: quality/anatomy negatives
  width, height   (int)            multiples of 16, 512..1536
  steps           (int)            1..60,  default 25
  cfg             (float)          1..10,  default 5.5
  seed            (int)            -1 = random
  sampler_name    (str)            default "euler_ancestral"
  scheduler       (str)            default "normal"
  lightning       (bool)           fast mode: SDXL-Lightning 8-step LoRA.
                                   Also triggered by the app, which sends
                                   lora_file="sdxl_lightning_8step_lora.safetensors"
                                   and lora_scale instead of this flag.
                                   Overrides steps/cfg/sampler/scheduler
                                   with the tuned set (8 steps, CFG 2.0,
                                   euler, sgm_uniform).
  lora_scale      (float)          LoRA strength when Lightning is on
                                   (0..2, default 1.0).
  loras           (list)           extra LoRAs to stack, each an object
                                   {"url": <civarchive.com / civitai.com
                                    model page URL (with or without
                                    ?modelVersionId=), a bare Civitai
                                    version ID, or a direct .safetensors
                                    URL>, "scale": 0..2 (default 1.0)}.
                                   Max 6, applied in the given order,
                                   before the Lightning LoRA when the
                                   fast mode is on. Files are downloaded
                                   with CIVITAI_API_TOKEN and cached in
                                   models/loras for the worker's life.

Returns {"image": <base64 PNG>} or {"error": "..."}.
Errors are returned as job results; the worker never crash-loops.
"""

import base64
import json
import os
import random
import re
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

CKPT_NAME = "wai_illustrious.safetensors"
LORA_NAME = "sdxl_lightning_8step_lora.safetensors"

# WAI-illustrious-SDXL v17.0 on Civitai (model 827184, Illustrious base).
# Override with env MODEL_DOWNLOAD_URL to use another version/model.
DEFAULT_MODEL_URL = "https://civitai.com/api/download/models/2883731?fileId=2763986"
LIGHTNING_LORA_URL = (
    "https://huggingface.co/ByteDance/SDXL-Lightning/resolve/main/"
    "sdxl_lightning_8step_lora.safetensors"
)

DEFAULT_NEGATIVE = (
    "bad quality, worst quality, worst detail, sketch, censor, lowres, "
    "bad anatomy, bad hands, missing fingers, extra fingers, extra arms, "
    "extra legs, duplicate, watermark, signature, username"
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
    model_url = os.environ.get("MODEL_DOWNLOAD_URL", DEFAULT_MODEL_URL)
    _download(
        model_url,
        os.path.join(MODELS_DIR, "checkpoints", CKPT_NAME),
        5_500_000_000,
        token=token,
    )
    _download(
        LIGHTNING_LORA_URL,
        os.path.join(MODELS_DIR, "loras", LORA_NAME),
        300_000_000,
    )


def _download_civitai_version(version_id, token):
    filename = f"civitai_{version_id}.safetensors"
    _download(
        f"https://civitai.com/api/download/models/{version_id}",
        os.path.join(MODELS_DIR, "loras", filename),
        1_000_000,
        token=token,
    )
    return filename


def _civitai_latest_version_id(model_id, token):
    headers = {"User-Agent": _UA}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        f"https://civitai.com/api/v1/models/{model_id}", headers=headers
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Civitai model {model_id} was not found (HTTP {exc.code}); "
            "it may have been deleted from Civitai"
        ) from exc
    versions = data.get("modelVersions") or []
    if not versions:
        raise RuntimeError(f"Civitai model {model_id} has no downloadable versions")
    return int(versions[0]["id"])


def _resolve_lora_file(spec, token):
    """Download (if needed) the LoRA a user reference points to and
    return its file name inside models/loras.

    civarchive.com is a catalog that reuses Civitai's model/version
    IDs, so a civarchive page URL resolves to a Civitai download with
    the existing token. A page URL without ?modelVersionId= falls back
    to the model's latest version.
    """
    loras_dir = os.path.join(MODELS_DIR, "loras")
    # civarchive also lists platform mirrors (SeaArt, CivitasBay, ...)
    # whose IDs are not Civitai IDs; those files cannot be fetched
    # through Civitai. Fail loudly instead of guessing an ID.
    m = re.search(r"civarchive\.com/([a-z]+)/models/", spec)
    if m is not None:
        raise ValueError(
            f"This civarchive URL is the {m.group(1)} platform version, "
            "which has no Civitai ID and cannot be downloaded automatically. "
            "Use the model's civitai.com page URL (or its "
            "civarchive.com/models/<numeric id> page) instead."
        )
    m = re.search(r"modelVersionId=(\d+)", spec) or re.search(
        r"civitai\.com/api/download/models/(\d+)", spec
    )
    if m is not None:
        return _download_civitai_version(m.group(1), token)
    if spec.isdigit():
        return _download_civitai_version(spec, token)
    m = re.search(r"/models/(\d+)(?:[/?#]|$)", spec)
    if m is not None and ("civitai" in spec or "civarchive" in spec):
        version_id = _civitai_latest_version_id(m.group(1), token)
        return _download_civitai_version(version_id, token)
    if spec.startswith("http"):
        filename = os.path.basename(urllib.parse.urlparse(spec).path)
        if not filename.endswith(".safetensors"):
            raise ValueError(
                f"Direct LoRA URL must point to a .safetensors file: {spec}"
            )
        filename = re.sub(r"[^A-Za-z0-9._-]", "_", filename)
        _download(
            spec,
            os.path.join(loras_dir, filename),
            1_000_000,
            token=token if "civitai" in spec else "",
        )
        return filename
    raise ValueError(f"Unrecognized LoRA reference: {spec}")


def _ensure_user_loras(inp):
    """Resolve the job's `loras` list to [(filename, scale), ...]."""
    specs = inp.get("loras") or []
    if not isinstance(specs, list):
        return []
    token = os.environ.get("CIVITAI_API_TOKEN", "")
    resolved = []
    for spec in specs[:6]:
        if isinstance(spec, str):
            spec = {"url": spec}
        if not isinstance(spec, dict):
            continue
        ref = str(spec.get("url") or spec.get("id") or "").strip()
        version_id = str(spec.get("version_id") or "").strip()
        if not ref and not version_id:
            continue
        try:
            scale = float(spec.get("scale", spec.get("strength", 1.0)))
        except (TypeError, ValueError):
            scale = 1.0
        scale = max(0.0, min(2.0, scale))
        if version_id.isdigit():
            filename = _download_civitai_version(version_id, token)
        else:
            filename = _resolve_lora_file(ref, token)
        resolved.append((filename, scale))
    return resolved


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


def _workflow(inp, user_loras=()):
    prompt = str(inp.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    negative = str(inp.get("negative_prompt") or DEFAULT_NEGATIVE)
    # The app signals Lightning mode with lora_file (no boolean flag);
    # accept either form. The LoRA itself is always the built-in file
    # downloaded at startup, whatever lora_id label the app sends.
    lora_file = str(inp.get("lora_file") or "")
    lightning = bool(inp.get("lightning")) or "lightning" in lora_file.lower()
    try:
        lora_scale = float(inp.get("lora_scale", 1.0))
    except (TypeError, ValueError):
        lora_scale = 1.0
    lora_scale = max(0.0, min(2.0, lora_scale))

    def _dim(name, default):
        v = int(inp.get(name, default))
        v = max(512, min(1536, v))
        return (v // 16) * 16

    width = _dim("width", 832)
    height = _dim("height", 1216)
    seed = int(inp.get("seed", -1))
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)

    if lightning:
        # Tuned set for the SDXL-Lightning 8-step LoRA; the LoRA is
        # distilled for exactly these, so other inputs are overridden.
        steps, cfg, sampler, scheduler = 8, 2.0, "euler", "sgm_uniform"
    else:
        steps = max(1, min(60, int(inp.get("steps", 25))))
        cfg = max(1.0, min(10.0, float(inp.get("cfg", 5.5))))
        sampler = str(inp.get("sampler_name") or "euler_ancestral")
        scheduler = str(inp.get("scheduler") or "normal")

    nodes = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": CKPT_NAME},
        },
    }
    model_ref, clip_ref = ["1", 0], ["1", 1]
    next_id = 2

    def _add_lora(filename, scale):
        nonlocal model_ref, clip_ref, next_id
        nid = str(next_id)
        next_id += 1
        nodes[nid] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": model_ref,
                "clip": clip_ref,
                "lora_name": filename,
                "strength_model": scale,
                "strength_clip": scale,
            },
        }
        model_ref, clip_ref = [nid, 0], [nid, 1]

    # User LoRAs stack in the given order; Lightning goes last so its
    # distillation applies to the final stacked model.
    for filename, scale in user_loras:
        _add_lora(filename, scale)
    if lightning:
        _add_lora(LORA_NAME, lora_scale)

    def _node(class_type, inputs):
        nonlocal next_id
        nid = str(next_id)
        next_id += 1
        nodes[nid] = {"class_type": class_type, "inputs": inputs}
        return nid

    pos_id = _node("CLIPTextEncode", {"clip": clip_ref, "text": prompt})
    neg_id = _node("CLIPTextEncode", {"clip": clip_ref, "text": negative})
    latent_id = _node(
        "EmptyLatentImage",
        {"width": width, "height": height, "batch_size": 1},
    )
    sampler_id = _node(
        "KSampler",
        {
            "model": model_ref,
            "positive": [pos_id, 0],
            "negative": [neg_id, 0],
            "latent_image": [latent_id, 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler,
            "scheduler": scheduler,
            "denoise": 1.0,
        },
    )
    decode_id = _node(
        "VAEDecode", {"samples": [sampler_id, 0], "vae": ["1", 2]}
    )
    _node(
        "SaveImage",
        {"images": [decode_id, 0], "filename_prefix": "wai"},
    )
    return nodes


def _generate(inp):
    _start_comfy()
    user_loras = _ensure_user_loras(inp)
    workflow = _workflow(inp, user_loras)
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
