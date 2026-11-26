"""
Upscale WebUI - AI Image Upscaler
Usage: python upscale_webui.py [--listen IP] [--port PORT]
"""
import os, sys, uuid, time, json, argparse, base64, io, traceback, re, gc, subprocess

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root)
os.chdir(root)

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
import uvicorn

from modules.config import path_upscale_models, path_outputs
from modules.extra_utils import get_files_from_folder

# Lazy import for DirectML (Intel/AMD GPU support)
_dml_available = False
try:
    import torch_directml
    _dml_available = True
except ImportError:
    pass

# ONNX backends (for Python 3.13+ support)
_onnx_available = False
_ov_available = False

try:
    import onnxruntime
    _onnx_available = True
except ImportError:
    pass

try:
    import openvino
    _ov_available = True
except ImportError:
    pass

app = FastAPI(title="Upscale WebUI")

UPSCALE_DIR = os.path.join(path_outputs, "upscale")
os.makedirs(UPSCALE_DIR, exist_ok=True)

ONNX_DIR = os.path.abspath(os.path.join(path_upscale_models, '..', 'onnx_models'))
os.makedirs(ONNX_DIR, exist_ok=True)

_model_cache = {}
_all_models = None
_onnx_sessions = {}
_ov_models = {}


def get_inference_backend():
    """Определяет лучший доступный бэкенд для инференса."""
    # ONNX Runtime — лучший выбор (работает с DirectML через ONNX, не через PyTorch)
    if _onnx_available:
        return 'onnx_dml'
    if _ov_available:
        return 'openvino'
    # torch_directml — ненадежен с tiled_scale (ошибка version_counter)
    if _dml_available:
        return 'torch_dml'
    return 'cpu'


def get_available_devices():
    """Return list of available device options."""
    devices = ['cpu']
    if torch.cuda.is_available():
        devices.insert(0, 'gpu')
    if _dml_available:
        try:
            torch_directml.device()
            devices.insert(0 if not torch.cuda.is_available() else 1, 'intel')
        except Exception:
            pass
    if _ov_available:
        devices.append('openvino')
    return devices


def convert_to_onnx(model_path, arch):
    """Конвертирует .pth модель в .onnx (один раз)."""
    onnx_name = os.path.splitext(os.path.basename(model_path))[0] + '.onnx'
    onnx_path = os.path.join(ONNX_DIR, onnx_name)

    # Кеш: если .onnx уже есть и новее .pth — пропускаем
    if os.path.exists(onnx_path):
        pth_mtime = os.path.getmtime(model_path)
        onnx_mtime = os.path.getmtime(onnx_path)
        if onnx_mtime >= pth_mtime:
            print(f"  ONNX cache hit: {onnx_name}")
            return onnx_path

    print(f"  Converting to ONNX: {onnx_name}")
    os.makedirs(ONNX_DIR, exist_ok=True)

    # Загружаем PyTorch модель
    sd = torch.load(model_path, weights_only=True, map_location='cpu')
    inner = _unwrap_state_dict(sd)

    if arch == 'rrdb':
        model = _make_rrdb(inner)
    elif arch == 'srvgg':
        model = _make_srvgg(inner)
    elif arch == 'swinir':
        model = _make_swinir(inner)
    else:
        raise ValueError(f"Cannot convert unknown architecture: {arch}")

    model.cpu().eval()

    # Определяем input shape
    in_nc = getattr(model, 'in_nc', 3)
    test_input = torch.randn(1, in_nc, 64, 64)

    # Конвертируем
    torch.onnx.export(
        model, test_input, onnx_path,
        opset_version=18,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch', 2: 'height', 3: 'width'},
                      'output': {0: 'batch', 2: 'height', 3: 'width'}},
    )

    print(f"  ONNX saved: {onnx_path}")
    return onnx_path


def load_onnx_model(onnx_path, backend):
    """Загружает модель через ONNX Runtime или OpenVINO."""
    cache_key = f"{backend}:{onnx_path}"

    if cache_key in _onnx_sessions:
        return _onnx_sessions[cache_key]

    if backend == 'openvino':
        core = openvino.Core()
        model = core.read_model(onnx_path)
        # Пробуем GPU, fallback на CPU
        try:
            compiled = core.compile_model(model, "GPU")
        except Exception:
            compiled = core.compile_model(model, "CPU")
        _onnx_sessions[cache_key] = compiled
        print(f"  OpenVINO model loaded: {os.path.basename(onnx_path)}")
        return compiled

    elif backend == 'onnx_dml':
        providers = []
        if _onnx_available:
            available = onnxruntime.get_available_providers()
            if 'DmlExecutionProvider' in available:
                providers.append('DmlExecutionProvider')
        providers.append('CPUExecutionProvider')
        sess = onnxruntime.InferenceSession(onnx_path, providers=providers)
        _onnx_sessions[cache_key] = sess
        print(f"  ONNX Runtime loaded: {os.path.basename(onnx_path)}")
        return sess

    raise ValueError(f"Unknown ONNX backend: {backend}")


def run_inference(backend, model, input_tensor):
    """Унифицированный вызов инференса через любой бэкенд."""
    if backend in ('torch_dml', 'cpu'):
        return model(input_tensor)

    elif backend == 'openvino':
        input_np = input_tensor.cpu().numpy().astype(np.float32)
        result = model({0: input_np})
        output = result[0]
        return torch.from_numpy(output)

    elif backend == 'onnx_dml':
        input_np = input_tensor.cpu().numpy().astype(np.float32)
        output = model.run(None, {'input': input_np})[0]
        return torch.from_numpy(output)

    raise ValueError(f"Unknown backend: {backend}")


def clear_gpu():
    """Force unload all cached models from GPU and free VRAM."""
    has_cuda = torch.cuda.is_available()
    has_dml = _dml_available

    if not has_cuda and not has_dml:
        print("No GPU available, nothing to clear.")
        return

    # Move all model parameters to CPU
    for path, model in _model_cache.items():
        try:
            for param in model.parameters():
                param.data = param.data.cpu()
            for buf in model.buffers():
                buf.data = buf.data.cpu()
        except Exception as e:
            print(f"  Warning: failed to move model to CPU: {e}")

    # CUDA cleanup
    if has_cuda:
        before = torch.cuda.memory_allocated() / 1024**2
        print(f"CUDA before clear: {before:.1f} MB allocated")
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        after = torch.cuda.memory_allocated() / 1024**2
        print(f"CUDA after clear: {after:.1f} MB allocated (freed {before - after:.1f} MB)")

    # DirectML cleanup
    if has_dml:
        try:
            torch_directml.gc()
            print("DirectML memory cleared")
        except Exception:
            pass

    gc.collect()


def _find_models():
    """Find all upscale models across all directories."""
    seen = set()
    result = []

    # Blacklist: model name patterns that are NOT upscalers
    blacklist = [
        'gfpgan', 'codeformer', 'scunet', 'detection_resnet',
        'parsing_parsenet', 'face', 'restoration', 'inpaint',
    ]

    # Normalize path_upscale_models to absolute for consistent dedup
    abs_upscale_dir = os.path.abspath(path_upscale_models)

    search_dirs = [
        abs_upscale_dir,
        os.path.join(os.path.dirname(abs_upscale_dir), 'SwinIR'),
        os.path.join(os.path.dirname(abs_upscale_dir), 'RealESRGAN'),
    ]

    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            ext = os.path.splitext(f)[1].lower()
            name_lower = f.lower()
            if ext in ('.pth', '.pt') and not any(b in name_lower for b in blacklist):
                full = os.path.join(d, f)
                canon = os.path.normpath(full)
                if canon not in seen:
                    seen.add(canon)
                    result.append(full)
    return result


def get_all_models():
    global _all_models
    if _all_models is None:
        _all_models = _find_models()
    return _all_models


def _unwrap_state_dict(sd):
    """Unwrap common outer keys like params_ema, params, state_dict."""
    if isinstance(sd, dict):
        for key in ('params_ema', 'params', 'state_dict', 'model'):
            if key in sd and isinstance(sd[key], dict):
                return sd[key]
    return sd


def detect_arch(sd):
    """Detect model architecture from state dict keys."""
    keys = list(sd.keys())
    joined = ' '.join(keys[:30])

    if any('attn.' in k and ('relative_position' in k or 'qkv' in k) for k in keys):
        return 'swinir'
    if any(k.startswith('layers.') and 'residual_group' in k for k in keys):
        return 'swinir'

    if re.search(r'body\.\d+\.weight', joined) and not re.search(r'rdb|RDB|RRDB', joined):
        return 'srvgg'
    if re.search(r'conv_body', joined) and not re.search(r'rdb|RDB', joined):
        return 'srvgg'

    return 'rrdb'


def _make_rrdb(sd):
    """Create RRDBNet model - it handles key mapping internally."""
    from ldm_patched.pfn.architecture.RRDB import RRDBNet
    return RRDBNet(sd)


def _make_srvgg(sd):
    from ldm_patched.pfn.architecture.SRVGG import SRVGGNetCompact
    return SRVGGNetCompact(sd)


def _make_swinir(sd):
    from ldm_patched.pfn.architecture.SwinIR import SwinIR
    return SwinIR(sd)


def load_model(model_path):
    if model_path in _model_cache:
        return _model_cache[model_path]

    backend = get_inference_backend()
    print(f"Loading: {os.path.basename(model_path)} (backend: {backend})")

    # ONNX backends: detect arch, convert, load via ONNX
    if backend in ('openvino', 'onnx_dml'):
        sd = torch.load(model_path, weights_only=True, map_location='cpu')
        inner = _unwrap_state_dict(sd)
        arch = detect_arch(inner)
        print(f"  Architecture: {arch}")

        onnx_path = convert_to_onnx(model_path, arch)
        model = load_onnx_model(onnx_path, backend)
        _model_cache[model_path] = model
        return model

    # PyTorch backend: standard loading
    sd = torch.load(model_path, weights_only=True, map_location='cpu')
    inner = _unwrap_state_dict(sd)

    print(f"  State dict keys (first 10): {list(inner.keys())[:10]}")

    arch = detect_arch(inner)
    print(f"  Architecture: {arch}")

    try:
        if arch == 'rrdb':
            model = _make_rrdb(inner)
        elif arch == 'srvgg':
            model = _make_srvgg(inner)
        elif arch == 'swinir':
            model = _make_swinir(inner)
        else:
            raise ValueError(f"Unknown architecture: {arch}")
    except Exception as e:
        print(f"  Failed to create model: {e}")
        traceback.print_exc()
        raise

    model.cpu().eval()

    # Test forward pass to verify model works
    try:
        test_input = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            test_out = model(test_input)
        out_ch = test_out.shape[1]
        print(f"  Model test OK: in={model.in_nc}, out_nc={model.out_nc}, actual_out={out_ch}, scale={model.scale}")

        if out_ch != 3:
            raise ValueError(f"Model outputs {out_ch} channels instead of 3 - incompatible format")
        if model.scale < 2:
            raise ValueError(f"Model scale is {model.scale} (need >= 2) - not an upscaler")
    except ValueError:
        raise
    except Exception as e:
        print(f"  Model test FAILED: {e}")
        if hasattr(model, 'in_nc'):
            print(f"  in_nc={model.in_nc}, out_nc={model.out_nc}, shuffle_factor={getattr(model, 'shuffle_factor', None)}")
        raise ValueError(f"Model {os.path.basename(model_path)} failed test: {e}")

    _model_cache[model_path] = model
    return model


def get_scale(model):
    for attr in ('scale', 'upscale'):
        if hasattr(model, attr):
            try: return int(getattr(model, attr))
            except: pass
    return 4


def estimate_optimal_tile(img_w, img_h, model, device='auto'):
    """Estimate optimal tile size based on image dimensions and available VRAM."""
    # For CPU, use larger tiles (no VRAM constraint)
    if device == 'cpu':
        max_dim = max(img_w, img_h) if img_w and img_h else 512
        return min(max_dim, 1024)

    # For Intel GPU (DirectML), use conservative tile sizes
    # Intel iGPU typically has 1-8 GB shared memory
    if device == 'intel':
        max_dim = max(img_w, img_h) if img_w and img_h else 512
        for tile in [512, 384, 256, 192, 128]:
            if tile <= max_dim:
                return tile
        return 128

    if not torch.cuda.is_available():
        return 512

    try:
        # Available VRAM in MB
        free_mem = (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()) / 1024**2

        # Model overhead (approximate)
        model_mb = sum(p.numel() * 4 for p in model.parameters()) / 1024**2

        # Per-tile memory estimate (input + output + activations)
        scale = get_scale(model)

        def tile_mem_mb(tile_size):
            input_mb = tile_size * tile_size * 3 * 4 / 1024**2
            output_mb = tile_size * scale * tile_size * scale * 3 * 4 / 1024**2
            activations_mb = input_mb * 3  # rough estimate
            return model_mb + input_mb + output_mb + activations_mb

        # Find largest tile that fits in 70% of free VRAM (leave headroom)
        target_mem = free_mem * 0.7

        # Start from max possible and go down
        max_dim = max(img_w, img_h) if img_w and img_h else 1024
        max_tile = min(max_dim, 2048)

        for tile in [2048, 1536, 1024, 768, 512, 384, 256, 192, 128]:
            if tile > max_tile:
                continue
            if tile_mem_mb(tile) <= target_mem:
                return tile

        return 128  # minimum
    except Exception as e:
        print(f"Tile estimation failed: {e}, using default 512")
        return 512


def upscale_image(img_pil, model_path, tile=512, cb=None, device='auto'):
    """
    Upscale image. Handles RGBA by splitting channels:
    - RGB channels -> upscaled with neural model
    - Alpha channel -> upscaled with Lanczos (preserves clean edges)
    """
    backend = get_inference_backend()
    model = load_model(model_path)

    # Detect architecture for ONNX conversion fallback
    sd = torch.load(model_path, weights_only=True, map_location='cpu')
    inner = _unwrap_state_dict(sd)
    arch = detect_arch(inner)

    # Get scale: ONNX backends don't have .scale attribute
    if backend in ('openvino', 'onnx_dml'):
        if arch == 'rrdb':
            tmp = _make_rrdb(inner)
        elif arch == 'srvgg':
            tmp = _make_srvgg(inner)
        elif arch == 'swinir':
            tmp = _make_swinir(inner)
        else:
            tmp = None
        scale = get_scale(tmp) if tmp else 4
        del tmp, sd, inner
        out_channels = 3
    else:
        scale = get_scale(model)
        out_channels = getattr(model, 'out_nc', 3)

    if device == 'cpu':
        dev = torch.device('cpu')
        # Free GPU memory before running on CPU
        if torch.cuda.is_available():
            vram_before = torch.cuda.memory_allocated() / 1024**2
            any_on_gpu = any(next(m.parameters()).is_cuda for m in _model_cache.values())
            if any_on_gpu or vram_before > 10:
                if cb: cb(f"Freeing GPU memory ({vram_before:.0f} MB) before CPU run...")
                clear_gpu()
    elif device == 'intel' and _dml_available:
        try:
            dev = torch_directml.device()
        except Exception as e:
            if cb: cb(f"DirectML init failed: {e}, falling back to CPU")
            dev = torch.device('cpu')
    elif device == 'gpu' and torch.cuda.is_available():
        dev = torch.device('cuda')
    elif device == 'auto':
        if torch.cuda.is_available():
            dev = torch.device('cuda')
        elif _dml_available:
            try:
                dev = torch_directml.device()
            except Exception:
                dev = torch.device('cpu')
        else:
            dev = torch.device('cpu')
    else:
        dev = torch.device('cpu')

    if cb: cb(f"Device: {dev.type.upper()}")

    # Auto tile size based on image and VRAM
    if tile == 0:  # 0 = auto
        img_w, img_h = img_pil.size
        tile = estimate_optimal_tile(img_w, img_h, model, device)
        if cb: cb(f"Auto tile size: {tile}")

    has_alpha = img_pil.mode == 'RGBA'
    if has_alpha:
        if cb: cb("RGBA detected: splitting RGB + Alpha channels")
        rgb = np.array(img_pil.convert('RGB'))
        alpha = np.array(img_pil.split()[-1])  # single channel
    else:
        rgb = np.array(img_pil.convert('RGB'))
        alpha = None

    # Upscale RGB with neural model
    if cb: cb(f"Upscaling RGB channels with model...")
    if cb: cb(f"Model: in_nc={getattr(model, 'in_nc', '?')}, out_nc={getattr(model, 'out_nc', '?')}, shuffle={getattr(model, 'shuffle_factor', '?')}, scale={scale}")
    if cb and hasattr(model, 'key_arr'): cb(f"First keys: {model.key_arr[:5]}")
    rgb_tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0)[None]
    rgb_tensor = rgb_tensor.permute(0, 3, 1, 2)

    from ldm_patched.modules.utils import tiled_scale

    # Detect actual output channels
    out_channels = getattr(model, 'out_nc', 3)
    if out_channels != 3:
        if cb: cb(f"Non-standard output: {out_channels} channels")

    # No Tile mode: use full image as one tile
    no_tile_mode = (tile == -1)
    if no_tile_mode:
        h, w = rgb_tensor.shape[2], rgb_tensor.shape[3]
        tile = max(w, h) + 1  # larger than image = no tiling
        if cb: cb(f"No Tile mode: processing full image ({w}x{h})")

    overlap = 32
    max_retries = 10 if no_tile_mode else 5
    retry_count = 0
    use_cpu_fallback = False

    while retry_count < max_retries:
        try:
            # Create fresh tensor on current device
            if use_cpu_fallback:
                cur_dev = torch.device('cpu')
            else:
                cur_dev = dev

            t = rgb_tensor.to(cur_dev)
            # ONNX backends don't support .to()
            if backend not in ('openvino', 'onnx_dml'):
                model.to(cur_dev)

            h, w = t.shape[2], t.shape[3]
            steps = max(1, _count_tiles(w, h, tile, tile, overlap))
            if cb: cb(f"Tile size: {tile}, ~{steps} tiles, device: {cur_dev.type.upper()}")

            # Use unified inference for all backends
            _backend = backend
            _model = model
            tiled_result = tiled_scale(
                t, lambda a: run_inference(_backend, _model, a),
                tile_x=tile, tile_y=tile,
                overlap=overlap,
                upscale_amount=scale,
                out_channels=out_channels,
            )

            # On success, free the input tensor
            del t
            if cur_dev.type == 'cuda':
                torch.cuda.empty_cache()
            break

        except Exception as e:
            err_str = str(e).lower()
            is_vram_error = any(x in err_str for x in ['out of memory', 'cuda', 'cudnn', 'mapping_error', 'runtimeerror'])
            is_dml_error = any(x in err_str for x in ['directml', 'dml', 'not supported'])
            is_tensor_error = 'version_counter' in err_str or 'inference tensor' in err_str

            # DirectML tensor error — конвертируем в ONNX или fallback на CPU
            if is_tensor_error and backend == 'torch_dml':
                if _onnx_available:
                    if cb: cb("DirectML tensor error, switching to ONNX backend...")
                    try:
                        onnx_path = convert_to_onnx(model_path, arch)
                        model = load_onnx_model(onnx_path, 'onnx_dml')
                        backend = 'onnx_dml'
                        if cb: cb(f"Switched to ONNX Runtime")
                        continue  # Повторяем попытку
                    except Exception as conv_err:
                        if cb: cb(f"ONNX conversion failed: {conv_err}")
                else:
                    # onnxruntime не установлен — fallback на CPU
                    if cb: cb("DirectML tensor error, falling back to CPU...")
                    use_cpu_fallback = True
                    continue  # Повторяем попытку на CPU

            # Full cleanup on error
            try:
                del t
            except:
                pass
            try:
                if backend not in ('openvino', 'onnx_dml'):
                    model.cpu()
            except:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            if _dml_available:
                try:
                    torch_directml.gc()
                except Exception:
                    pass
            gc.collect()

            if (is_vram_error or is_dml_error) and retry_count < max_retries - 1:
                retry_count += 1

                if no_tile_mode:
                    h, w = rgb_tensor.shape[2], rgb_tensor.shape[3]
                    tile = min(w, h) // 2
                    if cb: cb(f"No Tile failed, auto-switching to tile={tile}")
                    no_tile_mode = False
                elif is_dml_error and not use_cpu_fallback:
                    # DML doesn't support this op, fall back to CPU
                    use_cpu_fallback = True
                    if cb: cb(f"DML unsupported op, trying CPU...")
                elif not use_cpu_fallback and dev.type == 'cuda' and tile <= 256:
                    # After small tile fails on GPU, try CPU
                    use_cpu_fallback = True
                    if cb: cb(f"GPU failed with tile={tile}, trying CPU...")
                else:
                    tile //= 2

                if tile < 128:
                    tile = 128
                if cb: cb(f"Retry {retry_count}: tile={tile}, device={'CPU' if use_cpu_fallback else dev.type.upper()}")
            else:
                raise ValueError(f"GPU error after {retry_count} retries: {e}. Try a smaller image or lower tile size.")

    # Cleanup after successful upscale
    if backend not in ('openvino', 'onnx_dml'):
        model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if cb: cb("Decoding RGB...")
    result = torch.clamp(tiled_result.movedim(-3, -1), min=0, max=1.0)
    rgb_out = (result[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    # Upscale alpha with Lanczos (clean edges, no artifacts)
    if alpha is not None:
        if cb: cb("Upscaling Alpha channel with Lanczos...")
        rw, rh = rgb_out.shape[1], rgb_out.shape[0]
        alpha_pil = Image.fromarray(alpha)
        alpha_up = alpha_pil.resize((rw, rh), Image.LANCZOS)
        alpha_np = np.array(alpha_up)
        # Combine
        out = np.dstack([rgb_out, alpha_np])
        if cb: cb("Merged RGB + Alpha -> RGBA")
    else:
        out = rgb_out

    actual_device = 'CPU' if use_cpu_fallback else dev.type.upper()
    return out, scale, actual_device, tile


def _count_tiles(w, h, tx, ty, ov):
    n = 0
    for y in range(0, h, ty - ov):
        for x in range(0, w, tx - ov):
            n += 1
    return n


@app.get("/", response_class=HTMLResponse)
async def index():
    with open(os.path.join(root, "upscale_webui.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/api/models")
async def api_models():
    items = []
    for p in get_all_models():
        name = os.path.basename(p)
        items.append({"id": p, "name": name})
    return JSONResponse(content={"models": items})


def _prepare_image(img, bg_mode):
    """Apply background compositing if needed. Returns (processed_img, original_for_compare)."""
    if bg_mode in ("white", "black") and img.mode == "RGBA":
        color = (255, 255, 255) if bg_mode == "white" else (0, 0, 0)
        print(f"  BG: compositing RGBA onto {bg_mode} background")
        bg = Image.new("RGB", img.size, color)
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img


def _make_quality_thumb(img, original_size, fmt='JPEG', quality=70):
    """Create high-quality thumbnail: resize to original size + JPEG."""
    w, h = img.size
    ow, oh = original_size

    # Crop disabled for now (will revisit later)
    # crop_pct = 0.15
    # crop_l = int(w * crop_pct)
    # crop_r = int(w * (1 - crop_pct))
    # crop_t = int(h * crop_pct)
    # crop_b = int(h * (1 - crop_pct))
    # cropped = img.crop((crop_l, crop_t, crop_r, crop_b))

    # Resize to original image dimensions
    resized = img.resize((ow, oh), Image.LANCZOS)

    # Convert to RGB if needed (JPEG doesn't support alpha)
    if resized.mode == 'RGBA':
        resized = resized.convert('RGB')

    # Save as JPEG with quality
    buf = io.BytesIO()
    resized.save(buf, format=fmt, quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def _img_to_base64(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.post("/api/upscale")
async def api_upscale(
    file: UploadFile = File(...),
    model: str = Form(...),
    tile_size: int = Form(512),
    bg_mode: str = Form("none"),
    device: str = Form("auto"),
):
    try:
        if not os.path.isfile(model):
            raise HTTPException(400, f"Model not found: {model}")

        raw = await file.read()
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        model_name = os.path.basename(model)

        img = _prepare_image(img, bg_mode)

        print(f"[Upscale] {file.filename} {w}x{h} | model={model_name} | tile={tile_size} | mode={img.mode} | bg={bg_mode} | device={device}")
        t0 = time.time()

        def cb(msg):
            print(f"  [{time.time()-t0:.1f}s] {msg}")

        result_np, scale, used_device, used_tile = upscale_image(img, model, tile_size, cb=cb, device=device)
        elapsed = time.time() - t0

        if result_np.shape[2] == 4:
            ri = Image.fromarray(result_np, 'RGBA')
        else:
            ri = Image.fromarray(result_np)
        rw, rh = ri.size

        fn = f"{os.path.splitext(file.filename)[0]}_{uuid.uuid4().hex[:8]}.png"
        ri.save(os.path.join(UPSCALE_DIR, fn), "PNG")

        b64 = _img_to_base64(ri)
        mpx_out = (rw * rh) / 1e6

        print(f"  Done: {w}x{h} -> {rw}x{rh}, {scale}x, {elapsed:.1f}s, model={model_name}")

        return JSONResponse({
            "success": True,
            "image": b64,
            "filename": fn,
            "original_size": f"{w}x{h}",
            "result_size": f"{rw}x{rh}",
            "elapsed": round(elapsed, 1),
            "scale": scale,
            "speed": f"{mpx_out / max(elapsed, 0.01):.2f} MP/s",
            "device": used_device,
            "tile_used": used_tile,
        })
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))


@app.post("/api/upscale-compare")
async def api_upscale_compare(
    file: UploadFile = File(...),
    model: str = Form(...),
    tile_size: int = Form(512),
    bg_mode: str = Form("none"),
    device: str = Form("auto"),
):
    try:
        if not os.path.isfile(model):
            raise HTTPException(400, f"Model not found: {model}")

        raw = await file.read()
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        model_name = os.path.basename(model)

        # Save original for comparison (before bg composite)
        original_b64 = _img_to_base64(img)

        img = _prepare_image(img, bg_mode)

        print(f"[Compare] {file.filename} {w}x{h} | model={model_name} | tile={tile_size} | bg={bg_mode} | device={device}")
        t0 = time.time()

        def cb(msg):
            print(f"  [{time.time()-t0:.1f}s] {msg}")

        result_np, scale, used_device, used_tile = upscale_image(img, model, tile_size, cb=cb, device=device)
        elapsed = time.time() - t0

        if result_np.shape[2] == 4:
            ri = Image.fromarray(result_np, 'RGBA')
        else:
            ri = Image.fromarray(result_np)
        rw, rh = ri.size

        fn = f"{os.path.splitext(file.filename)[0]}_{uuid.uuid4().hex[:8]}.png"
        ri.save(os.path.join(UPSCALE_DIR, fn), "PNG")

        result_b64 = _img_to_base64(ri)
        mpx_out = (rw * rh) / 1e6

        print(f"  Done: {w}x{h} -> {rw}x{rh}, {scale}x, {elapsed:.1f}s, model={model_name}")

        return JSONResponse({
            "success": True,
            "original": original_b64,
            "result": result_b64,
            "filename": fn,
            "original_size": f"{w}x{h}",
            "result_size": f"{rw}x{rh}",
            "elapsed": round(elapsed, 1),
            "scale": scale,
            "speed": f"{mpx_out / max(elapsed, 0.01):.2f} MP/s",
            "device": used_device,
            "tile_used": used_tile,
        })
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))


@app.post("/api/batch-upscale")
async def api_batch_upscale(
    source_dir: str = Form(...),
    dest_dir: str = Form(...),
    model: str = Form(...),
    tile_size: int = Form(512),
    bg_mode: str = Form("none"),
    device: str = Form("auto"),
    suffix: str = Form(""),
):
    """Batch upscale with SSE progress streaming."""
    from fastapi.responses import StreamingResponse
    import json

    if not os.path.isdir(source_dir):
        raise HTTPException(400, f"Source directory not found: {source_dir}")
    if not os.path.isfile(model):
        raise HTTPException(400, f"Model not found: {model}")

    os.makedirs(dest_dir, exist_ok=True)

    img_exts = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff', '.tif'}
    files = sorted([
        f for f in os.listdir(source_dir)
        if os.path.splitext(f)[1].lower() in img_exts
    ])

    if not files:
        raise HTTPException(400, f"No images found in {source_dir}")

    model_name = os.path.basename(model)
    total = len(files)

    def generate():
        results = []
        errors = []
        t0 = time.time()

        print(f"[Batch] {total} images | model={model_name} | tile={tile_size} | device={device} | suffix={suffix}")
        yield f"event: start\ndata: {json.dumps({'total': total, 'model': model_name})}\n\n"

        for i, fname in enumerate(files):
            src_path = os.path.join(source_dir, fname)
            file_t0 = time.time()

            # Progress: processing
            yield f"event: progress\ndata: {json.dumps({'current': i+1, 'total': total, 'file': fname, 'status': 'processing'})}\n\n"

            try:
                img = Image.open(src_path)
                w, h = img.size

                img = _prepare_image(img, bg_mode)

                result_np, scale, used_device, used_tile = upscale_image(
                    img, model, tile_size, device=device,
                    cb=lambda msg: print(f"  [{i+1}/{total}] {fname}: {msg}")
                )

                file_elapsed = time.time() - file_t0
                if result_np.shape[2] == 4:
                    ri = Image.fromarray(result_np, 'RGBA')
                else:
                    ri = Image.fromarray(result_np)

                base, ext = os.path.splitext(fname)
                out_name = f"{base}{suffix}.png"
                ri.save(os.path.join(dest_dir, out_name), "PNG")

                mpx_out = (ri.width * ri.height) / 1e6
                speed = f"{mpx_out / max(file_elapsed, 0.01):.2f} MP/s"

                thumb_b64 = _make_quality_thumb(ri, (w, h))

                result_data = {
                    "file": fname,
                    "output": out_name,
                    "original_size": f"{w}x{h}",
                    "result_size": f"{ri.width}x{ri.height}",
                    "elapsed": round(file_elapsed, 1),
                    "scale": scale,
                    "speed": speed,
                    "device": used_device,
                    "tile": used_tile,
                    "thumb": thumb_b64,
                }
                results.append(result_data)

                print(f"  [{i+1}/{total}] {fname} -> {out_name} ({ri.width}x{ri.height}), {file_elapsed:.1f}s, {speed}")

                # Progress: file done
                yield f"event: file_done\ndata: {json.dumps({'current': i+1, 'total': total, 'file': fname, 'output': out_name, 'elapsed': round(file_elapsed, 1), 'speed': speed, 'device': used_device, 'tile': used_tile, 'result_size': f'{ri.width}x{ri.height}', 'thumb': thumb_b64})}\n\n"

            except Exception as e:
                errors.append({"file": fname, "error": str(e)})
                print(f"  [{i+1}/{total}] ERROR {fname}: {e}")
                yield f"event: file_error\ndata: {json.dumps({'current': i+1, 'total': total, 'file': fname, 'error': str(e)})}\n\n"

        total_time = time.time() - t0
        print(f"[Batch] Done: {len(results)} success, {len(errors)} errors, {total_time:.1f}s")

        # Final result
        yield f"event: done\ndata: {json.dumps({'success': True, 'total': total, 'completed': len(results), 'errors': len(errors), 'elapsed': round(total_time, 1), 'results': results, 'error_list': errors})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/api/list-dir")
async def api_list_dir(path: str = ""):
    """List subdirectories for folder picker."""
    if not path:
        # Return drives on Windows
        if os.name == 'nt':
            import string
            drives = [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
            return JSONResponse({"path": "", "drives": drives, "dirs": []})
        path = "/"

    if not os.path.isdir(path):
        return JSONResponse({"error": "Directory not found"}, status_code=400)

    try:
        entries = []
        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            if os.path.isdir(full) and not name.startswith('.'):
                entries.append(name)
        parent = os.path.dirname(path.rstrip(os.sep))
        return JSONResponse({"path": path, "parent": parent, "dirs": entries})
    except PermissionError:
        return JSONResponse({"error": "Access denied"}, status_code=403)


@app.post("/api/clear-gpu")
async def api_clear_gpu():
    try:
        clear_gpu()
        _model_cache.clear()
        gc.collect()
        return JSONResponse({"success": True, "message": "GPU memory cleared"})
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"success": False, "message": str(e)})


@app.get("/api/gpu-info")
async def api_gpu_info():
    info = {"cuda": False, "directml": False, "openvino": False, "onnx": False}
    cached_models = len(_model_cache)

    # CUDA info
    if torch.cuda.is_available():
        try:
            allocated = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            total = torch.cuda.get_device_properties(0).total_memory / 1024**2
            info.update({
                "cuda": True,
                "device": torch.cuda.get_device_name(0),
                "allocated_mb": round(allocated, 1),
                "reserved_mb": round(reserved, 1),
                "total_mb": round(total, 1),
            })
        except Exception as e:
            info["cuda"] = True
            info["error"] = str(e)

    # DirectML info
    if _dml_available:
        try:
            dml_dev = torch_directml.device()
            dml_name = torch_directml.device_name(0) if hasattr(torch_directml, 'device_name') else "Intel/AMD GPU"
            info["directml"] = True
            info["dml_device"] = str(dml_dev)
            info["dml_device_name"] = str(dml_name)
        except Exception:
            info["directml"] = False

    # Backend info
    info["openvino"] = _ov_available
    info["onnx"] = _onnx_available
    info["backend"] = get_inference_backend()

    info["cached_models"] = cached_models
    return JSONResponse(info)


@app.post("/api/open")
async def api_open(path: str = Form(...), mode: str = Form("file")):
    """Open file or folder in OS."""
    try:
        if mode == "folder":
            subprocess.Popen(["explorer", path])
        else:
            os.startfile(path)
        return JSONResponse({"success": True})
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/benchmark")
async def api_benchmark(
    file: UploadFile = File(...),
    dest_dir: str = Form(...),
    tile_size: int = Form(512),
    bg_mode: str = Form("none"),
    device: str = Form("auto"),
):
    """Benchmark: upscale one image with all available models."""
    from fastapi.responses import StreamingResponse
    import json

    os.makedirs(dest_dir, exist_ok=True)

    raw = await file.read()
    img = Image.open(io.BytesIO(raw))
    base_name = os.path.splitext(file.filename)[0]

    models = get_all_models()
    if not models:
        raise HTTPException(400, "No models found")

    def generate():
        t0 = time.time()
        results = []
        errors = []
        timeouts = []

        yield f"event: start\ndata: {json.dumps({'total': len(models), 'file': file.filename})}\n\n"

        for i, model_path in enumerate(models):
            model_name = os.path.basename(model_path)
            file_t0 = time.time()
            out_name = f"{base_name}_{model_name}.png"

            yield f"event: progress\ndata: {json.dumps({'current': i+1, 'total': len(models), 'model': model_name, 'status': 'loading'})}\n\n"

            print(f"[Benchmark] [{i+1}/{len(models)}] {model_name}")

            # Try GPU first, then CPU
            tried_cpu = False
            for attempt_device in ([device, 'cpu'] if device != 'cpu' else ['cpu']):
                try:
                    img_copy = img.copy()
                    img_copy = _prepare_image(img_copy, bg_mode)

                    # Check if model is compatible
                    model = load_model(model_path)
                    if not hasattr(model, 'in_nc') or not hasattr(model, 'out_nc'):
                        raise ValueError("Incompatible model format")
                    if model.out_nc != 3:
                        raise ValueError(f"Model outputs {model.out_nc} channels instead of 3")
                    if model.scale < 2:
                        raise ValueError(f"Model scale is {model.scale} (need >= 2)")

                    # Try with timeout
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                        future = executor.submit(
                            upscale_image, img_copy, model_path, tile_size,
                            device=attempt_device
                        )
                        try:
                            result_np, scale, used_device, used_tile = future.result(timeout=120)
                        except concurrent.futures.TimeoutError:
                            raise TimeoutError(f"Model timed out after 120s")

                    file_elapsed = time.time() - file_t0

                    if result_np.shape[2] == 4:
                        ri = Image.fromarray(result_np, 'RGBA')
                    else:
                        ri = Image.fromarray(result_np)

                    ri.save(os.path.join(dest_dir, out_name), "PNG")

                    # Create quality thumbnail
                    thumb_b64 = _make_quality_thumb(ri, (img.width, img.height))

                    mpx_out = (ri.width * ri.height) / 1e6
                    speed = f"{mpx_out / max(file_elapsed, 0.01):.2f} MP/s"

                    result_data = {
                        "model": model_name,
                        "output": out_name,
                        "original_size": f"{img.width}x{img.height}",
                        "result_size": f"{ri.width}x{ri.height}",
                        "elapsed": round(file_elapsed, 1),
                        "scale": scale,
                        "speed": speed,
                        "device": used_device,
                        "tile": used_tile,
                        "thumb": thumb_b64,
                    }
                    results.append(result_data)

                    print(f"  Done: {file_elapsed:.1f}s, {used_device}, tile={used_tile}, {speed}")

                    yield f"event: file_done\ndata: {json.dumps(result_data | {'current': i+1, 'total': len(models)})}\n\n"

                    # Force unload model from GPU
                    clear_gpu()
                    _model_cache.clear()
                    gc.collect()

                    break  # Success, no need to try CPU

                except Exception as e:
                    err_str = str(e).lower()
                    is_vram_error = any(x in err_str for x in ['out of memory', 'cuda', 'cudnn', 'mapping_error'])

                    # Cleanup
                    try:
                        model.cpu()
                    except:
                        pass
                    torch.cuda.empty_cache()
                    gc.collect()

                    if is_vram_error and attempt_device != 'cpu' and device != 'cpu':
                        # Try CPU next
                        print(f"  GPU failed ({e}), trying CPU...")
                        yield f"event: progress\ndata: {json.dumps({'current': i+1, 'total': len(models), 'model': model_name, 'status': f'GPU failed, trying CPU...'})}\n\n"
                        tried_cpu = True
                        continue
                    else:
                        # Skip this model
                        error_msg = str(e)
                        if "timed out" in error_msg.lower():
                            timeouts.append(model_name)
                            print(f"  Timeout: {model_name}")
                        else:
                            errors.append({"model": model_name, "error": error_msg})
                            print(f"  Error: {error_msg}")

                        yield f"event: file_error\ndata: {json.dumps({'current': i+1, 'total': len(models), 'model': model_name, 'error': error_msg})}\n\n"
                        break

        total_time = time.time() - t0
        print(f"[Benchmark] Done: {len(results)} success, {len(errors)} errors, {len(timeouts)} timeouts, {total_time:.1f}s")

        yield f"event: done\ndata: {json.dumps({'success': True, 'total': len(models), 'completed': len(results), 'errors': len(errors), 'timeouts': len(timeouts), 'elapsed': round(total_time, 1), 'results': results, 'error_list': errors, 'timeout_list': timeouts})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/api/pick-folder")
async def api_pick_folder():
    """Open native OS folder picker dialog."""
    import threading
    result = {"path": ""}

    def pick():
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            path = filedialog.askdirectory(title="Select Folder")
            result["path"] = path or ""
            root.destroy()
        except Exception as e:
            print(f"Folder picker error: {e}")
            result["error"] = str(e)

    t = threading.Thread(target=pick)
    t.start()
    t.join(timeout=60)

    if "error" in result:
        raise HTTPException(500, result["error"])
    return JSONResponse({"path": result["path"]})


@app.get("/api/download/{filename}")
async def api_download(filename: str):
    p = os.path.join(UPSCALE_DIR, filename)
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p, filename=filename, media_type="image/png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7866)
    a = parser.parse_args()

    print(f"Upscale WebUI v3")
    models = get_all_models()
    print(f"Models ({len(models)}): {[os.path.basename(m) for m in models]}")
    backend = get_inference_backend()
    print(f"Backend: {backend}")
    if backend == 'torch_dml':
        print("  WARNING: torch_directml may not work with tiled_scale.")
        print("  Install onnxruntime-directml: pip install onnxruntime-directml")
    devices = get_available_devices()
    print(f"Devices: {', '.join(devices)}")
    if torch.cuda.is_available():
        print(f"CUDA: {torch.cuda.get_device_name(0)}")
    if _dml_available:
        try:
            dml_name = torch_directml.device_name(0) if hasattr(torch_directml, 'device_name') else "DirectML"
            print(f"DirectML: {dml_name}")
        except Exception:
            print(f"DirectML: available")
    if _ov_available:
        print(f"OpenVINO: available")
    if _onnx_available:
        print(f"ONNX Runtime: available")
    print(f"Listening on: http://{a.listen}:{a.port}")
    print(f"Local:   http://127.0.0.1:{a.port}")
    import socket
    try:
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        print(f"Network: http://{local_ip}:{a.port}")
    except:
        pass
    uvicorn.run(app, host=a.listen, port=a.port)
