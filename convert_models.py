"""
Convert .pth models to ONNX format for Intel GPU inference.

Usage:
  python convert_models.py                    # Convert all models
  python convert_models.py --model path.pth   # Convert specific model
  python convert_models.py --force            # Force re-conversion
"""
import os, sys, torch, re, argparse, time

root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, root)
os.chdir(root)

from modules.config import path_upscale_models

# Use absolute path for ONNX output
ONNX_DIR = os.path.abspath(os.path.join(path_upscale_models, '..', 'onnx_models'))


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


def convert_model(model_path, force=False):
    """Convert a single .pth model to .onnx format."""
    onnx_name = os.path.splitext(os.path.basename(model_path))[0] + '.onnx'
    onnx_path = os.path.join(ONNX_DIR, onnx_name)

    # Check cache
    if not force and os.path.exists(onnx_path):
        pth_mtime = os.path.getmtime(model_path)
        onnx_mtime = os.path.getmtime(onnx_path)
        if onnx_mtime >= pth_mtime:
            print(f"  SKIP (up-to-date): {onnx_name}")
            return onnx_path

    print(f"  Converting: {os.path.basename(model_path)}")
    os.makedirs(ONNX_DIR, exist_ok=True)

    t0 = time.time()

    # Load state dict
    sd = torch.load(model_path, weights_only=True, map_location='cpu')
    inner = _unwrap_state_dict(sd)
    arch = detect_arch(inner)
    print(f"    Architecture: {arch}")

    # Create model
    if arch == 'rrdb':
        from ldm_patched.pfn.architecture.RRDB import RRDBNet
        model = RRDBNet(inner)
    elif arch == 'srvgg':
        from ldm_patched.pfn.architecture.SRVGG import SRVGGNetCompact
        model = SRVGGNetCompact(inner)
    elif arch == 'swinir':
        from ldm_patched.pfn.architecture.SwinIR import SwinIR
        model = SwinIR(inner)
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    model.cpu().eval()
    in_nc = getattr(model, 'in_nc', 3)
    print(f"    in_nc={in_nc}, out_nc={getattr(model, 'out_nc', 3)}, scale={getattr(model, 'scale', '?')}")

    # Test forward pass
    dummy = torch.randn(1, in_nc, 64, 64)
    with torch.no_grad():
        test_out = model(dummy)
    print(f"    Test: {dummy.shape} -> {test_out.shape}")

    # Export to ONNX
    print(f"    Exporting to ONNX...")
    print(f"    Output: {onnx_path}")
    torch.onnx.export(
        model, dummy, onnx_path,
        opset_version=18,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch', 2: 'height', 3: 'width'},
                      'output': {0: 'batch', 2: 'height', 3: 'width'}},
    )

    # Verify file was created
    if not os.path.exists(onnx_path):
        print(f"    ERROR: ONNX file not created at {onnx_path}")
        return None

    elapsed = time.time() - t0
    size_mb = os.path.getsize(onnx_path) / 1024 / 1024
    print(f"    Saved: {onnx_name} ({size_mb:.1f} MB, {elapsed:.1f}s)")

    # Verify with ONNX Runtime
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        result = sess.run(None, {'input': dummy.numpy()})[0]
        print(f"    Verify: OK (output shape={result.shape})")
    except ImportError:
        print(f"    Verify: SKIP (onnxruntime not installed)")
    except Exception as e:
        print(f"    Verify: WARNING ({e})")

    return onnx_path


def main():
    parser = argparse.ArgumentParser(description="Convert .pth models to ONNX for Intel GPU inference")
    parser.add_argument('--model', help="Convert specific model file")
    parser.add_argument('--dir', default=path_upscale_models, help="Source models directory")
    parser.add_argument('--force', action='store_true', help="Force re-conversion")
    args = parser.parse_args()

    print("=" * 50)
    print("  Model Converter (PyTorch -> ONNX)")
    print("=" * 50)
    print()
    print(f"Source: {args.dir}")
    print(f"Output: {ONNX_DIR}")
    print()

    if args.model:
        if not os.path.exists(args.model):
            print(f"ERROR: Model not found: {args.model}")
            sys.exit(1)
        convert_model(args.model, force=args.force)
    else:
        if not os.path.isdir(args.dir):
            print(f"ERROR: Directory not found: {args.dir}")
            sys.exit(1)

        models = sorted([f for f in os.listdir(args.dir) if f.endswith('.pth')])
        if not models:
            print(f"No .pth models found in {args.dir}")
            sys.exit(1)

        print(f"Found {len(models)} model(s):")
        for f in models:
            print(f"  - {f}")
        print()

        success = 0
        failed = 0
        for f in models:
            try:
                result = convert_model(os.path.join(args.dir, f), force=args.force)
                if result:
                    success += 1
                else:
                    failed += 1
            except Exception as e:
                print(f"  ERROR: {f}: {e}")
                failed += 1

        print()
        print(f"Results: {success} converted, {failed} failed")

    print()
    print("=" * 50)
    print("  Done!")
    print("=" * 50)


if __name__ == '__main__':
    main()
