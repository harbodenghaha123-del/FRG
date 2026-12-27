"""Round-trip one image through a local codec without loading the DiT."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = "/sharefiles4/denghaobo/models/AttnDragFrontier"
MODELS = {
    "zimage": os.path.join(WEIGHTS, "Z-Image"),
    "flux2": os.path.join(WEIGHTS, "FLUX.2-klein-base-4B"),
    "longcat": os.path.join(WEIGHTS, "LongCat-Image"),
    "moss": os.path.join(WEIGHTS, "MOSS-Image-Base"),
    "sana": os.path.join(WEIGHTS, "SANA1.5_1.6B_1024px_diffusers"),
}


def require_files(name):
    model_dir = MODELS[name]
    needed = [
        os.path.join(model_dir, "vae", "config.json"),
        os.path.join(model_dir, "vae", "diffusion_pytorch_model.safetensors"),
    ]
    missing = [path for path in needed if not os.path.isfile(path)]
    if missing:
        raise SystemExit("missing weight files:\n" + "\n".join(missing))
    return model_dir


def pick_device():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Run this on Atlas, not on the Windows machine.")
    chosen = None
    for index in range(torch.cuda.device_count()):
        gpu_name = torch.cuda.get_device_name(index)
        print(f"gpu {index}: {gpu_name}")
        if chosen is None and "4090" in gpu_name:
            chosen = index
    if chosen is None:
        raise SystemExit("No RTX 4090 is visible. Do not use the 5090 with an older PyTorch build.")
    torch.cuda.set_device(chosen)
    print(f"using gpu {chosen}: {torch.cuda.get_device_name(chosen)}")
    return torch.device(f"cuda:{chosen}")


def load_image(path, size):
    import numpy as np
    import torch
    from PIL import Image

    if path:
        image = Image.open(path).convert("RGB")
        image = image.resize((size, size), Image.Resampling.LANCZOS)
        array = np.asarray(image).astype("float32") / 255.0
    else:
        yy, xx = np.mgrid[0:size, 0:size]
        array = np.stack(
            [
                xx / max(size - 1, 1),
                yy / max(size - 1, 1),
                0.5 * np.ones((size, size), dtype=np.float32),
            ],
            axis=-1,
        ).astype("float32")
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return tensor * 2.0 - 1.0


def patchify(latents):
    batch, channels, height, width = latents.shape
    latents = latents.view(batch, channels, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(batch, channels * 4, height // 2, width // 2)


def unpatchify(latents):
    batch, channels, height, width = latents.shape
    latents = latents.reshape(batch, channels // 4, 2, 2, height, width)
    latents = latents.permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(batch, channels // 4, height * 2, width * 2)


def roundtrip_kl(model_dir, image, device):
    import torch
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(
        model_dir, subfolder="vae", torch_dtype=torch.float32, local_files_only=True
    )
    vae = vae.to(device).eval()
    scale = float(vae.config.scaling_factor)
    shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
    image = image.to(device)
    with torch.no_grad():
        posterior = vae.encode(image).latent_dist.mode()
        latent = (posterior - shift) * scale
        decoded = vae.decode(latent / scale + shift).sample
    return latent, decoded, f"stride=8 scale={scale} shift={shift}"


def roundtrip_flux2(model_dir, image, device):
    import torch
    from diffusers import AutoencoderKLFlux2

    vae = AutoencoderKLFlux2.from_pretrained(
        model_dir, subfolder="vae", torch_dtype=torch.float32, local_files_only=True
    )
    vae = vae.to(device).eval()
    image = image.to(device)
    eps = float(vae.config.batch_norm_eps)
    with torch.no_grad():
        posterior = vae.encode(image).latent_dist.mode()
        packed = patchify(posterior)
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(packed)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + eps).to(packed)
        latent = (packed - mean) / std
        restored = unpatchify(latent * std + mean)
        decoded = vae.decode(restored).sample
    return latent, decoded, "vae_grid=H/8 packed_grid=H/16 channels=128 bn-norm"


def roundtrip_dc(model_dir, image, device):
    import torch
    from diffusers import AutoencoderDC

    codec = AutoencoderDC.from_pretrained(
        model_dir, subfolder="vae", torch_dtype=torch.float32, local_files_only=True
    )
    codec = codec.to(device).eval()
    scale = float(codec.config.scaling_factor)
    with torch.no_grad():
        latent = codec.encode(image.to(device)).latent * scale
        decoded = codec.decode(latent / scale).sample
    return latent, decoded, f"stride=32 scale={scale} deterministic DC-AE"


def mae(image, decoded):
    restored = decoded.clamp(-1, 1)
    return float((restored - image.to(restored.device)).abs().mean())


def main():
    parser = argparse.ArgumentParser(description="Round-trip the downloaded codecs on Atlas.")
    parser.add_argument("--model", choices=[*MODELS, "both", "all"], default="both")
    parser.add_argument("--image", default="", help="Optional RGB image. A gradient is used when omitted.")
    parser.add_argument("--size", type=int, default=256, help="Square side, multiple of 16 (SANA: 32).")
    parser.add_argument("--device", choices=["4090", "cpu"], default="4090")
    args = parser.parse_args()
    groups = {"both": ["zimage", "flux2"], "all": list(MODELS)}
    names = groups.get(args.model, [args.model])
    multiple = 32 if "sana" in names else 16
    if args.size < multiple or args.size % multiple:
        raise SystemExit(f"--size must be a positive multiple of {multiple}")
    for name in names:
        require_files(name)

    try:
        import torch
        import diffusers
    except ImportError as exc:
        raise SystemExit(
            "PyTorch or Diffusers is missing. Create the attnflow environment first; see README.md.\n"
            + str(exc)
        ) from exc
    print(f"torch {torch.__version__} diffusers {diffusers.__version__}")

    device = torch.device("cpu") if args.device == "cpu" else pick_device()
    image = load_image(args.image or None, args.size)
    runners = {
        "zimage": (roundtrip_kl, 16, 8),
        "flux2": (roundtrip_flux2, 128, 16),
        "longcat": (roundtrip_kl, 16, 8),
        "moss": (roundtrip_flux2, 128, 16),
        "sana": (roundtrip_dc, 32, 32),
    }
    for name in names:
        print(f"--- {name} ---")
        run, channels, stride = runners[name]
        latent, decoded, detail = run(MODELS[name], image, device)
        side = args.size // stride
        if latent.shape != (1, channels, side, side) or decoded.shape != image.shape:
            raise RuntimeError(f"{name}: unexpected latent or reconstruction shape")
        if not (torch.isfinite(latent).all() and torch.isfinite(decoded).all()):
            raise RuntimeError(f"{name}: nonfinite codec output")
        print(f"latent {tuple(latent.shape)} {detail}")
        print(f"mae {mae(image, decoded):.6f}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    raise SystemExit(main())
