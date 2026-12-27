"""Load the downloaded VAEs and round-trip one image.

This is the first command the new project can run. It does not run the drag
loop. That loop is specified in plan.md and is not implemented yet.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = "/sharefiles4/denghaobo/models/AttnDragFrontier"
MODELS = {
    "zimage": os.path.join(WEIGHTS, "Z-Image"),
    "flux2": os.path.join(WEIGHTS, "FLUX.2-klein-base-4B"),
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


def roundtrip_zimage(model_dir, image, device):
    import torch
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32)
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

    vae = AutoencoderKLFlux2.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32)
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


def mae(image, decoded):
    import torch

    restored = decoded.clamp(-1, 1)
    return float((restored - image.to(restored.device)).abs().mean())


def main():
    parser = argparse.ArgumentParser(description="Round-trip the downloaded VAEs on Atlas.")
    parser.add_argument("--model", choices=["zimage", "flux2", "both"], default="both")
    parser.add_argument("--image", default="", help="Optional RGB image. A gradient is used when omitted.")
    parser.add_argument("--size", type=int, default=256, help="Square side, multiple of 16.")
    args = parser.parse_args()
    if args.size % 16 != 0:
        raise SystemExit("--size must be a multiple of 16")

    names = ["zimage", "flux2"] if args.model == "both" else [args.model]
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

    device = pick_device()
    image = load_image(args.image or None, args.size)
    runners = {"zimage": roundtrip_zimage, "flux2": roundtrip_flux2}
    for name in names:
        print(f"--- {name} ---")
        latent, decoded, detail = runners[name](MODELS[name], image, device)
        print(f"latent {tuple(latent.shape)} {detail}")
        print(f"mae {mae(image, decoded):.6f}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    raise SystemExit(main())
