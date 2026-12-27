import torch

from attnflow.latent import blur_source, copy_and_paste
from attnflow.objectives import consistency_loss, content_region_loss, resize_mask


def sigma_schedule(start_t, steps):
    # Index 0 is clean. The last index is start_t, the noisiest latent we reach.
    return torch.linspace(0.0, float(start_t), steps + 1)


def run_drag(
    backend,
    image_rgb,
    source_px,
    target_px,
    prompt,
    steps=12,
    start_t=0.4,
    end_t=0.3,
    noise_scale=0.6,
    seed=42,
    guidance=False,
    g_weight=150.0,
    loss_mode="keep",
    content_mask=None,
    update_cap=0.2,
    inner_steps=0,
    latent_step=8.0,
):
    torch.manual_seed(seed)
    latent = backend.encode(image_rgb)
    backend.prepare(prompt)
    sigmas = sigma_schedule(start_t, steps).to(latent.device)
    print(
        f"latent {tuple(latent.shape)} stride {backend.latent_stride} "
        f"sigmas {float(sigmas[0]):.3f}->{float(sigmas[-1]):.3f} steps {steps}",
        flush=True,
    )

    trajectory = [latent.clone()]
    for index in range(steps):
        with torch.no_grad():
            velocity = backend.velocity(latent, float(sigmas[index]))
        latent = latent + (sigmas[index + 1] - sigmas[index]) * velocity
        trajectory.append(latent.clone())
        print(f"invert {index + 1}/{steps} sigma {float(sigmas[index + 1]):.3f}", flush=True)

    latent = blur_source(trajectory[-1], source_px, backend.latent_stride, noise_scale)
    for index in range(steps, 0, -1):
        sigma = float(sigmas[index])
        if sigma >= end_t:
            latent = copy_and_paste(
                trajectory[index], latent, source_px, target_px, backend.latent_stride
            )
        if guidance and inner_steps > 0:
            latent = _optimize_content_latent(
                backend,
                latent,
                trajectory[index],
                sigma,
                content_mask,
                inner_steps,
                latent_step,
            )
            with torch.no_grad():
                velocity = backend.velocity(latent, sigma)
        elif guidance:
            velocity = _guided_velocity(
                backend,
                latent,
                trajectory[index],
                sigma,
                g_weight,
                loss_mode=loss_mode,
                content_mask=content_mask,
                update_cap=update_cap,
            )
        else:
            with torch.no_grad():
                velocity = backend.velocity(latent, sigma)
        latent = latent + (sigmas[index - 1] - sigmas[index]) * velocity
        print(f"denoise {steps - index + 1}/{steps} sigma {float(sigmas[index - 1]):.3f}", flush=True)

    return backend.decode(latent)


def _guided_velocity(
    backend,
    latent,
    reference,
    sigma,
    g_weight,
    loss_mode="keep",
    content_mask=None,
    update_cap=0.2,
):
    backend.bank.begin("ori")
    with torch.no_grad():
        backend.velocity(reference, sigma)
    latent_in = latent.detach().requires_grad_(True)
    backend.bank.begin("edit")
    velocity = backend.velocity(latent_in, sigma)
    if loss_mode == "content":
        token_mask = resize_mask(content_mask, backend.bank.grid, latent_in.device)
        loss = content_region_loss(backend.bank, token_mask[0, 0])
    elif loss_mode == "keep":
        loss = consistency_loss(backend.bank)
    else:
        raise ValueError(loss_mode)
    if not loss.requires_grad:
        raise RuntimeError("consistency loss is not connected to the latent")
    grad = torch.autograd.grad(loss, latent_in)[0]
    if loss_mode == "content":
        latent_mask = resize_mask(content_mask, grad.shape[-2:], grad.device)
        grad = grad * latent_mask.to(grad.dtype)
    update = g_weight * float(sigma) * grad
    velocity_norm = velocity.detach().float().norm().clamp(min=1e-8)
    update_norm = update.detach().float().norm().clamp(min=1e-8)
    scale = 1.0
    if update_cap > 0 and update_norm > update_cap * velocity_norm:
        scale = float(update_cap * velocity_norm / update_norm)
        update = update * scale
    print(
        f"guidance loss {float(loss.detach()):.5f} grad {float(grad.detach().norm()):.5f} "
        f"update {float(update_norm):.5f} velocity {float(velocity_norm):.5f} scale {scale:.3f}",
        flush=True,
    )
    backend.bank.enabled = False
    return (velocity + update).detach()


def _optimize_content_latent(backend, latent, reference, sigma, content_mask, inner_steps, step_size):
    # DragDiffusion updates the latent itself for several steps at a fixed
    # noise level. One correction added onto the velocity is removed by the
    # later denoising steps.
    for step_index in range(inner_steps):
        backend.bank.begin("ori")
        with torch.no_grad():
            backend.velocity(reference, sigma)
        latent_in = latent.detach().requires_grad_(True)
        backend.bank.begin("edit")
        backend.velocity(latent_in, sigma)
        token_mask = resize_mask(content_mask, backend.bank.grid, latent_in.device)
        loss = content_region_loss(backend.bank, token_mask[0, 0])
        grad = torch.autograd.grad(loss, latent_in)[0]
        latent_mask = resize_mask(content_mask, grad.shape[-2:], grad.device).to(grad.dtype)
        grad = grad * latent_mask
        grad_norm = grad.detach().float().norm().clamp(min=1e-8)
        latent = (latent_in - step_size * grad / grad_norm).detach()
        print(
            f"inner {step_index + 1}/{inner_steps} sigma {sigma:.3f} "
            f"loss {float(loss.detach()):.5f} step {step_size}",
            flush=True,
        )
        backend.bank.enabled = False
    return latent
