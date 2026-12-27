import torch


def to_latent_index(points, stride, height, width):
    if not torch.is_tensor(points):
        points = torch.as_tensor(points)
    points = points.to(dtype=torch.long)
    xs = (points[:, 0] // stride).clamp(0, width - 1)
    ys = (points[:, 1] // stride).clamp(0, height - 1)
    return xs, ys


def copy_and_paste(source_latent, target_latent, source_px, target_px, stride):
    _, _, height, width = target_latent.shape
    src_x, src_y = to_latent_index(source_px, stride, height, width)
    dst_x, dst_y = to_latent_index(target_px, stride, height, width)
    edited = target_latent.clone()
    edited[0, :, dst_y, dst_x] = source_latent[0, :, src_y, src_x]
    return edited


def blur_source(latent, source_px, stride, noise_scale):
    if noise_scale <= 0:
        return latent
    _, _, height, width = latent.shape
    xs, ys = to_latent_index(source_px, stride, height, width)
    edited = latent.clone()
    keep = (1.0 - noise_scale ** 2) ** 0.5 if noise_scale < 1 else 0.0
    edited[0, :, ys, xs] = edited[0, :, ys, xs] * keep + torch.randn_like(edited[0, :, ys, xs]) * noise_scale
    return edited
