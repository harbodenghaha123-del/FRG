# *************************************************************************
# Copyright (2023) ML Group @ RUC
# 
# Copyright (2023) SDE-Drag Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# *************************************************************************

import math
import os
import cv2
import PIL
import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image
from tqdm.auto import tqdm
from cycle_sde import (Sampler, get_img_latent, get_text_embed, load_model, set_seed)

vae, tokenizer, text_encoder, unet, scheduler = load_model()

def scale_schedule(begin, end, n, length, type='linear'):
    if type == 'constant':
        return end
    elif type == 'linear':
        return begin + (end - begin) * n / length
    elif type == 'cos':
        factor = (1 - math.cos(n * math.pi / length)) / 2
        return (1 - factor) * begin + factor * end
    else:
        raise NotImplementedError(type)

def forward(img, scheduler, sampler, steps, drag_t, lora_scale_min, text_embeddings):
    forward_sample = []
    forward_x_prev = []
    lora_scales = []
    cfg_scales = []

    latents = img
    drag_t = int(drag_t * steps)
    t_begin = steps - drag_t
    length = len(scheduler.timesteps[t_begin - 1:-1]) - 1

    index = 1

    forward_x_prev.append(latents)
    for t in tqdm(scheduler.timesteps[t_begin:].flip(dims=[0]), desc="Forward"):
        lora_scale = scale_schedule(1, lora_scale_min, index, length, type='cos')
        cfg_scale = scale_schedule(1, 3, index, length, type='linear')

        forward_sample.append(latents.clone())
        latents = sampler.forward_sde(t, latents)
        forward_x_prev.append(latents.clone())

        lora_scales.append(lora_scale)
        cfg_scales.append(cfg_scale)
        index += 1
    return latents.clone(), forward_sample, forward_x_prev, lora_scales, cfg_scales


def backward(scheduler, sampler, mask, steps, drag_t, latents, forward_sample, forward_x_prev, lora_scales, cfg_scales,
             text_embeddings):
    drag_t = int(drag_t * steps)
    t_begin = steps - drag_t

    for t in tqdm(scheduler.timesteps[t_begin - 1:-1], desc="Backward"):
        latents = sampler.sample(t, latents, forward_sample.pop(), forward_x_prev.pop(), cfg_scales.pop(),
                                 text_embeddings, sde=True, lora_scale=lora_scales.pop())
        latents = torch.where(mask > 128, latents, forward_x_prev[-1])
    return latents.clone()


def copy_and_paste(latents, source_new, target_new, r, max_height, max_width, img_scale, noise_scale, device):
    def adaption_r(source, target, r, max_height, max_width):
        r_x_lower = min(r, source[0], target[0])
        r_x_upper = min(r, max_width - source[0], max_width - target[0])
        r_y_lower = min(r, source[1], target[1])
        r_y_upper = min(r, max_height - source[1], max_height - target[1])
        return r_x_lower, r_x_upper, r_y_lower, r_y_upper

    for source_, target_ in zip(source_new, target_new):
        r_x_lower, r_x_upper, r_y_lower, r_y_upper = adaption_r(source_, target_, r, max_height, max_width)

        source_feature = \
            latents[:, :, source_[1] - r_y_lower: source_[1] + r_y_upper,
            source_[0] - r_x_lower: source_[0] + r_x_upper].clone()

        latents[:, :, source_[1] - r_y_lower: source_[1] + r_y_upper, source_[0] - r_x_lower: source_[0] + r_x_upper] = \
            img_scale * source_feature + noise_scale * torch.randn(latents.shape[0], 4, r_y_lower + r_y_upper,
                                                                   r_x_lower + r_x_upper, device=device)

        latents[:, :, target_[1] - r_y_lower: target_[1] + r_y_upper,
        target_[0] - r_x_lower: target_[0] + r_x_upper] = source_feature * 1.1
    return latents

def compute_distance(src_patch, dest_patch, src_patch_mask):
    if src_patch.shape != dest_patch.shape:
            raise ValueError("The dimensions of the patches do not match")
    #squared_diff_per_pixel = np.sum((src_patch - dest_patch) ** 2, axis=0)
    squared_diff_per_pixel = np.sum(np.abs(src_patch - dest_patch), axis=0)
    valid_pixels = (src_patch_mask == 0)
    return np.sum(squared_diff_per_pixel[valid_pixels])

def whole_match(latent, src_patch, src_patch_mask, fill_region):
    _, _, rows, cols, = latent.shape
    _, src_patch_rows, src_patch_cols = src_patch.shape
    min = float('inf')
    target_patch_start_index = []
    for i in range(rows - src_patch_rows):
        for j in range(cols - src_patch_cols):
            candidate_patch = latent[0, :, i:i + src_patch_rows, j:j + src_patch_cols]
            candidate_patch_mask = fill_region[i:i + src_patch_rows, j:j + src_patch_cols]
            if np.any(candidate_patch_mask == 1):
                continue
            distance = compute_distance(src_patch, candidate_patch, src_patch_mask)
            if distance < min:
                min = distance
                target_patch_start_index = [i, j]
    return target_patch_start_index

def drag(img, mask, source, target, drag_t=0.6, steps=100, step_size=2, img_scale=0.3, adapt_r=5,
         use_lora=False, lora_scale_min=0.5, save_lora_path='./lora', save_path='./output', seed=1234):
    global vae
    global tokenizer
    global text_encoder
    global unet
    global scheduler

    set_seed(seed)
    noise_scale = (1 - img_scale ** 2) ** (0.5)
    sampler = Sampler(model=unet, scheduler=scheduler, num_steps=steps)
    device = 'cuda'
    source = torch.tensor(source).div(torch.tensor([8]), rounding_mode='trunc')
    target = torch.tensor(target).div(torch.tensor([8]), rounding_mode='trunc')

    d = target - source
    d_norm_max = torch.norm(d.float(), dim=1, keepdim=True).max()

    if d_norm_max <= step_size:
        drag_num = 1
    else:
        drag_num = d_norm_max.div(torch.tensor([step_size]), rounding_mode='trunc')
        if (d_norm_max / drag_num - step_size).abs() > (d_norm_max / (drag_num + 1) - step_size).abs():
            drag_num += 1

    for i in range(int(drag_num)):
        source_new = source + (i / drag_num * d).to(torch.int)
        target_new = source + ((i + 1) / drag_num * d).to(torch.int)

        if use_lora:
            with torch.autocast(device):
                latents, forward_sample, forward_x_prev, lora_scales, cfg_scales = forward(img, scheduler, sampler,
                                                                                           steps, drag_t,
                                                                                           lora_scale_min,
                                                                                           text_embeddings)
                latents = copy_and_paste(latents, source_new, target_new, adapt_r, img.shape[2] - 1, img.shape[3] - 1,
                                         img_scale, noise_scale, device)
                img = backward(scheduler, sampler, mask, steps, drag_t, latents, forward_sample, forward_x_prev,
                               lora_scales, cfg_scales, text_embeddings)
        else:
            latents, forward_sample, forward_x_prev, lora_scales, cfg_scales = forward(img, scheduler, sampler, steps,
                                                                                       drag_t, lora_scale_min,
                                                                                       text_embeddings)
            latents = copy_and_paste(latents, source_new, target_new, adapt_r, img.shape[2] - 1, img.shape[3] - 1,
                                     img_scale, noise_scale, device)
            img = backward(scheduler, sampler, mask, steps, drag_t, latents, forward_sample, forward_x_prev,
                           lora_scales, cfg_scales, text_embeddings)

        # Scale and decode the image latents with vae

        current_img = 1 / 0.18215 * img
        with torch.no_grad():
            if use_lora:
                with torch.autocast(device):
                    current_img = vae.decode(current_img).sample
            else:
                current_img = vae.decode(current_img).sample

        current_img = (current_img / 2 + 0.5).clamp(0, 1)

        if i == int(drag_num) - 1:
            save_image(current_img, os.path.join("output", save_path, "out_image_final.png"))
        else:
            save_image(current_img, os.path.join("output", save_path, "out_image" + str(i) + ".png"))

        current_img = current_img.cpu().permute(0, 2, 3, 1).numpy()[0]
        current_img = (current_img * 255).astype(np.uint8)

        if i == int(drag_num) - 1:
            yield "Drag Finish.", current_img
        else:
            yield "Dragging " + str(i + 1) + " / " + str(int(drag_num)) + " steps.", current_img
def preprocessing(img_path, mask_path, prompt="a photo of a scene",):
    if use_lora:
        with torch.autocast(device):
            img = get_img_latent(img_path, vae)

            unet.load_attn_procs(save_lora_path)

            text_embeddings = get_text_embed(prompt, tokenizer, text_encoder)
            uncond_embeddings = get_text_embed([""], tokenizer, text_encoder)
    else:
        img = get_img_latent(img_path, vae)

        text_embeddings = get_text_embed(prompt, tokenizer, text_encoder)
        uncond_embeddings = get_text_embed([""], tokenizer, text_encoder)

    mask = PIL.Image.open(mask_path).resize((img.shape[3], img.shape[2]))
    mask = torch.tensor(np.array(mask))
    mask = mask.unsqueeze(0).expand_as(img).to(device)

    text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

def run(latent, mask, patch_size=5):
    size = (latent.shape[2], latent.shape[3])  # sz=(z1, z2)
    fill_region = 1 - mask
    source_mask = 1 - fill_region
    target_coords = [], source_coords = []
    offset_map = np.zeros((*mask.shape[:2], 2), dtype='uint8')
    grad_value_x = np.zeros_like(np.transpose(latent[0, :, :, :], (1, 2, 0)), dtype=np.float64)
    grad_value_y = np.zeros_like(np.transpose(latent[0, :, :, :], (1, 2, 0)), dtype=np.float64)
    for i in range(latent.shape[1]):
        latent_slice = latent[0, i, :, :]
        temp_grad_y, temp_grad_x = np.gradient(latent_slice)
        grad_value_y[:, :, i] = temp_grad_y.copy()
        grad_value_x[:, :, i] = temp_grad_x.copy()
    grad_y = np.sum(grad_value_y, axis=2) / 4
    grad_x = np.sum(grad_value_x, axis=2) / 4
    illum_value_y = grad_x.copy()
    illum_value_x = -1 * grad_y.copy()

    Confidence = source_mask.astype(np.float64)
    Data = np.full(size, -0.1, dtype=np.float64)
    initial_nonzero = np.count_nonzero(fill_region)
    previous_processed = 0

    with tqdm(total=initial_nonzero, desc="Processing") as pbar:
        while np.any(fill_region == 1):
            dR = cv2.filter2D(fill_region, cv2.CV_64F, np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]]),
                              borderType=cv2.BORDER_CONSTANT)
            mask_coords = np.where(dR > 0)

            mask_grad_y, mask_grad_x = np.gradient(1 - fill_region)
            mask_grad_y[np.where(~np.isfinite(mask_grad_y))] = 0
            mask_grad_x[np.where(~np.isfinite(mask_grad_x))] = 0

            max_priorities = -float('inf')
            inpaint_patch = []

            for edge_coords in list(zip(mask_coords[0], mask_coords[1])):
                x, y, radius = edge_coords[0], edge_coords[1], patch_size // 2
                l_rows, l_cols = max(0, x - radius - 1), max(0, y - radius - 1)
                r_rows, r_cols = min(x + radius, size[0] - 1), min(y + radius, size[1] - 1)

                content_area = [(x, y) for x in range(l_rows, r_rows + 1) for y in range(l_cols, r_cols + 1) if
                                fill_region[x, y] != 1]
                Confidence_sum = 0
                for index in content_area:
                    Confidence_sum += Confidence[index[0], index[1]]
                Confidence[x, y] = Confidence_sum / ((r_rows + 1 - l_rows) * (r_cols + 1 - l_cols))
                Data[x, y] = abs(
                    illum_value_x[x, y] * mask_grad_x[x, y] + illum_value_y[x, y] * mask_grad_y[x, y]) / 255
                priorities = Confidence[x, y] * Data[x, y]
                if priorities > max_priorities:
                    max_priorities = priorities
                    inpaint_patch = [x, y]

            x, y, radius = inpaint_patch[0], inpaint_patch[1], patch_size // 2
            l_rows, l_cols = max(0, x - radius - 1), max(0, y - radius - 1)
            r_rows, r_cols = min(x + radius, size[0] - 1), min(y + radius, size[1] - 1)
            src_patch = latent[0, :, l_rows:r_rows + 1, l_cols:r_cols + 1]
            src_patch_mask = fill_region[l_rows:r_rows + 1, l_cols:r_cols + 1]
            src_patch_rows, src_patch_cols, _ = src_patch.shape

            target_patch_index = whole_match(latent, src_patch, src_patch_mask, fill_region)
            target_patch_index_x, target_patch_index_y = target_patch_index[0], target_patch_index[1]

            tofill_dist_in_patch = (np.where(fill_region[l_rows:r_rows + 1, l_cols:r_cols + 1] == 1))
            tofill_idx_in_sourcepatch = (np.add(tofill_dist_in_patch[0], l_rows),
                                         np.add(tofill_dist_in_patch[1], l_cols))
            tofill_idx_in_targetpatch = (np.add(tofill_dist_in_patch[0], target_patch_index_x),
                                         np.add(tofill_dist_in_patch[1], target_patch_index_y))


            target_coords.append(
                [[y, x] for x, y in zip(tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1])])
            source_coords.append(
                [[y, x] for x, y in zip(tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1])])
            offset_map[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1], 0] = \
                tofill_idx_in_targetpatch[0]
            offset_map[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1], 1] = \
                tofill_idx_in_targetpatch[1]

            Confidence[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (
                Confidence)[tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1]]
            grad_value_x[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (
                grad_value_x)[tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1]]
            grad_value_y[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (
                grad_value_y)[tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1]]
            illum_value_x[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (
                illum_value_x)[tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1]]
            illum_value_y[tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (
                illum_value_y)[tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1]]

            fill_region[l_rows:r_rows + 1, l_cols:r_cols + 1] = 0

            latent[0, :, tofill_idx_in_sourcepatch[0], tofill_idx_in_sourcepatch[1]] = (latent)[0, :,
                                                            tofill_idx_in_targetpatch[0], tofill_idx_in_targetpatch[1]]

            current_nonzero = np.count_nonzero(fill_region)
            delta = (initial_nonzero - current_nonzero) - previous_processed

            if delta > 0:
                pbar.update(delta)
                previous_processed += delta
    return offset_map, source_coords, target_coords