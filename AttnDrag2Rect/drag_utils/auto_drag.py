import datetime
import math
import os
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

import torch
import torch.nn.functional as F

from .match import latent_match
from .lora_util import train_lora
from .cycle_sde import Sampler, get_img_latent, get_text_embed, load_model, set_seed

# select version from v1-5 (recommended), v2-1, xl
sd_version = 'v1-5'
vae = None
tokenizer = None
text_encoder = None
unet = None
scheduler = None
feature_extractor = None
image_encoder = None
tokenizer_2 = None
text_encoder_2 = None


def load_model_interfence():
    global vae
    global tokenizer
    global text_encoder
    global unet
    global scheduler
    global feature_extractor
    global image_encoder
    global tokenizer_2
    global text_encoder_2
    vae, tokenizer, text_encoder, unet, scheduler, feature_extractor, image_encoder, tokenizer_2, text_encoder_2 = load_model(
        version=sd_version)


def lora_model_interfence(image_path, mask_path):
    global vae
    global tokenizer
    global text_encoder
    global unet
    global scheduler
    global feature_extractor
    global image_encoder
    global tokenizer_2
    global text_encoder_2
    vae, tokenizer, text_encoder, unet, scheduler, feature_extractor, image_encoder, tokenizer_2, text_encoder_2 = load_model(
        version=sd_version, lora_model=True, image_path=image_path, mask_path=mask_path)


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


def reverse_and_repeat_every_n_elements(lst, n, repeat=1):
    """
    Reverse every n elements in a given list, then repeat the reversed segments
    the specified number of times.
    Example:
    >>> reverse_and_repeat_every_n_elements([1, 2, 3, 4, 5, 6, 7, 8, 9], 3, 2)
    [3, 2, 1, 3, 2, 1, 6, 5, 4, 6, 5, 4, 9, 8, 7, 9, 8, 7]
    """
    if not lst or n < 1:
        return lst
    return [element for i in range(0, len(lst), n) for _ in range(repeat) for element in reversed(lst[i:i + n])]


def get_border_points(points):
    x_max, y_max = np.amax(points, axis=0)
    mask = np.zeros((y_max + 1, x_max + 1), np.uint8)
    mask[points[:, 1], points[:, 0]] = 1
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    border_points = np.concatenate([contour[:, 0, :] for contour in contours], axis=0)
    return border_points


def postprocess(vae, latent, ori_image, mask):
    dtype = latent.dtype
    upcast_dtype = torch.float32 if 'xl-base-1.0' in vae.config._name_or_path and dtype == torch.float32 else dtype
    H, W = ori_image.shape[:2]

    if dtype == torch.float32:
        vae = vae.to(upcast_dtype)
        for module in [vae.post_quant_conv, vae.decoder.conv_in, vae.decoder.mid_block]:
            module = module.to(dtype)

    image = vae.decode(latent / 0.18215).sample / 2 + 0.5
    image = (image.clamp(0, 1).permute(0, 2, 3, 1)[0].cpu().numpy() * 255).astype(np.uint8)
    image = cv2.resize(image, (W, H))

    # if not np.all(mask == 1):
    #    image = np.where(mask[:, :, None], image, ori_image)

    return image


def copy_and_paste(source_latents, target_latents, source, target):
    target_latents[0, :, target[:, 1], target[:, 0]] = source_latents[0, :, source[:, 1], source[:, 0]]
    return target_latents


def blur_source(latents, noise_scale, source):
    img_scale = (1 - noise_scale ** 2) ** (0.5) if noise_scale < 1 else 0
    latents[0, :, source[:, 1], source[:, 0]] = latents[0, :, source[:, 1], source[:, 0]] * img_scale + \
                                                torch.randn_like(
                                                    latents[0, :, source[:, 1], source[:, 0]]) * noise_scale
    return latents


def ip_encode_image(feature_extractor, image_encoder, image):
    dtype = next(image_encoder.parameters()).dtype
    device = next(image_encoder.parameters()).device
    image = feature_extractor(image, return_tensors="pt").pixel_values.to(device=device, dtype=dtype)
    image_enc_hidden_states = image_encoder(image, output_hidden_states=True).hidden_states[-2]
    uncond_image_enc_hidden_states = image_encoder(
        torch.zeros_like(image), output_hidden_states=True
    ).hidden_states[-2]
    image_embeds = torch.stack([uncond_image_enc_hidden_states, image_enc_hidden_states], dim=0)
    return [image_embeds]


def forward(scheduler, sampler, steps, start_t, latent, text_embeddings, added_cond_kwargs, progress=tqdm):
    forward_func = sampler.forward_sde
    hook_latents = [latent, ];
    noises = [];
    cfg_scales = []
    start_t = int(start_t * steps)
    for index, t in enumerate(progress(scheduler.timesteps[(steps - start_t):].flip(dims=[0])), start=1):
        cfg_scale = scale_schedule(1, 1, index, steps, type='linear')
        latent, noise = forward_func(t, latent, cfg_scale, text_embeddings, added_cond_kwargs=added_cond_kwargs)
        hook_latents.append(latent);
        noises.append(noise);
        cfg_scales.append(cfg_scale)
    return hook_latents, noises, cfg_scales


def save_latent_rgba(latent, pre_path, save_prefix, save_path="latent_rgba.png"):
    import matplotlib
    matplotlib.use('Agg')  # 无GUI模式
    import matplotlib.pyplot as plt
    import json
    """将 4 个通道解释为 RGBA 图像"""
    latent = latent.cpu().numpy().copy().squeeze(0)  # (4, w, h)
    # 归一化到 [0,1]
    normalized = []
    for i in range(
            4):  # for i in range(4):channel = latent[i];channel = (channel - channel.min()) / (channel.max() - channel.min());normalized.append(channel);
        channel = latent[i]
        channel = (channel - channel.min()) / (channel.max() - channel.min())
        normalized.append(channel)
    # 堆叠为 RGBA
    rgba = np.stack(normalized, axis=-1)
    if not os.path.exists(pre_path):
        os.makedirs(pre_path, exist_ok=True)
    plt.imsave(os.path.join(pre_path, save_prefix + save_path), rgba)  # 自动处理 RGBA 保存
    # 将 NumPy 数组转换为列表
    json_list = latent.tolist()
    # 保存为 json 格式
    with open(os.path.join(pre_path, save_prefix + 'array.json'), 'w') as f:
        json.dump(json_list, f)


def backward(scheduler, sampler, steps, start_t, end_t, noise_scale, hook_latents, noises, cfg_scales, mask,
             text_embeddings, added_cond_kwargs, blur, source, target, ori_image, ori_mask, progress=tqdm, sde=True):
    start_t = int(start_t * steps)
    end_t = int(end_t * steps)
    latent = hook_latents[-1].clone()
    latent = blur_source(latent, noise_scale, blur)
    for t in progress(scheduler.timesteps[(steps - start_t - 1):-1]):
        hook_latent = hook_latents.pop()
        latent = copy_and_paste(hook_latent, latent, source, target) if t >= end_t else latent
        save_latent_rgba(latent, 'save_temp', str(t.item()))
        # latent = torch.where(mask == 1, latent, hook_latent)
        latent = sampler.sample(t, latent, cfg_scales.pop(), text_embeddings, sde=sde, noise=noises.pop(),
                                added_cond_kwargs=added_cond_kwargs)
    return latent


def auto_drag(drag_data, steps, start_t, end_t, noise_scale, seed, progress=tqdm, save_path=''):
    def from_offset_to_pts(offset_map, ori_image):
        height, width = offset_map.shape[:2]
        ori_height, ori_width = ori_image.shape[:2]
        h_ratio, w_ratio = ori_height // height, ori_width // width

        source = []
        target = []
        existed_points = []
        for i in range(height):
            for j in range(width):
                point1 = [int(w_ratio * j), int(h_ratio * i)]
                point2 = [int(w_ratio * offset_map[i, j, 1]), int(h_ratio * offset_map[i, j, 0])]
                if point2[0] == 0 and point2[1] == 0:
                    continue
                cv2.circle(ori_image, tuple(point1), 2, (255, 0, 0), -1)
                cv2.circle(ori_image, tuple(point2), 2, (0, 0, 255), -1)
                points = [tuple(point1), tuple(point2)]
                cv2.arrowedLine(ori_image, points[0], points[1], (0, 0, 0), 1, tipLength=0.1)
                existed_points.append(point1)
                existed_points.append(point2)
                source.append([offset_map[i, j, 1], offset_map[i, j, 0]])
                target.append([j, i])
        save_prefix = datetime.datetime.now().strftime("%Y-%m-%d-%H%M-%S")
        if not os.path.exists('outputpointed'):
            os.makedirs('outputpointed')
        np.savetxt(os.path.join('outputpointed', save_prefix + '_data.txt'), np.array(existed_points),
                   fmt="%d", delimiter='-')
        cv2.imwrite(os.path.join('outputpointed', save_prefix + '_image.png'), ori_image)
        return np.array(source), np.array(target)

    def copy_key_hook(module, input, output):
        keys.append(output)

    def copy_value_hook(module, input, output):
        values.append(output)

    def paste_key_hook(module, input, output):
        output[:] = keys.pop()

    def paste_value_hook(module, input, output):
        output[:] = values.pop()

    def register(do='copy'):
        do_copy = do == 'copy'
        key_hook, value_hook = (copy_key_hook, copy_value_hook) if do_copy else (paste_key_hook, paste_value_hook)
        key_handlers = [];
        value_handlers = []
        for block in (*sampler.unet.down_blocks, sampler.unet.mid_block, *sampler.unet.up_blocks):
            if not hasattr(block, 'attentions'):
                continue
            for attention in block.attentions:
                for tb in attention.transformer_blocks:
                    key_handlers.append(tb.attn1.to_k.register_forward_hook(key_hook))
                    value_handlers.append(tb.attn1.to_v.register_forward_hook(value_hook))
        return key_handlers, value_handlers

    def unregister(*handlers):
        for handler in handlers:
            handler.remove()
        torch.cuda.empty_cache()

    set_seed(seed)
    device = 'cuda'
    sde = True
    ori_image, prompt, mask = drag_data.values()
    latent = get_img_latent(ori_image, vae)
    sampler = Sampler(unet=unet, scheduler=scheduler, num_steps=steps)

    mask_pt = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
    mask_pt = F.interpolate(mask_pt, size=latent.shape[2:]).expand_as(latent)
    offset_map = latent_match(latent=latent, mask=mask_pt)
    source, target = from_offset_to_pts(offset_map=offset_map, ori_image=ori_image.copy())
    source = torch.from_numpy(source).to(device).to(torch.int32) if isinstance(source, np.ndarray) else source.to(
        device).to(torch.int32)
    target = torch.from_numpy(target).to(device).to(torch.int32) if isinstance(target, np.ndarray) else target.to(
        device).to(torch.int32)

    blur_pts = source
    copy_pts = source
    paste_pts = target

    with torch.no_grad():
        neg_pooled_prompt_embeds, neg_prompt_embeds = get_text_embed("", tokenizer, text_encoder, tokenizer_2,
                                                                     text_encoder_2)
        neg_prompt_embeds = neg_prompt_embeds if sd_version == 'xl' else neg_pooled_prompt_embeds
        pooled_prompt_embeds, prompt_embeds = get_text_embed(prompt, tokenizer, text_encoder, tokenizer_2,
                                                             text_encoder_2)
        prompt_embeds = prompt_embeds if sd_version == 'xl' else pooled_prompt_embeds
        prompt_embeds = torch.cat([neg_prompt_embeds, prompt_embeds], dim=0)
        pooled_prompt_embeds = torch.cat([neg_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)

        image_embeds = ip_encode_image(feature_extractor, image_encoder, ori_image)

        H, W = ori_image.shape[:2]
        add_time_ids = torch.tensor([[H, W, 0, 0, H, W]]).to(prompt_embeds).repeat(2, 1)
        added_cond_kwargs = {"text_embeds": pooled_prompt_embeds,
                             "time_ids": add_time_ids} if sd_version == 'xl' else {}
        added_cond_kwargs["image_embeds"] = image_embeds

        keys = [];
        values = []
        key_handlers, value_handlers = register(do='copy')
        hook_latents, noises, cfg_scales = forward(scheduler, sampler, steps, start_t, latent, prompt_embeds,
                                                   added_cond_kwargs, progress=progress)
        unregister(*key_handlers, *value_handlers)

        # import pdb;pdb.set_trace()
        keys = reverse_and_repeat_every_n_elements(keys, n=len(key_handlers))
        values = reverse_and_repeat_every_n_elements(values, n=len(value_handlers))
        key_handlers, value_handlers = register(do='paste')
        latent = backward(scheduler, sampler, steps, start_t, end_t, noise_scale, hook_latents, noises, cfg_scales,
                          mask_pt, prompt_embeds, added_cond_kwargs, blur_pts, copy_pts, paste_pts, ori_image, mask,
                          progress=progress, sde=sde)
        unregister(*key_handlers, *value_handlers)
        image = postprocess(vae, latent, ori_image, mask)

    if save_path:
        os.makedirs(save_path, exist_ok=True)
        counter = 0
        file_root, file_extension = os.path.splitext('dragged_image.png')
        while True:
            test_name = f"{file_root} ({counter}){file_extension}" if counter != 0 else 'dragged_image.png'
            full_path = os.path.join(save_path, test_name)
            if not os.path.exists(full_path):
                Image.fromarray(image).save(full_path)
                break
            counter += 1
    torch.cuda.empty_cache()
    return image