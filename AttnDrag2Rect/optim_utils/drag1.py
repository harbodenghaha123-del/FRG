import datetime
import math
import os

import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

import torch
import torch.nn.functional as F

from .patch_edge_initoff import latent_match
from .criminis1 import latent_edit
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
    vae, tokenizer, text_encoder, unet, scheduler, feature_extractor, image_encoder, tokenizer_2, text_encoder_2 = load_model(version=sd_version)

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
    vae, tokenizer, text_encoder, unet, scheduler, feature_extractor, image_encoder, tokenizer_2, text_encoder_2 = load_model(version=sd_version, lora_model=True, image_path=image_path, mask_path=mask_path)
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
    return [element for i in range(0, len(lst), n) for _ in range(repeat) for element in reversed(lst[i:i+n])]

def get_border_points(points):
    x_max, y_max = np.amax(points, axis=0) 
    mask = np.zeros((y_max+1, x_max+1), np.uint8)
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

    return image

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
    hook_latents = [latent,]; noises = []; cfg_scales = []
    start_t = int(start_t * steps)
    for index, t in enumerate(progress(scheduler.timesteps[(steps - start_t):].flip(dims=[0])), start=1):
        cfg_scale = scale_schedule(1, 1, index, steps, type='linear')
        latent, noise = forward_func(t, latent, cfg_scale, text_embeddings, added_cond_kwargs=added_cond_kwargs)
        hook_latents.append(latent); noises.append(noise); cfg_scales.append(cfg_scale)

    return hook_latents, noises, cfg_scales

def blur_source(latents, blur, noise_scale):
    img_scale = (1 - noise_scale ** 2) ** (0.5) if noise_scale < 1 else 0
    latents[0, :, blur[:, 1], blur[:, 0]] = latents[0, :, blur[:, 1], blur[:, 0]] * img_scale + \
        torch.randn_like(latents[0, :, blur[:, 1], blur[:, 0]]) * noise_scale
    return latents

def backward(scheduler, sampler, steps, start_t, end_t, hook_latents, noises, cfg_scales, mask, text_embeddings, added_cond_kwargs, blur, progress=tqdm, sde=True):
    start_t = int(start_t * steps)
    end_t = int(end_t * steps)

    latent = hook_latents[-1].clone()

    #blur source
    #latent = blur_source(latent, blur, noise_scale=0.6)

    #save_latent_rgba(latent, 'hook_latent[-1]_')
    for t in progress(scheduler.timesteps[(steps - start_t - 1):-1]):
        hook_latent = hook_latents.pop()

        #copy
        #latent = copy_and_paste(hook_latent, latent, source, target) if t >= end_t else latent

        latent = torch.where(mask == 1, latent, hook_latent)
        latent = sampler.sample(t, latent, cfg_scales.pop(), text_embeddings, sde=sde, noise=noises.pop(), added_cond_kwargs=added_cond_kwargs)
    return latent

def save_latent_rgba(latent, save_prefix, save_path="latent_rgba.png"):
    import matplotlib
    matplotlib.use('Agg')  # 无GUI模式
    import matplotlib.pyplot as plt
    import json
    """将 4 个通道解释为 RGBA 图像"""
    latent = latent.cpu().numpy().copy().squeeze(0)  # (4, w, h)
    # 归一化到 [0,1]
    normalized = []
    for i in range(4):#for i in range(4):channel = latent[i];channel = (channel - channel.min()) / (channel.max() - channel.min());normalized.append(channel);
        channel = latent[i]
        channel = (channel - channel.min()) / (channel.max() - channel.min())
        normalized.append(channel)
    # 堆叠为 RGBA
    rgba = np.stack(normalized, axis=-1)  # (w, h, 4)
    plt.imsave(save_prefix + save_path, rgba)  # 自动处理 RGBA 保存
    # 将 NumPy 数组转换为列表
    json_list = latent.tolist()
    # 保存为 json 格式
    with open(save_prefix + 'array.json', 'w') as f:
        json.dump(json_list, f)

def patchmatch_reconstruct1(steps, start_t, end_t, seed, ori_image, prompt, mask, progress=tqdm, save_path=''):
    set_seed(seed)
    device = 'cuda'
    latent = get_img_latent(ori_image, vae)
    
    #import pdb;pdb.set_trace()
    blur_pixels = np.where(mask == 0)
    # black_pixels 是一个元组，包含两个数组，分别是行坐标和列坐标
    
    blur_pts = torch.tensor(list(zip(blur_pixels[0], blur_pixels[1]))).to(device)

    mask_pt = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
    mask_pt = F.interpolate(mask_pt, size=latent.shape[2:]).expand_as(latent)

    #save_latent_rgba(latent, "before_")
    latent = torch.from_numpy(latent_match(latent=latent, mask=mask_pt))
    latent = latent.to(device)
    #print(latent)
    #save_latent_rgba(latent, "after_")
    # 将 NumPy 数组转换为列表

    sampler = Sampler(unet=unet, scheduler=scheduler, num_steps=steps)
    with torch.no_grad():
        neg_pooled_prompt_embeds, neg_prompt_embeds = get_text_embed("", tokenizer, text_encoder, tokenizer_2, text_encoder_2)
        neg_prompt_embeds = neg_prompt_embeds if sd_version == 'xl' else neg_pooled_prompt_embeds
        pooled_prompt_embeds, prompt_embeds = get_text_embed(prompt, tokenizer, text_encoder, tokenizer_2, text_encoder_2)
        prompt_embeds = prompt_embeds if sd_version == 'xl' else pooled_prompt_embeds
        prompt_embeds = torch.cat([neg_prompt_embeds, prompt_embeds], dim=0)
        pooled_prompt_embeds = torch.cat([neg_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)
        image_embeds = ip_encode_image(feature_extractor, image_encoder, ori_image)
        H, W = ori_image.shape[:2]
        add_time_ids = torch.tensor([[H, W, 0, 0, H, W]]).to(prompt_embeds).repeat(2, 1)
        added_cond_kwargs = {"text_embeds": pooled_prompt_embeds, "time_ids": add_time_ids} if sd_version == 'xl' else {}
        added_cond_kwargs["image_embeds"] = image_embeds

        hook_latents, noises, cfg_scales = forward(scheduler, sampler, steps, start_t, latent, prompt_embeds, added_cond_kwargs, progress=progress)
        latent = backward(scheduler, sampler, steps, start_t, end_t, hook_latents, noises, cfg_scales, mask_pt, prompt_embeds, added_cond_kwargs, blur_pts,progress=progress)
        #save_latent_rgba(latent,"backward_")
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


def criminis_reconstruct1(steps, start_t, end_t, seed, ori_image, prompt, mask, progress=tqdm, save_path=''):
    def get_points(img,
                   offset_map,
                   endname='1'):
        existed_points=[]
        for i in range(img.shape[0] // 8):
            for j in range(img.shape[1] // 8):
                point1 = [8 * j, 8 * i]
                point2 = [8 * offset_map[i, j, 1], 8 * offset_map[i, j, 0]]
                if point2[0] == 0 and point2[1] == 0:
                    continue
                #import pdb; pdb.set_trace()
                cv2.circle(img, tuple(point1), 2, (255, 0, 0), -1)
                cv2.circle(img, tuple(point2), 2, (0, 0, 255), -1)
                points = [tuple(point1), tuple(point2)]
                cv2.arrowedLine(img, points[0], points[1], (0, 0, 0), 1, tipLength=0.1)
                existed_points.append(point1)
                existed_points.append(point2)
        save_prefix = datetime.datetime.now().strftime("%Y-%m-%d-%H%M-%S")
        if not os.path.exists('outputpointed'):
            os.makedirs('outputpointed')
        np.savetxt(os.path.join('outputpointed', save_prefix + endname + '_data.txt'), np.array(existed_points),
                   fmt="%d", delimiter='-')
        cv2.imwrite(os.path.join('outputpointed', save_prefix + endname + '_image.png'), ori_image)

    set_seed(seed)
    device = 'cuda'
    latent = get_img_latent(ori_image, vae)

    #import pdb;pdb.set_trace()
    blur_pixels = np.where(mask == 0)
    # black_pixels 是一个元组，包含两个数组，分别是行坐标和列坐标
    blur_pts = torch.tensor(list(zip(blur_pixels[0], blur_pixels[1]))).to(device)

    mask_pt = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
    mask_pt = F.interpolate(mask_pt, size=latent.shape[2:]).expand_as(latent)

    #print(latent)
    save_latent_rgba(latent, "before_")
    latent, offset_map = latent_edit(latent=latent, mask=mask_pt)
    latent = torch.from_numpy(latent)
    get_points(ori_image, offset_map)
    latent = latent.to(device)
    #print(latent)
    save_latent_rgba(latent, "after_")
    # 将 NumPy 数组转换为列表

    sampler = Sampler(unet=unet, scheduler=scheduler, num_steps=steps)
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

        hook_latents, noises, cfg_scales = forward(scheduler, sampler, steps, start_t, latent, prompt_embeds,
                                                   added_cond_kwargs, progress=progress)
        latent = backward(scheduler, sampler, steps, start_t, end_t, hook_latents, noises, cfg_scales, mask_pt,
                          prompt_embeds, added_cond_kwargs, blur_pts, progress=progress)
        save_latent_rgba(latent, "backward_")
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
