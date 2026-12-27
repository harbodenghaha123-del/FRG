import datetime
import math
import os
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch import tensor
from functools import partial

from .sequence_match import latent_match
from .cycle_sde import Sampler, get_img_latent, get_text_embed, load_model, set_seed
from .attntools.ptp_utils import AttentionStore, Hook, CustomAttnProcessor, get_features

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

def inverse_and_withhold_every_n_elements(lst, n, repeat=1):
    """
    将经过反向和重复处理的列表恢复为原始列表。
    Example:
    >>> inverse_and_withhold_every_n_elements([3,2,1,3,2,1,6,5,4,6,5,4,9,8,7,9,8,7], 3, 2)
    [1, 2, 3, 4, 5, 6, 7, 8, 9]
    """
    if not lst or n < 1:
        return lst
    chunk_size = n * repeat
    return [element for i in range(0, len(lst), chunk_size) for element in reversed(lst[i:i+n])]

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

    #if not np.all(mask == 1):代码其实全1这一块
    #    image = np.where(mask[:, :, None], image, ori_image)

    return image

def copy_and_paste(source_latents, target_latents, source_seq, target_seq):
    assert len(source_seq) == len(target_seq), \
        "source seq length does not equal target seq length"
    source_latents_alter = source_latents.clone()
    for patch in range(len(source_seq)):
        source = torch.tensor(source_seq[patch]).to(torch.int32)
        target = torch.tensor(target_seq[patch]).to(torch.int32)
        source_latents_alter[0, :, target[:, 1], target[:, 0]] = source_latents_alter[0, :, source[:, 1], source[:, 0]]
        target_latents[0, :, target[:, 1], target[:, 0]] = source_latents_alter[0, :, source[:, 1], source[:, 0]]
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

def get_schedule_jump(t_T=250, n_sample=1, jump_length=2, jump_n_sample=10, start_resampling=100000000):
    jumps = {}
    for j in range(0, t_T - jump_length, jump_length):
        jumps[j] = jump_n_sample - 1
    t = t_T
    ts = []
    while t >= 1:
        t = t-1
        ts.append(t)
        if (
            t + 1 < t_T - 1 and
            t <= start_resampling
        ):
            for _ in range(n_sample - 1):
                t = t + 1
                ts.append(t)
                if t >= 0:
                    t = t - 1
                    ts.append(t)
        if (
            jumps.get(t, 0) > 0 and
            t <= start_resampling - jump_length
        ):
            jumps[t] = jumps[t] - 1
            for _ in range(jump_length):
                t = t + 1
                ts.append(t)

    ts.append(-1)

    return ts

def all_word_indexes(prompt, object_to_edit=None, **kwargs):
    """Extracts token indexes by treating all words in the prompt as separate objects."""
    prompt_inputs = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids
    if object_to_edit is not None:
        obj_inputs = tokenizer(object_to_edit, add_special_tokens=False).input_ids
        obj_idx = torch.cat([torch.where(prompt_inputs == o)[1] for o in obj_inputs])
        a = set([i for i, o in enumerate(prompt_inputs[0]) if o not in obj_inputs])
        b = set(torch.where(prompt_inputs < 49405)[1].numpy())
        other_idx = tensor(list(a&b))
        return obj_idx, other_idx
    else: return torch.where(prompt_inputs < 49405)[1]

def choose_object_indexes(prompt, objects:list=None, object_to_edit=None):
    """Extracts token indexes only for user-defined objects."""
    prompt_inputs = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids
    if object_to_edit is not None:
        obj_inputs = tokenizer(object_to_edit, add_special_tokens=False).input_ids
        obj_idx = torch.cat([torch.where(prompt_inputs == o)[1] for o in obj_inputs])
        if object_to_edit in objects: objects.remove(object_to_edit)
    other_idx = []
    for o in objects:
        inps = tokenizer(o, add_special_tokens=False).input_ids
        other_idx.append(torch.cat([torch.where(prompt_inputs == o)[1] for o in inps]))
    if object_to_edit is None: return torch.cat(other_idx)
    else: return obj_idx, torch.cat(other_idx)

def register_attention_control(unet, attention_store):
    attn_procs = {}
    cross_att_count = 0
    for name in unet.attn_processors.keys():
        if name.startswith("mid_block"):
            place_in_unet = "mid"
        elif name.startswith("up_blocks"):
            place_in_unet = "up"
        elif name.startswith("down_blocks"):
            place_in_unet = "down"
        else:
            continue

        cross_att_count += 1
        attn_procs[name] = CustomAttnProcessor(attnstore=attention_store, place_in_unet=place_in_unet)

    unet.set_attn_processor(attn_procs)
    attention_store.num_att_layers = cross_att_count

def auto_drag(drag_data, steps, start_t, end_t, noise_scale, seed, progress=tqdm, save_path='', source=None, target=None):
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

    set_seed(seed)
    device = 'cuda'
    sde = True
    ori_image, prompt, ori_prompt, mask, guidance_func, max_guidance_iter_per_step, g_weights, feature_layer, objects, obj_to_edit = drag_data.values()
    if ori_prompt is None:
        ori_prompt = prompt
    #ori_image, prompt, mask = drag_data.values()
    latent = get_img_latent(ori_image, vae)#img 826 * 1008 -> torch.Size([1, 4, 126, 103])
    gt_latent = latent.clone()
    sampler = Sampler(unet=unet, scheduler=scheduler, num_steps=steps)

    mask_pt = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
    mask_pt = F.interpolate(mask_pt, size=latent.shape[2:]).expand_as(latent)
    if source == None or target == None:
        offset_map, source_seq, target_seq = latent_match(latent=latent, mask=mask_pt)
        source, target = from_offset_to_pts(offset_map=offset_map, ori_image=ori_image.copy())
        source = torch.from_numpy(source).to(device).to(torch.int32) if isinstance(source, np.ndarray) else source.to(device)
    source_seq = [[[sou[0].item(),sou[1].item()] for sou in source]]
    target_seq = [[[tar[0].item(),tar[1].item()] for tar in target]]
    blur_pts = source
    #import pdb;pdb.set_trace()

    with torch.no_grad():
        # prompt_embeds[0], prompt_embeds.hidden_states[-2]
        neg_pooled_prompt_embeds, neg_prompt_embeds = get_text_embed("", tokenizer, text_encoder, tokenizer_2,
                                                                     text_encoder_2)
        # sd v1-5 neg_prompt_embeds = neg_pooled_prompt_embeds(prompt_embeds[0])
        neg_prompt_embeds = neg_prompt_embeds if sd_version == 'xl' else neg_pooled_prompt_embeds
        # prompt_embeds[0], prompt_embeds.hidden_states[-2]
        pooled_prompt_embeds, prompt_embeds = get_text_embed(prompt, tokenizer, text_encoder, tokenizer_2,
                                                             text_encoder_2)
        # sd v1-5 prompt_embeds = pooled_prompt_embeds(prompt_embeds[0])
        prompt_embeds = prompt_embeds if sd_version == 'xl' else pooled_prompt_embeds
        cond_prompt_embeds = prompt_embeds.detach().clone()
        prompt_embeds = torch.cat([neg_prompt_embeds, prompt_embeds], dim=0)
        pooled_prompt_embeds = torch.cat([neg_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)

        #image_embeds = ip_encode_image(feature_extractor, image_encoder, ori_image)

        H, W = ori_image.shape[:2]
        add_time_ids = torch.tensor([[H, W, 0, 0, H, W]]).to(prompt_embeds).repeat(2, 1)
        added_cond_kwargs = {"text_embeds": pooled_prompt_embeds,
                             "time_ids": add_time_ids} if sd_version == 'xl' else {}
        #added_cond_kwargs["image_embeds"] = image_embeds

        hook_latents, noises, cfg_scales = forward(scheduler, sampler, steps, start_t, latent, prompt_embeds,
                                                       added_cond_kwargs, progress=progress)
        
        attention_store = AttentionStore()
        register_attention_control(unet=unet, attention_store=attention_store)

        # set up the hook to collect activations from feature_layer
        g_name = guidance_func.func.__name__ if isinstance(guidance_func, partial) else guidance_func.__name__
        if g_name not in ['edit_appearance'] and feature_layer is None:
            feature_layer = unet.up_blocks[-1].resnets[-2]
        if feature_layer is not None:
            hook = Hook(feature_layer, get_features)
        else:
            hook = None

        # get indexes of editable and non-editable objects from token sequence
        if all_word_indexes.__name__ == 'choose_object_indexes' and objects is None:
            raise ValueError('Provide a list of object strings from the prompt.')
        #if g_name not in ['edit_layout', 'edit_appearance', 'edit_layout_by_feature'] and obj_to_edit is None:
        #    raise ValueError('Provide an object string for editing.')
        if objects is None:
            indices = all_word_indexes(prompt, objects=objects, object_to_edit=obj_to_edit)
        else:
            indices = choose_object_indexes(prompt, objects=objects, object_to_edit=obj_to_edit)
        #import pdb;pdb.set_trace()
        # drag edit
        ori_latents=[]
        for hook_latent in hook_latents:
            ori_latents.append(hook_latent.detach().clone())

        start_t = int(start_t * steps)
        end_t = int(end_t * steps)
        latent = hook_latents[-1].clone()
        latent = blur_source(latent, noise_scale, blur_pts)
    
        timeline = scheduler.timesteps[(steps - start_t - 1):-1]

        forward_cache_index = {timestep.item(): -i for i, timestep in enumerate(scheduler.timesteps[(steps - start_t - 1):-1], start=1)}
        
        end_t = timeline[:].flip(dims=[0])[end_t]
        t_copied = [False] * len(timeline)
        times = get_schedule_jump(t_T=len(timeline))
        time_pairs = list(zip(times[:-1], times[1:]))
        time_pairs = tqdm(time_pairs)
        #do_reverse = False
        
        pesudo_t = -10000
        cfg_cache=[]
        for t_last, t_cur in time_pairs:
            if t_cur < t_last:  # reverse
                t_last_t = timeline[:].flip(dims=[0])[t_last]
                index = forward_cache_index[t_last_t.item()]
                with torch.no_grad():
                    hook_latent = hook_latents.pop()
                    ori_latent = ori_latents.pop()
                    cfg_scale = cfg_scales.pop()
                    noise=noises.pop()
                    cfg_cache.append(cfg_scale)
                    ori_guidance_kwargs = {"cond_prompt_embeds": cond_prompt_embeds, "hook": hook, "feature_layer": feature_layer}
                    ori_latent, ori_feats = sampler.sample(t_last_t, ori_latent, cfg_scale, prompt_embeds, sde=sde,
                                                           noise=noise, added_cond_kwargs=added_cond_kwargs,
                                                           is_guidance=True, timestep_index=t_last,
                                                           edit_ori=True, guidance_kwargs=ori_guidance_kwargs)
                    guidance_kwargs = {"max_guidance_iter_per_step": max_guidance_iter_per_step,
                                       "cond_prompt_embeds": cond_prompt_embeds, "guidance_func": guidance_func,
                                       "attention_store": attention_store, "indices": indices, "g_weight": g_weights,
                                       "hook": hook, "ori_feats": ori_feats, "feature_layer": feature_layer}
                    latent = copy_and_paste(hook_latent, latent, source_seq, target_seq) if t_last_t >= end_t else latent
                    
                    latent = sampler.sample(t_last_t, latent, cfg_scale, prompt_embeds, sde=sde, noise=noise,
                                            added_cond_kwargs=added_cond_kwargs, is_guidance=True, timestep_index=t_last,
                                            edit_ori=False, guidance_kwargs=guidance_kwargs)
                    
                    #latent = sampler.sample(t_last_t, latent, cfg_scale, prompt_embeds, sde=sde, noise=noise, added_cond_kwargs=added_cond_kwargs)
            else:  # t_last<t_cur
                t_shift = 1
                t_last_t = timeline[:].flip(dims=[0])[t_last + t_shift]
                cfg_scale = scale_schedule(1, 1, index, steps, type='linear')
                #注意因为hook了forward_sde没必要的attention存储带来的attention计算存储
                latent, noise = sampler.forward_sde(t_last_t, latent, cfg_scale, prompt_embeds, added_cond_kwargs=added_cond_kwargs)
                hook_latents.append(latent);
                noises.append(noise);
                cfg_scales.append(cfg_cache.pop())
                ori_latent, _ = sampler.forward_sde(t_last_t, ori_latent, cfg_scale, prompt_embeds,
                                                    added_cond_kwargs=added_cond_kwargs)
                ori_latents.append(ori_latent)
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
