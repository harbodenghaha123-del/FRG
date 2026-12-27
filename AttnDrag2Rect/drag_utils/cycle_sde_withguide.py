# This file is developed based on the work of [ML-GSAI/SDE-Drag],
# which can be found at https://github.com/ML-GSAI/SDE-Drag
import gc
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
import torch
import random
import numpy as np
from PIL import Image
from torchvision import transforms
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from .lora_util import train_lora, lora_model_func

def load_model(version="v1-5", torch_device='cuda', torch_dtype=torch.float32, verbose=True,
               lora_model=False, image_path="", mask_path="", save_lora_path="./lora"):
    pipe_paths = {
        'v1-5' : "runwayml/stable-diffusion-v1-5", 
        'v2-1' : "stabilityai/stable-diffusion-2-1",
        'xl'   : "stabilityai/stable-diffusion-xl-base-1.0"
    }
    pipe_path = pipe_paths.get(version, pipe_paths['v1-5'])
    pipe = StableDiffusionPipeline if version in ['v1-5', 'v2-1'] else StableDiffusionXLPipeline
    
    if verbose:
        print(f'Loading model from {pipe_path}.')
    pipe = pipe.from_pretrained(pipe_path, torch_dtype=torch_dtype).to(torch_device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    
    if lora_model:
        #pipe = train_lora(image_path=image_path, mask_path=mask_path, model=pipe)
        lora_model_func(image_path=image_path, mask_path=mask_path, model=pipe, save_lora_path="./lora")
        pipe.load_lora_weights(
        "./lora",
        weight_name="pytorch_lora_weights.safetensors",  # 如果你保存时用了该文件名
        adapter_name="lora"                              # 给这个 adapter 取个名字，方便切换
        ) #:contentReference[oaicite:0]{index=0}
        
    """
    if version in ['v1-5', 'v2-1']:
        subfolder, weight_name, ip_adapter_scale = "models", "ip-adapter-plus_sd15.bin", 0.5
    else: 
        subfolder, weight_name, ip_adapter_scale = "sdxl_models", "ip-adapter_sdxl.bin", 0.6
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder=subfolder, weight_name=weight_name)
    pipe.set_ip_adapter_scale(ip_adapter_scale)
    """
    
    tokenizer_2 = pipe.tokenizer_2 if version == 'xl' else None
    text_encoder_2 = pipe.text_encoder_2 if version == 'xl' else None

    return pipe.vae, pipe.tokenizer, pipe.text_encoder, pipe.unet, pipe.scheduler, pipe.feature_extractor, pipe.image_encoder, tokenizer_2, text_encoder_2

@torch.no_grad()
def get_text_embed(prompt: list, tokenizer, text_encoder, tokenizer_2=None, text_encoder_2=None, torch_device='cuda'):
    text_input = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
    prompt_embeds = text_encoder(text_input.input_ids.to(torch_device), output_hidden_states=True)
    pooled_prompt_embeds, prompt_embeds = prompt_embeds[0], prompt_embeds.hidden_states[-2]

    if tokenizer_2 is not None and text_encoder_2 is not None:
        text_input = tokenizer_2(prompt, padding="max_length", max_length=tokenizer_2.model_max_length, truncation=True, return_tensors="pt")
        prompt_embeds_2 = text_encoder_2(text_input.input_ids.to(torch_device), output_hidden_states=True)
        pooled_prompt_embeds, prompt_embeds_2 = prompt_embeds_2[0], prompt_embeds_2.hidden_states[-2]
        prompt_embeds = torch.cat([prompt_embeds, prompt_embeds_2], dim=-1)

    return pooled_prompt_embeds, prompt_embeds

@torch.no_grad()
def get_img_latent(image, vae, torch_device='cuda', dtype=torch.float32, size=None):
    # upcast vae for sdxl, attention blocks can be in torch.float16
    upcast_dtype = torch.float32 if 'xl-base-1.0' in vae.config._name_or_path and dtype == torch.float32 else dtype
    if dtype == torch.float32:
        vae = vae.to(upcast_dtype)
        for module in [vae.post_quant_conv, vae.decoder.conv_in, vae.decoder.mid_block]:
            module = module.to(dtype)

    image = Image.open(image).convert('RGB') if isinstance(image, str) else Image.fromarray(image)
    image = image.resize(size) if size else image
    image = transforms.ToTensor()(image).unsqueeze(0).to(torch_device, upcast_dtype)
    latents = vae.encode(image * 2 - 1).latent_dist.sample() * 0.18215
    return latents.to(dtype)

def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Sampler():
    def __init__(self, unet, scheduler, num_steps=100):
        scheduler.set_timesteps(num_steps)
        self.num_inference_steps = num_steps
        self.num_train_timesteps = len(scheduler)

        self.alphas = scheduler.alphas
        self.alphas_cumprod = scheduler.alphas_cumprod

        self.final_alpha_cumprod = torch.tensor(1.0)
        self.initial_alpha_cumprod = torch.tensor(1.0)

        self.unet = unet

    def add_noise_from_x0(self, sample, timestep, noise=None):
        """
        sample:     [B, C, H, W]  clean latent
        timestep:      [B] or scalar LongTensor
        noise:  optional, same shape as x0
        """
        if noise is None:
            noise = torch.randn_like(sample)

        # device / dtype 对齐
        alphas_cumprod = self.alphas_cumprod.to(device=sample.device, dtype=sample.dtype,)
        sqrt_alpha_bar = alphas_cumprod[timestep].sqrt()
        sqrt_one_minus_alpha_bar = (1.0 - alphas_cumprod[timestep]).sqrt()

        while sqrt_alpha_bar.ndim < sample.ndim:
            sqrt_alpha_bar = sqrt_alpha_bar.unsqueeze(-1)
            sqrt_one_minus_alpha_bar = sqrt_one_minus_alpha_bar.unsqueeze(-1)

        noisy_sample = sqrt_alpha_bar * sample + sqrt_one_minus_alpha_bar * noise
        return noisy_sample


    def prepare_attention(self, pred_type='ori', set_store=True):
        for name, module in self.unet.attn_processors.items():
            module.set_storage(set_store, pred_type)

    def do_self_guidance(self, time, T):
        if time <= int((5 * T) / 16):
            return True
        elif time >= int(T - T / 32):
            return False
        elif time % 2 == 0:
            return True
        else:
            return False

    def get_eps(self, img, timestep, guidance_scale, text_embeddings, lora_scale=None, added_cond_kwargs=None, is_guidance=False, guidance_kwargs=None):
        if is_guidance and added_cond_kwargs is not None:
            pred_type, set_store, cond_prompt_embeds, cross_attention_kwargs_sg, feature_layer, hook = guidance_kwargs.values()
            self.prepare_attention(pred_type=pred_type, set_store=set_store)
            noise_pred = self.unet(
                img,
                timestep,
                encoder_hidden_states=cond_prompt_embeds,  # 对应有条件condition下的attention 的响应 / feature / 存储
                cross_attention_kwargs=cross_attention_kwargs_sg,
            ).sample
            feats = hook.feats if feature_layer is not None else None
            if pred_type == 'edit':
                self.unet.zero_grad()

        guidance_scale = max(1, guidance_scale)
        #lora_scale = 0.5 #if auto_sequencedrag_redoing_withlora
        text_embeddings = text_embeddings if guidance_scale > 1. else text_embeddings[-1:]
        latent_model_input = torch.cat([img] * 2) if guidance_scale > 1. else img #注意regiondrag guidance为1只有一个latent 但目前复现这片不是后面改改
        cross_attention_kwargs = None if lora_scale is None else {"scale": lora_scale}
        if guidance_scale == 1. and added_cond_kwargs is not None:
            added_cond_kwargs = {k: v[-1:] for k, v in added_cond_kwargs.items()}
        noise_pred = self.unet(latent_model_input, timestep, encoder_hidden_states=text_embeddings, cross_attention_kwargs=cross_attention_kwargs, added_cond_kwargs=added_cond_kwargs).sample
        if guidance_scale > 1.:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        elif guidance_scale == 1.:
            noise_pred_text = noise_pred
            noise_pred_uncond = 0.
        else:
            raise NotImplementedError(guidance_scale)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        if is_guidance:
            return noise_pred, feats
        else:
            return noise_pred


    def sample(self, timestep, sample, guidance_scale, text_embeddings, sde=False, noise=None, eta=1., lora_scale=None, added_cond_kwargs=None,
              blend=False, repaint=False, gt=None, mask=None, is_guidance=False, guidance_kwargs=None, timestep_index=None, edit_ori=True):
        prev_timestep = timestep - self.num_train_timesteps // self.num_inference_steps

        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else self.final_alpha_cumprod

        beta_prod_t = 1 - alpha_prod_t
    
        #借鉴repaint引入gt
        if repaint:
            gt_sample = (alpha_prod_t ** (0.5) * gt + 
                         beta_prod_t ** (0.5) * torch.randn_like(sample, device=sample.device))
            sample = torch.where(mask == 1, gt_sample, sample)
            noise = None
        #线性混合
        if blend:
            gt_sample = (alpha_prod_t ** (0.5) * gt + 
                         beta_prod_t ** (0.5) * torch.randn_like(sample, device=sample.device))
            sample = torch.where(mask == 1, gt_sample, sample)
            noise = None

        if is_guidance:
            if edit_ori:
                """
                ori_noise_pred, ori_feats = self.sample(...) 
                ori_latents = self.scheduler.step(ori_noise_pred, t, ori_latents, **extra_step_kwargs).prev_sample
                """
                cond_prompt_embeds, hook, feature_layer = guidance_kwargs.values()
                ori_guidance_kwargs = {"pred_type": 'ori', "set_store": True,
                                       "cond_prompt_embeds": cond_prompt_embeds, "cross_attention_kwargs_sg": None,
                                       "feature_layer": feature_layer, "hook": hook}
                ori_eps, ori_feats = self.get_eps(sample, timestep, guidance_scale, text_embeddings, lora_scale,
                                                  added_cond_kwargs,
                                                  is_guidance=True, guidance_kwargs=ori_guidance_kwargs)
                eps = ori_eps
            else:
                """
                    with torch.enable_grad():
                        latents = latents.clone().detach().requires_grad_(True)
                        for guidance_iter in range(max_guidance_iter_per_step):  # max_guidance_iter_per_step=1,3,5都有
                            edit_noise_pred, edit_feats = self.sample(...)
                            if self.do_self_guidance(...):
                                loss = guidance_func(...) grad_cond = torch.autograd.grad(...)[0] ... edit_noise_pred += g_weight * sig_t * grad_cond
                        latents = edit_scheduler.step(edit_noise_pred, t, latents, **extra_step_kwargs).prev_sample
                """
                max_guidance_iter_per_step, cond_prompt_embeds, guidance_func, attention_store, indices, g_weight, hook, ori_feats, feature_layer = guidance_kwargs.values()
                with torch.enable_grad():
                    sample = sample.clone().detach().requires_grad_(True)
                    for guidance_iter in range(max_guidance_iter_per_step):  # max_guidance_iter_per_step=1,3,5都有
                        edit_guidance_kwargs = {"pred_type": 'edit', "set_store": True, "cond_prompt_embeds": cond_prompt_embeds, "cross_attention_kwargs_sg": None, "feature_layer": feature_layer, "hook": hook}
                        edit_eps, edit_feats = self.get_eps(sample, timestep, guidance_scale, text_embeddings, lora_scale, added_cond_kwargs,
                                                  is_guidance=True, guidance_kwargs=edit_guidance_kwargs)
                        if self.do_self_guidance(timestep_index, self.num_inference_steps):
                            loss = guidance_func(attention_store, indices, ori_feats=ori_feats, edit_feats=edit_feats)
                            grad_cond = torch.autograd.grad(
                                loss.requires_grad_(True),
                                [sample],
                                retain_graph=True,
                            )[0]
                            sig_t = 1 - self.alphas_cumprod[timestep]
                            edit_eps += g_weight * sig_t * grad_cond
                eps = edit_eps.clone().detach().requires_grad_(False)
        else:
            #ori_guidance_kwargs = {"pred_type":'ori', "set_store":True, "cond_prompt_embeds":ori_cond_prompt_embeds,
            #"cross_attention_kwargs_sg":None, "feature_layer":None, "hook":hook}
            eps = self.get_eps(sample, timestep, guidance_scale, text_embeddings, lora_scale, added_cond_kwargs)
        
        sigma_t = eta * ((1 - alpha_prod_t_prev) / (1 - alpha_prod_t)) ** (0.5) * (1 - alpha_prod_t / alpha_prod_t_prev) ** (0.5) if sde else 0

        pred_original_sample = (sample - beta_prod_t ** (0.5) * eps) / alpha_prod_t ** (0.5)
        pred_sample_direction_coeff = (1 - alpha_prod_t_prev - sigma_t ** 2) ** (0.5)

        noise = torch.randn_like(sample, device=sample.device) if noise is None else noise
        img = alpha_prod_t_prev ** (0.5) * pred_original_sample + pred_sample_direction_coeff * eps + sigma_t * noise
        gc.collect()
        torch.cuda.empty_cache()
        if is_guidance and edit_ori:
            return img, ori_feats
        else:
            return img

    def forward_sde(self, timestep, sample, guidance_scale, text_embeddings, eta=1., lora_scale=None, added_cond_kwargs=None):
        prev_timestep = timestep + self.num_train_timesteps // self.num_inference_steps

        alpha_prod_t = self.alphas_cumprod[timestep] if timestep >= 0 else self.initial_alpha_cumprod
        alpha_prod_t_prev = self.alphas_cumprod[prev_timestep]

        beta_prod_t_prev = 1 - alpha_prod_t_prev

        x_prev = (alpha_prod_t_prev / alpha_prod_t) ** (0.5) * sample + (1 - alpha_prod_t_prev / alpha_prod_t) ** (0.5) * torch.randn_like(sample, device=sample.device)

        eps = self.get_eps(x_prev, prev_timestep, guidance_scale, text_embeddings, lora_scale, added_cond_kwargs)
        sigma_t_prev = eta * ((1 - alpha_prod_t) / (1 - alpha_prod_t_prev)) ** (0.5) * (1 - alpha_prod_t_prev / alpha_prod_t) ** (0.5)

        pred_original_sample = (x_prev - beta_prod_t_prev ** (0.5) * eps) / alpha_prod_t_prev ** (0.5)
        pred_sample_direction_coeff = (1 - alpha_prod_t - sigma_t_prev ** 2) ** (0.5)

        noise = (sample - alpha_prod_t ** (0.5) * pred_original_sample - pred_sample_direction_coeff * eps) / sigma_t_prev

        return x_prev, noise

    def undo(self, timestep, sample):
        prev_timestep = timestep + self.num_train_timesteps // self.num_inference_steps
        alpha_prod_t = self.alphas_cumprod[timestep] if timestep >= 0 else self.initial_alpha_cumprod
        alpha_prod_t_prev = self.alphas_cumprod[prev_timestep]

        x_prev = (alpha_prod_t_prev / alpha_prod_t) ** (0.5) * sample + (1 - alpha_prod_t_prev / alpha_prod_t) ** (
            0.5) * torch.randn_like(sample, device=sample.device)

        return x_prev

    def resample(self, timestep, sample, guidance_scale, text_embeddings, gt, mask, pesudo_t, pesudo, sde=False,
               eta=1., lora_scale=None, added_cond_kwargs=None, do_repaint=True):
        prev_timestep = timestep - self.num_train_timesteps // self.num_inference_steps
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else self.final_alpha_cumprod
        beta_prod_t = 1 - alpha_prod_t
        if do_repaint:
            if pesudo_t == timestep:
                sample = pesudo
            else:
                gt_sample = (alpha_prod_t ** (0.5) * gt +
                         beta_prod_t ** (0.5) * torch.randn_like(sample, device=sample.device))
                sample = torch.where(mask == 1, gt_sample, sample)
        eps = self.get_eps(sample, timestep, guidance_scale, text_embeddings, lora_scale, added_cond_kwargs)
        sigma_t = eta * ((1 - alpha_prod_t_prev) / (1 - alpha_prod_t)) ** (0.5) * (
                1 - alpha_prod_t / alpha_prod_t_prev) ** (0.5) if sde else 0
        pred_original_sample = (sample - beta_prod_t ** (0.5) * eps) / alpha_prod_t ** (0.5)
        pred_sample_direction_coeff = (1 - alpha_prod_t_prev - sigma_t ** 2) ** (0.5)
        forward_noise = torch.randn_like(sample, device=sample.device)

        img = alpha_prod_t_prev ** (
            0.5) * pred_original_sample + pred_sample_direction_coeff * eps + sigma_t * forward_noise
        return img