import torch
import torch.nn.functional as F
import random
import kornia
import numpy as np
from PIL import Image
from torchvision import transforms
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from tqdm import tqdm
import os

def tokenize_prompt(tokenizer, prompt, tokenizer_max_length=None):
    #转为tokens进行prompt分词
    if tokenizer_max_length is not None:
        max_length = tokenizer_max_length
    else:
        max_length = tokenizer.model_max_length
    text_inputs = tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return text_inputs

def encode_prompt(text_encoder, input_ids, attention_mask, text_encoder_use_attention_mask=False):
    #编码prompt
    with torch.no_grad():
        text_input_ids = input_ids.to(text_encoder.device)
        if text_encoder_use_attention_mask:
            attention_mask = attention_mask.to(text_encoder.device)
        else:
            attention_mask = None
        prompt_embeds = text_encoder(
            text_input_ids,
            attention_mask=attention_mask,
        )
        prompt_embeds = prompt_embeds[0]
        return prompt_embeds

def train_lora(image_path, mask_path, model):
    # Define the image and mask transformations
    gpu_id = '0'
    h = w = 512
    device = torch.device(f"cuda:{gpu_id}") if torch.cuda.is_available() else torch.device("cpu")
    num_iter = 100
    lr = 1e-5
    '''
    all_params_to_be_optimized = (
    list(model.unet.parameters()) + 
    list(model.vae.parameters()) + 
    list(model.text_encoder.parameters()))
    '''
    '''
    for param in pipeline.text_encoder.parameters():
        param.requires_grad = False
    '''

    #params_to_be_optimized = list(model.parameters())
    #params_to_be_optimized = list(model.unet.parameters())#改了改
    #optimizer = torch.optim.Adam(params_to_be_optimized, lr=lr)
    model.vae.requires_grad_(True)
    model.unet.requires_grad_(True)
    optimizer = torch.optim.Adam([
        {'params': model.vae.parameters(), 'lr': lr},
        {'params': model.unet.parameters(), 'lr': lr}], lr=lr)
    img_transforms = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: x.unsqueeze(0) * 2. - 1)])
    mask_transforms = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: (x.unsqueeze(0) > 0).float())])
    image = Image.open(image_path).convert('RGB').resize((h,w), Image.Resampling.BILINEAR)
    mask = Image.open(mask_path).convert('L').resize((h,w), Image.Resampling.BILINEAR)
    x = img_transforms(image).to(device)
    m = mask_transforms(mask).to(device)
    m = 1 - m  # Invert mask
    x_in = x * (1 - m)
    with torch.no_grad():
        z_xm = model.vae.encode(x_in).latent_dist.sample() * 0.18215
    z_m = F.interpolate(m, size=(h // 8, w // 8)) # latent mask 
    z_m = kornia.morphology.dilation(z_m, torch.ones((3,3),device=device)) # dilate mask a little bit
    prompt = ""# Example prompt
    # 分词
    text_inputs = tokenize_prompt(model.tokenizer, prompt, tokenizer_max_length=None)
    # 编码
    '''
    (Pdb) uc.shape
torch.Size([1, 77, 768])
(Pdb) uc
tensor([[[-0.3884,  0.0229, -0.0523,  ..., -0.4902, -0.3066,  0.0674],
         [-0.3718, -1.4492, -0.3394,  ...,  0.9468,  0.1851, -1.1035],
         [-0.5107, -1.4629, -0.2927,  ...,  1.0410,  0.0692, -1.0283],
         ...,
         [ 0.4985, -0.9556, -0.6626,  ...,  1.5996, -1.0645, -0.2175],
         [ 0.4998, -0.9463, -0.6650,  ...,  1.6455, -1.0869, -0.2075],
         [ 0.4919, -0.8145, -0.4912,  ...,  1.6094, -1.0176, -0.2482]]],
       device='cuda:0', dtype=torch.float16, grad_fn=<NativeLayerNormBackward0>)
(Pdb) 
    '''
    uc = text_embedding = encode_prompt(
        model.text_encoder,
        text_inputs.input_ids,
        text_inputs.attention_mask,
        text_encoder_use_attention_mask=False)
    #model.train()
    model.unet.train()  # 将 UNet 设置为训练模式
    model.vae.train()   # 将 VAE 设置为训练模式
    #import pdb;pdb.set_trace()
    pbar = tqdm(range(num_iter), desc='Fine-tune the model')
    for i in pbar:
        optimizer.zero_grad()
        noise = torch.randn_like(z_xm)
        t_emb = torch.randint(0, model.scheduler.config.num_train_timesteps, (1,), device=device)
        z_t = model.scheduler.add_noise(z_xm, noise, t_emb)  # Apply noise to latents
        pred_noise = model.unet(z_t, t_emb, text_embedding).sample
        loss_noise = F.mse_loss(pred_noise * (1 - z_m), noise * (1 - z_m))
        loss = loss_noise
        losses_dict = {"loss": loss.item()}
        pbar.set_postfix(losses_dict)
        loss.backward()
        optimizer.step()

    return model
