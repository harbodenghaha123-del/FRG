import gc

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
from transformers import AutoTokenizer, Qwen3ForCausalLM

from attnflow.attention import AttentionBank, install_flux2_recorders
from attnflow.backends.base import FlowBackend


class Flux2KleinBackend(FlowBackend):
    latent_stride = 16

    def __init__(self, model_dir, device):
        self.model_dir = model_dir
        self.device = device
        self.vae = AutoencoderKLFlux2.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32)
        self.vae.to(device).eval()
        self.tokenizer = None
        self.text_encoder = None
        self.transformer = None
        self.prompt_embeds = None
        self.text_ids = None
        self.bank = AttentionBank()
        self.bank.enabled = False

    def encode(self, image_rgb):
        tensor = torch.from_numpy(image_rgb.astype(np.float32) / 255.0)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = tensor * 2.0 - 1.0
        self.vae.to(self.device)
        with torch.no_grad():
            posterior = self.vae.encode(tensor).latent_dist.mode()
            packed = _patchify(posterior)
            mean, std = self._batch_norm_stats(packed)
            latent = (packed - mean) / std
        self.latent_stride = image_rgb.shape[0] // latent.shape[-2]
        return latent

    def decode(self, latent):
        latent = latent.to(device=self.device, dtype=torch.float32)
        mean, std = self._batch_norm_stats(latent)
        restored = _unpatchify(latent * std + mean)
        self.vae.to(self.device)
        with torch.no_grad():
            image = self.vae.decode(restored).sample
        image = image.clamp(-1, 1).add(1).mul(127.5)
        array = image[0].permute(1, 2, 0).detach().cpu().numpy()
        return np.rint(array).clip(0, 255).astype(np.uint8)

    def prepare(self, prompt):
        self._encode_text(prompt)
        self.vae.to("cpu")
        torch.cuda.empty_cache()
        self.transformer = Flux2Transformer2DModel.from_pretrained(
            self.model_dir, subfolder="transformer", torch_dtype=torch.bfloat16
        )
        self.transformer.to(self.device).eval()
        install_flux2_recorders(self.transformer, self.bank)
        self.bank.enabled = False

    def _encode_text(self, prompt):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, subfolder="tokenizer")
        self.text_encoder = Qwen3ForCausalLM.from_pretrained(
            self.model_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16
        )
        self.text_encoder.to(self.device).eval()
        messages = [{"role": "user", "content": prompt}]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        tokens = self.tokenizer(
            rendered, return_tensors="pt", padding="max_length", truncation=True, max_length=512
        )
        input_ids = tokens.input_ids.to(self.device)
        mask = tokens.attention_mask.to(self.device)
        with torch.no_grad():
            hidden = self.text_encoder(
                input_ids=input_ids, attention_mask=mask, output_hidden_states=True, use_cache=False
            ).hidden_states
            stacked = torch.stack([hidden[9], hidden[18], hidden[27]], dim=1)
        batch, layers, length, dim = stacked.shape
        self.prompt_embeds = stacked.permute(0, 2, 1, 3).reshape(batch, length, layers * dim).to(torch.bfloat16)
        kept = mask[0].nonzero(as_tuple=False).flatten()
        self.bank.indices = kept.detach().cpu()
        self.text_ids = _text_ids(length, self.device)
        self.text_encoder.to("cpu")
        del self.text_encoder
        self.text_encoder = None
        gc.collect()
        torch.cuda.empty_cache()

    def velocity(self, latent, sigma):
        batch, _, height, width = latent.shape
        self.bank.image_len = height * width
        self.bank.grid = (height, width)
        self.bank.text_len = int(self.prompt_embeds.shape[1])
        tokens = latent.flatten(2).transpose(1, 2).to(dtype=self.transformer.dtype)
        timestep = torch.full((batch,), float(sigma), device=self.device, dtype=tokens.dtype)
        image_ids = _latent_ids(latent)
        output = self.transformer(
            hidden_states=tokens,
            timestep=timestep,
            guidance=None,
            encoder_hidden_states=self.prompt_embeds,
            txt_ids=self.text_ids,
            img_ids=image_ids,
            return_dict=False,
        )[0]
        prediction = output[:, : tokens.shape[1]].transpose(1, 2).reshape(batch, -1, height, width).float()
        return prediction

    def _batch_norm_stats(self, packed):
        eps = float(self.vae.config.batch_norm_eps)
        mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(packed)
        std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + eps).to(packed)
        return mean, std


def _patchify(latents):
    batch, channels, height, width = latents.shape
    latents = latents.view(batch, channels, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(batch, channels * 4, height // 2, width // 2)


def _unpatchify(latents):
    batch, channels, height, width = latents.shape
    latents = latents.reshape(batch, channels // 4, 2, 2, height, width)
    latents = latents.permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(batch, channels // 4, height * 2, width * 2)


def _latent_ids(latent):
    batch, _, height, width = latent.shape
    ids = torch.cartesian_prod(
        torch.arange(1, device=latent.device),
        torch.arange(height, device=latent.device),
        torch.arange(width, device=latent.device),
        torch.arange(1, device=latent.device),
    ).to(latent.device)
    return ids.unsqueeze(0).expand(batch, -1, -1)


def _text_ids(length, device):
    ids = torch.cartesian_prod(
        torch.arange(1, device=device),
        torch.arange(1, device=device),
        torch.arange(1, device=device),
        torch.arange(length, device=device),
    ).to(device)
    return ids.unsqueeze(0)
