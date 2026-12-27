import gc

import numpy as np
import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImageTransformer2DModel
from transformers import AutoTokenizer, Qwen3ForCausalLM

from attnflow.attention import AttentionBank, install_zimage_recorders
from attnflow.backends.base import FlowBackend


class ZImageBackend(FlowBackend):
    latent_stride = 8

    def __init__(self, model_dir, device):
        self.model_dir = model_dir
        self.device = device
        self.vae = AutoencoderKL.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32)
        self.vae.to(device).eval()
        self.scale = float(self.vae.config.scaling_factor)
        self.shift = float(getattr(self.vae.config, "shift_factor", 0.0) or 0.0)
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler")
        self.tokenizer = None
        self.text_encoder = None
        self.transformer = None
        self.prompt_embeds = None
        self.text_token_ids = None
        self.bank = AttentionBank()
        self.bank.enabled = False
        self._prompt = None

    def encode(self, image_rgb):
        tensor = torch.from_numpy(image_rgb.astype(np.float32) / 255.0)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = tensor * 2.0 - 1.0
        self.vae.to(self.device)
        with torch.no_grad():
            posterior = self.vae.encode(tensor).latent_dist.mode()
        return (posterior - self.shift) * self.scale

    def decode(self, latent):
        latent = latent.to(device=self.device, dtype=torch.float32)
        packed = latent / self.scale + self.shift
        self.vae.to(self.device)
        with torch.no_grad():
            image = self.vae.decode(packed).sample
        image = image.clamp(-1, 1).add(1).mul(127.5)
        array = image[0].permute(1, 2, 0).detach().cpu().numpy()
        return np.rint(array).clip(0, 255).astype(np.uint8)

    def prepare(self, prompt):
        if self.transformer is not None and self._prompt == prompt:
            self.vae.to("cpu")
            self.bank.enabled = False
            torch.cuda.empty_cache()
            return
        self._encode_text(prompt)
        self.vae.to("cpu")
        torch.cuda.empty_cache()
        self.transformer = ZImageTransformer2DModel.from_pretrained(
            self.model_dir, subfolder="transformer", torch_dtype=torch.bfloat16
        )
        self.transformer.to(self.device).eval()
        install_zimage_recorders(self.transformer, self.bank)
        self.bank.enabled = False
        self._prompt = prompt

    def _encode_text(self, prompt):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, subfolder="tokenizer")
        self.text_encoder = Qwen3ForCausalLM.from_pretrained(
            self.model_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16
        )
        self.text_encoder.to(self.device).eval()
        messages = [{"role": "user", "content": prompt}]
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
        except TypeError:
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        tokens = self.tokenizer(
            [rendered], padding="max_length", max_length=512, truncation=True, return_tensors="pt"
        )
        input_ids = tokens.input_ids.to(self.device)
        mask = tokens.attention_mask.to(self.device).bool()
        with torch.no_grad():
            hidden = self.text_encoder(
                input_ids=input_ids, attention_mask=mask, output_hidden_states=True
            ).hidden_states[-2]
        self.prompt_embeds = [hidden[0][mask[0]].to(dtype=torch.bfloat16)]
        self.text_token_ids = input_ids[0][mask[0]].detach().cpu()
        self.text_encoder.to("cpu")
        del self.text_encoder
        self.text_encoder = None
        gc.collect()
        torch.cuda.empty_cache()

    def text_token_index(self, prompt):
        if self.text_token_ids is None:
            raise RuntimeError("prepare() has not been called")
        return self.text_token_ids

    def velocity(self, latent, sigma):
        _, _, height, width = latent.shape
        self.bank.image_len = (height // 2) * (width // 2)
        self.bank.grid = (height // 2, width // 2)
        self.bank.text_len = int(self.prompt_embeds[0].shape[0])
        self.bank.indices = torch.arange(self.bank.text_len)
        scheduler_t = torch.tensor([sigma * 1000.0], device=self.device, dtype=torch.float32)
        model_t = (1000.0 - scheduler_t) / 1000.0
        model_input = latent.to(device=self.device, dtype=self.transformer.dtype).unsqueeze(2)
        samples = list(model_input.unbind(dim=0))
        output = self.transformer(
            samples,
            model_t.to(dtype=self.transformer.dtype),
            self.prompt_embeds,
            return_dict=False,
        )[0]
        if torch.is_tensor(output):
            prediction = output.float()
        else:
            prediction = torch.stack([item.float() for item in output], dim=0)
        if prediction.ndim == 5:
            prediction = prediction.squeeze(2)
        return -prediction
