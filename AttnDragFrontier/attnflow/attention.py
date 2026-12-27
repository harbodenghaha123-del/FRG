import torch


class AttentionBank:
    def __init__(self):
        self.enabled = False
        self.branch = "edit"
        self.image_len = 0
        self.text_len = 0
        self.grid = (1, 1)
        self.indices = None
        self.buckets = {}
        self.features = {}
        self.begin("edit")
        self.begin("ori")

    def begin(self, branch):
        self.branch = branch
        self.buckets[branch] = {"down": [], "mid": [], "up": []}
        self.features.pop(branch, None)
        self.enabled = True

    def maps(self, branch):
        return self.buckets[branch]

    def add(self, place, probs):
        if not self.enabled:
            return
        # chunk(2)[1] in the SD loss is the conditional half.
        stored = torch.cat([torch.zeros_like(probs), probs], dim=0)
        self.buckets[self.branch][place].append(stored)

    def set_features(self, tokens):
        if not self.enabled:
            return
        height, width = self.grid
        batch, length, channels = tokens.shape
        if length != height * width:
            return
        mapped = tokens.float().transpose(1, 2).reshape(batch, channels, height, width)
        self.features[self.branch] = mapped


def image_text_probs(query, key, image_span, text_span, key_mask=None):
    # query, key: [batch, sequence, heads, dim]
    image_q = query[:, image_span]
    text_k = key[:, text_span]
    scale = image_q.shape[-1] ** -0.5
    text_logits = torch.einsum("bihd,bjhd->bhij", image_q, text_k) * scale
    all_logits = torch.einsum("bihd,bjhd->bhij", image_q, key) * scale
    if key_mask is not None:
        all_logits = all_logits.masked_fill(~key_mask[:, None, None, :], torch.finfo(all_logits.dtype).min)
    log_z = torch.logsumexp(all_logits.float(), dim=-1, keepdim=True)
    probs = torch.exp(text_logits.float() - log_z)
    return probs[0]


def _z_query_key(attn, hidden_states, freqs_cis):
    query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
    key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
    if attn.norm_q is not None:
        query = attn.norm_q(query)
    if attn.norm_k is not None:
        key = attn.norm_k(key)
    if freqs_cis is not None:
        query = _z_rope(query, freqs_cis)
        key = _z_rope(key, freqs_cis)
    return query, key


def _z_rope(x_in, freqs_cis):
    with torch.amp.autocast("cuda", enabled=False):
        x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
        freqs_cis = freqs_cis.unsqueeze(2)
        return torch.view_as_real(x * freqs_cis).flatten(3).type_as(x_in)


class RecordingZProcessor:
    def __init__(self, base, bank, place, capture_features=False):
        self.base = base
        self.bank = bank
        self.place = place
        self.capture_features = capture_features

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, freqs_cis=None):
        if self.bank.enabled and self.bank.image_len > 0 and self.bank.text_len > 0:
            query, key = _z_query_key(attn, hidden_states, freqs_cis)
            image_end = self.bank.image_len
            text_end = image_end + self.bank.text_len
            probs = image_text_probs(query, key, slice(0, image_end), slice(image_end, text_end))
            self.bank.add(self.place, probs)
            if self.capture_features:
                self.bank.set_features(hidden_states[:, :image_end])
        return self.base(attn, hidden_states, encoder_hidden_states, attention_mask, freqs_cis)


def install_zimage_recorders(transformer, bank):
    from diffusers.models.transformers.transformer_z_image import ZSingleStreamAttnProcessor

    total = len(transformer.layers)
    for index, layer in enumerate(transformer.layers):
        place = _place(index, total)
        capture = index == total - 1
        layer.attention.processor = RecordingZProcessor(
            ZSingleStreamAttnProcessor(), bank, place, capture_features=capture
        )
    if hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()


def _flux_query_key_double(attn, hidden_states, encoder_hidden_states, image_rotary_emb):
    from diffusers.models.embeddings import apply_rotary_emb
    from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections

    query, key, _, encoder_query, encoder_key, _ = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
    query = attn.norm_q(query.unflatten(-1, (-1, attn.head_dim)))
    key = attn.norm_k(key.unflatten(-1, (-1, attn.head_dim)))
    encoder_query = attn.norm_added_q(encoder_query.unflatten(-1, (-1, attn.head_dim)))
    encoder_key = attn.norm_added_k(encoder_key.unflatten(-1, (-1, attn.head_dim)))
    query = torch.cat([encoder_query, query], dim=1)
    key = torch.cat([encoder_key, key], dim=1)
    if image_rotary_emb is not None:
        query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
        key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
    return query, key


def _flux_query_key_single(attn, hidden_states, image_rotary_emb):
    from diffusers.models.embeddings import apply_rotary_emb

    projected = attn.to_qkv_mlp_proj(hidden_states)
    qkv_dim = 3 * attn.inner_dim
    mlp_dim = attn.mlp_hidden_dim * attn.mlp_mult_factor
    local_qkv = projected.shape[-1] * qkv_dim // (qkv_dim + mlp_dim)
    qkv, _ = torch.split(projected, [local_qkv, projected.shape[-1] - local_qkv], dim=-1)
    query, key, _ = qkv.chunk(3, dim=-1)
    query = attn.norm_q(query.unflatten(-1, (-1, attn.head_dim)))
    key = attn.norm_k(key.unflatten(-1, (-1, attn.head_dim)))
    if image_rotary_emb is not None:
        query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
        key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
    return query, key


class RecordingFluxDouble:
    def __init__(self, base, bank, place):
        self.base = base
        self.bank = bank
        self.place = place

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        if self.bank.enabled and encoder_hidden_states is not None:
            query, key = _flux_query_key_double(attn, hidden_states, encoder_hidden_states, image_rotary_emb)
            text_len = encoder_hidden_states.shape[1]
            image_len = hidden_states.shape[1]
            probs = image_text_probs(query, key, slice(text_len, text_len + image_len), slice(0, text_len))
            self.bank.add(self.place, probs)
        return self.base(
            attn,
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            image_rotary_emb=image_rotary_emb,
        )


class RecordingFluxSingle:
    def __init__(self, base, bank, place, capture_features=False):
        self.base = base
        self.bank = bank
        self.place = place
        self.capture_features = capture_features

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        if self.bank.enabled and self.bank.text_len > 0:
            query, key = _flux_query_key_single(attn, hidden_states, image_rotary_emb)
            text_len = self.bank.text_len
            image_len = self.bank.image_len
            probs = image_text_probs(query, key, slice(text_len, text_len + image_len), slice(0, text_len))
            self.bank.add(self.place, probs)
            if self.capture_features:
                self.bank.set_features(hidden_states[:, text_len : text_len + image_len])
        return self.base(attn, hidden_states, attention_mask=attention_mask, image_rotary_emb=image_rotary_emb)


def install_flux2_recorders(transformer, bank):
    from diffusers.models.transformers.transformer_flux2 import Flux2AttnProcessor, Flux2ParallelSelfAttnProcessor

    double_n = len(transformer.transformer_blocks)
    single_n = len(transformer.single_transformer_blocks)
    total = double_n + single_n
    for index, block in enumerate(transformer.transformer_blocks):
        block.attn.set_processor(RecordingFluxDouble(Flux2AttnProcessor(), bank, _place(index, total)))
    for index, block in enumerate(transformer.single_transformer_blocks):
        global_index = double_n + index
        block.attn.set_processor(
            RecordingFluxSingle(
                Flux2ParallelSelfAttnProcessor(),
                bank,
                _place(global_index, total),
                capture_features=index == single_n - 1,
            )
        )
    if hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()


def _place(index, total):
    if index >= total - 4:
        return "up"
    if index >= total // 2:
        return "mid"
    return "down"
