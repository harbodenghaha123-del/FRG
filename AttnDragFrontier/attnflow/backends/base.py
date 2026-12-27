class FlowBackend:
    latent_stride = 8

    def encode(self, image_rgb):
        raise NotImplementedError

    def decode(self, latent):
        raise NotImplementedError

    def velocity(self, latent, sigma):
        raise NotImplementedError

    def prepare(self, prompt):
        raise NotImplementedError

    def image_text_attention(self):
        return []

    def image_features(self):
        return None

    def text_token_index(self, prompt):
        raise NotImplementedError
