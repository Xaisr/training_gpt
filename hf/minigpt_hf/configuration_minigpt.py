"""MinigptConfig — configuration for the minigpt-21m models.

A minimal GPT: learned token + position embeddings, pre-norm transformer
blocks (fused QKV, SDPA, GELU FFN), final LayerNorm, tied lm_head.
"""
from transformers import PretrainedConfig


class MinigptConfig(PretrainedConfig):
    model_type = "minigpt"

    def __init__(
        self,
        vocab_size=8000,
        n_embd=384,
        n_layer=10,
        n_head=6,
        n_positions=512,
        resid_drop=0.0,
        attn_drop=0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_positions = n_positions
        self.resid_drop = resid_drop
        self.attn_drop = attn_drop
