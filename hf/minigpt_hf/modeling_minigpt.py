"""MinigptForCausalLM — HF-compatible wrapper for minigpt-21m.

Architecture mirrors the training code exactly:
  x = tok_emb(ids) + pos_emb(arange(T))
  x = blocks(x)            # pre-norm, fused QKV, causal SDPA, GELU FFN 4x
  logits = lm_head(ln_f(x))
Weight tying: lm_head.weight = tok_emb.weight.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions

from .configuration_minigpt import MinigptConfig


class MinigptBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        C = config.n_embd
        self.ln1 = nn.LayerNorm(C)
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.proj = nn.Linear(C, C, bias=False)
        self.attn_drop = nn.Dropout(config.attn_drop)
        self.ln2 = nn.LayerNorm(C)
        self.FFN = nn.Sequential(
            nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C)
        )
        self.drop = nn.Dropout(config.resid_drop)
        self.n_head = config.n_head
        self.head_size = C // config.n_head

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_head, self.head_size)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(y))
        x = x + self.drop(self.FFN(self.ln2(x)))
        return x


class MinigptForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MinigptConfig
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        C, T, V = config.n_embd, config.n_positions, config.vocab_size
        self.tok_emb = nn.Embedding(V, C)
        self.pos_emb = nn.Embedding(T, C)
        self.blocks = nn.ModuleList([MinigptBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(C)
        self.lm_head = nn.Linear(C, V)  # bias=True, matches training code
        self.lm_head.weight = self.tok_emb.weight  # weight tying (bias kept)
        self.post_init()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutputWithCrossAttentions(loss=loss, logits=logits)

    def get_input_embeddings(self):
        return self.tok_emb

    def get_output_embeddings(self):
        return self.lm_head

    def set_input_embeddings(self, value):
        self.tok_emb = value

    def set_output_embeddings(self, value):
        self.lm_head = value

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        # context is capped at n_positions by the training code; keep parity
        return {"input_ids": input_ids[:, -self.config.n_positions :]}
