# 3rdparty/bento/fla/models/joyce/modeling_joyce_pretrain.py
from __future__ import annotations
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.utils import ModelOutput

from .config_joyce import JoyceAEConfig
from ...layers.joyce import (
    JoyceBlockCfg,
    JoyceCompressionBlock,
    JoyceUpsamplingBlock,
)


class JoyceAEReturn(ModelOutput):
    loss: Optional[torch.Tensor] = None
    recon: Optional[torch.Tensor] = None     # (B, T, D) reconstructed hiddens
    target: Optional[torch.Tensor] = None    # (B, T, D) original hiddens
    compressed: Optional[torch.Tensor] = None# (B, C, D) compressed tokens


class CompressionAutoEncoder(nn.Module):
    """Pure AE: given layer-L hidden states (B, T, D) → compress (B, C, D) → reconstruct (B, T, D)."""
    def __init__(self, cfg: JoyceAEConfig):
        super().__init__()
        blk = JoyceBlockCfg(
            dim=cfg.hidden_size,
            latent_dim=cfg.latent_dim,
            num_heads=cfg.num_heads,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
            norm_eps=cfg.norm_eps,
        )
        self.compress = JoyceCompressionBlock(
            cfg=blk,
            t_in=cfg.seq_len,
            t_out=cfg.num_compressed_tokens,
            depth=cfg.compression_depth,
            tie_up_down=cfg.tie_mixers,
        )
        self.upsample = JoyceUpsamplingBlock(
            cfg=blk,
            t_out=cfg.seq_len,
            t_in=cfg.num_compressed_tokens,
            depth=cfg.upsample_depth,
            tie_up_down=self.compress.mix_down if cfg.tie_mixers else None,
            use_refine_attn=cfg.use_refine_attn,
        )

    def forward(
        self,
        h_L: torch.Tensor,                       # (B, T, D) layer-L hidden states
        attn_mask: Optional[torch.Tensor] = None # optional additive mask for SDPA
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.compress(h_L, attn_mask=attn_mask)  # (B, C, D)
        y = self.upsample(z, x_ctx=h_L, attn_mask=attn_mask)  # (B, T, D)
        return z, y


class JoyceAutoencoderForPreTraining(nn.Module):
    """
    Wrapper that:
      * runs a frozen base model to obtain hidden states at layer L
      * applies CompressionAutoEncoder
      * computes L2 reconstruction loss (sum over tokens and channels)
    The base model must support `output_hidden_states=True`.
    """
    def __init__(self, base_model: nn.Module, cfg: JoyceAEConfig):
        super().__init__()
        self.base_model = base_model.eval()  # frozen
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        self.cfg = cfg
        self.ae = CompressionAutoEncoder(cfg)
        self.register_buffer(
            "attn_mask_cache",
            torch.zeros(1, cfg.seq_len, cfg.seq_len), persistent=False
        )  # kept for interface completeness (unused by default)

    @torch.no_grad()
    def _take_layer_L(self, bm_out: BaseModelOutputWithPast) -> torch.Tensor:
        # HF models usually return hidden_states as tuple(len = num_layers + 1)
        hs = bm_out.hidden_states
        assert hs is not None and len(hs) > self.cfg.compress_after_layer, \
            "Base model did not return enough hidden states; set output_hidden_states=True"
        return hs[self.cfg.compress_after_layer]  # (B, T, D)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **bm_kwargs,
    ) -> JoyceAEReturn:
        bm_kwargs = dict(bm_kwargs)
        bm_kwargs.update(dict(
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        ))
        with torch.no_grad():
            base_out = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **bm_kwargs,
            )
        hL = self._take_layer_L(base_out)  # (B, T, D)

        z, recon = self.ae(hL, attn_mask=None)

        # L2 reconstruction loss (sum over T and D, mean over batch)
        diff = recon - hL
        loss = (diff.pow(2).sum(dim=(1, 2))).mean()

        return JoyceAEReturn(
            loss=loss,
            recon=recon,
            target=hL.detach(),
            compressed=z.detach(),
        )
