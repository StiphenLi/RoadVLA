"""Perceiver-style multimodal fusion for image, language, and ego state."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from utils.config import FusionConfig
from utils.transforms import normalize_ego_pose


@dataclass
class FusionOutput:
    latents: torch.Tensor
    pooled: torch.Tensor
    memory_mask: torch.Tensor


class FeedForward(nn.Module):
    def __init__(self, dimension: int, multiplier: int, dropout: float) -> None:
        super().__init__()
        hidden = dimension * multiplier
        self.network = nn.Sequential(
            nn.Linear(dimension, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dimension),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class PerceiverFusionBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        feedforward_multiplier: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.cross_query_norm = nn.LayerNorm(hidden_dim)
        self.cross_memory_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_dropout = nn.Dropout(dropout)
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.self_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = FeedForward(hidden_dim, feedforward_multiplier, dropout)

    def forward(
        self,
        latents: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
    ) -> torch.Tensor:
        query = self.cross_query_norm(latents)
        normalized_memory = self.cross_memory_norm(memory)
        cross, _ = self.cross_attention(
            query=query,
            key=normalized_memory,
            value=normalized_memory,
            key_padding_mask=~memory_mask,
            need_weights=False,
        )
        latents = latents + self.cross_dropout(cross)
        normalized = self.self_norm(latents)
        self_attended, _ = self.self_attention(
            query=normalized,
            key=normalized,
            value=normalized,
            need_weights=False,
        )
        latents = latents + self.self_dropout(self_attended)
        latents = latents + self.ffn(self.ffn_norm(latents))
        return latents


class MultiModalPerceiverFusion(nn.Module):
    """Compress variable-length vision/language tokens to fixed scene latents."""

    def __init__(self, vision_dim: int, language_dim: int, config: FusionConfig) -> None:
        super().__init__()
        self.config = config
        self.vision_projection = nn.Sequential(
            nn.LayerNorm(vision_dim), nn.Linear(vision_dim, config.hidden_dim)
        )
        self.language_projection = nn.Sequential(
            nn.LayerNorm(language_dim), nn.Linear(language_dim, config.hidden_dim)
        )
        self.position_projection = nn.Sequential(
            nn.Linear(4, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.motion_projection = nn.Sequential(
            nn.Linear(3, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.modality_embedding = nn.Parameter(torch.empty(4, config.hidden_dim))
        self.latent_queries = nn.Parameter(torch.empty(1, config.num_latents, config.hidden_dim))
        self.blocks = nn.ModuleList(
            [
                PerceiverFusionBlock(
                    hidden_dim=config.hidden_dim,
                    num_heads=config.num_heads,
                    feedforward_multiplier=config.feedforward_multiplier,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.hidden_dim)
        self.pool_attention = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(config.hidden_dim // 2, 1),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.latent_queries, std=0.02)
        nn.init.trunc_normal_(self.modality_embedding, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        vision_tokens: torch.Tensor,
        vision_mask: torch.Tensor,
        language_tokens: torch.Tensor,
        language_mask: torch.Tensor,
        ego_pose: torch.Tensor,
        ego_state: torch.Tensor,
    ) -> FusionOutput:
        batch_size = vision_tokens.shape[0]
        if language_tokens.shape[0] != batch_size:
            raise ValueError("Vision and language modalities must share the same batch size")
        if ego_pose.shape != (batch_size, 3) or ego_state.shape != (batch_size, 3):
            raise ValueError("ego_pose and ego_state must both have shape [B, 3]")

        vision_dtype = next(self.vision_projection.parameters()).dtype
        language_dtype = next(self.language_projection.parameters()).dtype
        vision = self.vision_projection(vision_tokens.to(dtype=vision_dtype))
        language = self.language_projection(language_tokens.to(dtype=language_dtype))
        vision = vision + self.modality_embedding[0].to(dtype=vision.dtype)
        language = language + self.modality_embedding[1].to(dtype=language.dtype)

        normalized_pose = normalize_ego_pose(ego_pose, self.config.position_scale_meters)
        position_dtype = next(self.position_projection.parameters()).dtype
        motion_dtype = next(self.motion_projection.parameters()).dtype
        position = self.position_projection(normalized_pose.to(dtype=position_dtype)).unsqueeze(1)
        motion = self.motion_projection(ego_state.to(dtype=motion_dtype)).unsqueeze(1)
        position = position + self.modality_embedding[2].to(dtype=position.dtype)
        motion = motion + self.modality_embedding[3].to(dtype=motion.dtype)

        memory = torch.cat([vision, language, position, motion], dim=1)
        state_mask = torch.ones((batch_size, 2), dtype=torch.bool, device=memory.device)
        memory_mask = torch.cat([vision_mask.bool(), language_mask.bool(), state_mask], dim=1)

        latents = self.latent_queries.expand(batch_size, -1, -1)
        for block in self.blocks:
            latents = block(latents, memory, memory_mask)
        latents = self.final_norm(latents)
        pooling_weights = torch.softmax(self.pool_attention(latents), dim=1)
        pooled = torch.sum(pooling_weights * latents, dim=1)
        return FusionOutput(latents=latents, pooled=pooled, memory_mask=memory_mask)

