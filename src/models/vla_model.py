"""
Vision-Language-Action (VLA) model for surgical robot imitation learning.

Implements a Transformer-based policy conditioned on both visual observations
and natural language task instructions (e.g., "perform figure-eight suture").

Architecture:
    1. ViT visual encoder extracts patch-level feature tokens from RGB frames.
    2. CLIP text encoder maps language instructions to token embeddings.
    3. Cross-attention Transformer backbone fuses vision and language tokens.
    4. Action prediction head outputs action chunks from [ACT] tokens.

This architecture reflects Intuitive Surgical's research agenda for their
da Vinci 5 platform and aligns with published VLA models including
OpenVLA (Kim et al., 2024) and RT-2 (Brohan et al., 2023).

References:
- Kim et al., "OpenVLA: An Open-Source Vision-Language-Action Model."
  https://arxiv.org/abs/2406.09246
- Brohan et al., "RT-2: Vision-Language-Action Models Transfer Web Knowledge
  to Robotic Control." https://arxiv.org/abs/2307.15818
- Shridhar et al., "PERACT: Perceiver-Actor, A Multi-Task Transformer for
  Robotic Manipulation." CoRL 2022.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Vision Encoder (ViT)
# ---------------------------------------------------------------------------


class PatchEmbedding(nn.Module):
    """2D image → flattened patch token embeddings.

    Args:
        img_size: Input image size (assumed square).
        patch_size: Patch size (assumed square).
        in_channels: Number of input image channels.
        embed_dim: Dimensionality of patch embeddings.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        assert img_size % patch_size == 0, "Image size must be divisible by patch size."
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Images of shape (B, C, H, W).

        Returns:
            Patch tokens of shape (B, num_patches, embed_dim).
        """
        x = self.proj(x)               # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class ViTEncoder(nn.Module):
    """Vision Transformer encoder for surgical image observations.

    Args:
        img_size: Input image height/width (square images assumed).
        patch_size: Patch size for tokenisation.
        in_channels: Number of image channels.
        embed_dim: Transformer embedding dimension.
        depth: Number of Transformer encoder layers.
        num_heads: Number of attention heads.
        mlp_ratio: FFN hidden dim as multiple of embed_dim.
        dropout: Dropout probability.
        n_obs_history: Number of historical frames to encode.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        n_obs_history: int = 1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_obs_history = n_obs_history

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # CLS token + positional embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 1 + num_patches, embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN for training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode images into CLS token and patch token sequences.

        Args:
            x: Images of shape (B, T, C, H, W) where T = n_obs_history.

        Returns:
            Tuple of:
                cls_tokens: (B * T, embed_dim) — global image representations.
                patch_tokens: (B * T, num_patches, embed_dim) — spatial features.
        """
        b, t, c, h, w = x.shape
        x_flat = x.view(b * t, c, h, w)

        patches = self.patch_embed(x_flat)            # (B*T, num_patches, D)
        cls = self.cls_token.expand(b * t, -1, -1)   # (B*T, 1, D)
        tokens = torch.cat([cls, patches], dim=1)     # (B*T, 1+num_patches, D)
        tokens = tokens + self.pos_embed

        encoded = self.transformer(tokens)            # (B*T, 1+num_patches, D)
        encoded = self.norm(encoded)

        cls_tokens = encoded[:, 0]                    # (B*T, D)
        patch_tokens = encoded[:, 1:]                 # (B*T, num_patches, D)
        return cls_tokens, patch_tokens


# ---------------------------------------------------------------------------
# Language Encoder (CLIP-style text encoder)
# ---------------------------------------------------------------------------


class CLIPTextEncoder(nn.Module):
    """Simplified CLIP-style text encoder using a Transformer over byte-pair tokens.

    In production, replace with a frozen CLIP text encoder loaded from
    ``openai/clip-vit-base-patch32`` via HuggingFace Transformers:

    .. code-block:: python

        from transformers import CLIPTextModel, CLIPTokenizer
        tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        text_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")

    Args:
        vocab_size: Vocabulary size for the tokeniser.
        max_seq_len: Maximum token sequence length.
        embed_dim: Token embedding dimension.
        text_feat_dim: Output feature dimension (projected from embed_dim).
        depth: Transformer depth.
        num_heads: Attention heads.
    """

    def __init__(
        self,
        vocab_size: int = 49408,  # CLIP vocab size
        max_seq_len: int = 77,
        embed_dim: int = 512,
        text_feat_dim: int = 512,
        depth: int = 12,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.projection = nn.Linear(embed_dim, text_feat_dim)

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode text tokens.

        Args:
            token_ids: Token IDs of shape (B, seq_len).
            attention_mask: Boolean mask of shape (B, seq_len). True = valid token.

        Returns:
            Tuple of:
                pooled: (B, text_feat_dim) — [EOS] token representation.
                token_feats: (B, seq_len, text_feat_dim) — per-token features.
        """
        x = self.token_embed(token_ids)     # (B, seq_len, embed_dim)
        x = x + self.pos_embed[:, :x.size(1)]

        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = ~attention_mask.bool()  # True = pad (ignore)

        x = self.transformer(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x)

        # Pool at [EOS] token (last non-padding token)
        if attention_mask is not None:
            eos_idx = attention_mask.sum(dim=-1) - 1  # (B,)
        else:
            eos_idx = torch.full((x.size(0),), x.size(1) - 1, device=x.device)
        pooled = x[torch.arange(x.size(0), device=x.device), eos_idx]  # (B, embed_dim)

        token_feats = self.projection(x)     # (B, seq_len, text_feat_dim)
        pooled = self.projection(pooled)     # (B, text_feat_dim)
        return pooled, token_feats


# ---------------------------------------------------------------------------
# VLA Fusion Transformer Backbone
# ---------------------------------------------------------------------------


class VisionLanguageEncoder(nn.Module):
    """Cross-modal fusion encoder integrating visual and language features.

    Applies interleaved self-attention and cross-attention layers to fuse
    image patch tokens with language token embeddings.

    Args:
        vis_dim: Visual token feature dimension.
        lang_dim: Language token feature dimension.
        fused_dim: Output feature dimension after projection.
        depth: Number of cross-attention + self-attention block pairs.
        num_heads: Attention heads.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        vis_dim: int = 768,
        lang_dim: int = 512,
        fused_dim: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # Project vision and language to a shared dimension
        self.vis_proj = nn.Linear(vis_dim, fused_dim)
        self.lang_proj = nn.Linear(lang_dim, fused_dim)

        # Interleaved cross-attention + self-attention
        self.cross_attn_blocks = nn.ModuleList([
            nn.MultiheadAttention(fused_dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(depth)
        ])
        self.self_attn_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=fused_dim,
                nhead=num_heads,
                dim_feedforward=fused_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(depth)
        ])
        self.cross_norms = nn.ModuleList([nn.LayerNorm(fused_dim) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(fused_dim)

    def forward(
        self,
        vis_tokens: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fuse visual and language token sequences.

        Args:
            vis_tokens: Visual tokens of shape (B, N_vis, vis_dim).
            lang_tokens: Language tokens of shape (B, N_lang, lang_dim).
            lang_mask: Padding mask for language tokens (B, N_lang).

        Returns:
            Fused visual tokens of shape (B, N_vis, fused_dim).
        """
        vis = self.vis_proj(vis_tokens)   # (B, N_vis, D)
        lang = self.lang_proj(lang_tokens)  # (B, N_lang, D)

        key_padding_mask = None
        if lang_mask is not None:
            key_padding_mask = ~lang_mask.bool()

        for cross_attn, self_attn, norm in zip(
            self.cross_attn_blocks, self.self_attn_blocks, self.cross_norms
        ):
            # Cross-attend visual tokens → language context
            attn_out, _ = cross_attn(
                query=vis,
                key=lang,
                value=lang,
                key_padding_mask=key_padding_mask,
            )
            vis = norm(vis + attn_out)
            # Self-attend over updated visual tokens
            vis = self_attn(vis)

        return self.final_norm(vis)


# ---------------------------------------------------------------------------
# VLA Action Head
# ---------------------------------------------------------------------------


class ActionHead(nn.Module):
    """Transformer decoder action head.

    Learns a set of learnable action query tokens that attend to fused
    visual-language features to produce action chunk predictions.

    Args:
        fused_dim: Input feature dimension.
        action_dim: Action space dimensionality.
        action_chunk_size: Number of future actions to predict.
        num_heads: Attention heads.
        num_decoder_layers: Depth of the cross-attention decoder.
    """

    def __init__(
        self,
        fused_dim: int = 512,
        action_dim: int = 16,
        action_chunk_size: int = 16,
        num_heads: int = 8,
        num_decoder_layers: int = 4,
    ) -> None:
        super().__init__()
        self.action_chunk_size = action_chunk_size
        self.action_dim = action_dim

        # Learnable action query tokens
        self.action_queries = nn.Parameter(torch.zeros(1, action_chunk_size, fused_dim))
        nn.init.trunc_normal_(self.action_queries, std=0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=fused_dim,
            nhead=num_heads,
            dim_feedforward=fused_dim * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers
        )
        self.norm = nn.LayerNorm(fused_dim)
        self.output_proj = nn.Linear(fused_dim, action_dim)

    def forward(self, fused_features: torch.Tensor) -> torch.Tensor:
        """Predict action chunk from fused features.

        Args:
            fused_features: Shape (B, N_tokens, fused_dim).

        Returns:
            Action chunk of shape (B, action_chunk_size, action_dim).
        """
        b = fused_features.size(0)
        queries = self.action_queries.expand(b, -1, -1)  # (B, T_action, D)
        decoded = self.transformer_decoder(queries, fused_features)
        decoded = self.norm(decoded)
        return self.output_proj(decoded)  # (B, T_action, action_dim)


# ---------------------------------------------------------------------------
# Full VLA Model
# ---------------------------------------------------------------------------


class VLAModel(nn.Module):
    """Full Vision-Language-Action model for language-conditioned surgery.

    Combines ViT visual encoding, CLIP-style language encoding, cross-modal
    fusion, and a Transformer action decoder to produce action chunks from
    RGB observations and natural language task descriptions.

    Usage example::

        model = VLAModel()
        images = torch.randn(2, 2, 3, 224, 224)  # B=2, T=2 history frames
        token_ids = torch.randint(0, 49408, (2, 77))
        proprio = torch.randn(2, 14)
        actions = model(images, token_ids, proprio)
        # actions.shape == (2, 16, 16)  # (B, chunk_size, action_dim)

    Args:
        obs_dim: Proprioceptive observation dimension.
        action_dim: Action space dimension.
        action_chunk_size: Number of actions to predict per call.
        n_obs_history: Number of historical observation frames.
        img_size: Input image resolution (square).
        patch_size: ViT patch size.
        vis_embed_dim: ViT embedding dimension.
        vis_depth: ViT encoder depth.
        text_embed_dim: Text encoder embedding dim.
        text_feat_dim: Projected text feature dimension.
        fused_dim: Cross-modal fusion dimension.
        fusion_depth: Number of cross-attention fusion layers.
        pretrained_clip: Whether to load pretrained CLIP weights (requires
            ``transformers`` and ``openai/clip-vit-base-patch32``).
    """

    def __init__(
        self,
        obs_dim: int = 14,
        action_dim: int = 16,
        action_chunk_size: int = 16,
        n_obs_history: int = 2,
        img_size: int = 224,
        patch_size: int = 16,
        vis_embed_dim: int = 768,
        vis_depth: int = 12,
        text_embed_dim: int = 512,
        text_feat_dim: int = 512,
        fused_dim: int = 512,
        fusion_depth: int = 4,
        pretrained_clip: bool = False,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.action_chunk_size = action_chunk_size

        # Visual encoder
        self.visual_encoder = ViTEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=3,
            embed_dim=vis_embed_dim,
            depth=vis_depth,
            num_heads=12,
            n_obs_history=n_obs_history,
        )

        # Language encoder
        if pretrained_clip:
            self._load_clip_text_encoder()
        else:
            self.text_encoder = CLIPTextEncoder(
                embed_dim=text_embed_dim,
                text_feat_dim=text_feat_dim,
            )

        # Proprioception embedding
        self.proprio_embed = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, vis_embed_dim),  # project to vis_embed_dim for joint attention
        )

        # Cross-modal fusion
        self.fusion = VisionLanguageEncoder(
            vis_dim=vis_embed_dim,
            lang_dim=text_feat_dim,
            fused_dim=fused_dim,
            depth=fusion_depth,
        )

        # Action head
        self.action_head = ActionHead(
            fused_dim=fused_dim,
            action_dim=action_dim,
            action_chunk_size=action_chunk_size,
        )

    def _load_clip_text_encoder(self) -> None:
        """Attempt to load pretrained CLIP text encoder from HuggingFace."""
        try:
            from transformers import CLIPTextModel
            self.text_encoder = CLIPTextModel.from_pretrained(
                "openai/clip-vit-base-patch32"
            )
            self._using_hf_clip = True
        except ImportError:
            import warnings
            warnings.warn(
                "transformers not installed. Falling back to random text encoder. "
                "Install with: pip install transformers"
            )
            self.text_encoder = CLIPTextEncoder()
            self._using_hf_clip = False

    def forward(
        self,
        images: torch.Tensor,
        token_ids: torch.Tensor,
        proprioception: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full forward pass.

        Args:
            images: RGB frames of shape (B, T, C, H, W).
            token_ids: Language token IDs of shape (B, seq_len).
            proprioception: Joint state of shape (B, obs_dim).
            attention_mask: Language attention mask of shape (B, seq_len).

        Returns:
            Predicted action chunk of shape (B, action_chunk_size, action_dim).
        """
        b, t, c, h, w = images.shape

        # Encode images
        cls_tokens, patch_tokens = self.visual_encoder(images)  # (B*T, D), (B*T, N_p, D)

        # Aggregate across history: mean pool time dimension
        n_patches = patch_tokens.size(1)
        patch_tokens = patch_tokens.view(b, t, n_patches, -1).mean(dim=1)  # (B, N_p, D)

        # Encode language
        if hasattr(self, "_using_hf_clip") and self._using_hf_clip:
            text_out = self.text_encoder(token_ids, attention_mask=attention_mask)
            lang_feats = text_out.last_hidden_state    # (B, seq_len, text_dim)
        else:
            _, lang_feats = self.text_encoder(token_ids, attention_mask)

        # Embed proprioception and prepend as a visual token
        proprio_token = self.proprio_embed(proprioception).unsqueeze(1)  # (B, 1, vis_dim)
        visual_tokens = torch.cat([proprio_token, patch_tokens], dim=1)  # (B, 1+N_p, vis_dim)

        # Fuse vision + language
        fused = self.fusion(visual_tokens, lang_feats, lang_mask=attention_mask)  # (B, 1+N_p, fused)

        # Predict actions
        return self.action_head(fused)  # (B, chunk_size, action_dim)

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        token_ids: torch.Tensor,
        proprioception: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Inference wrapper with eval mode and no gradients.

        Returns:
            Action chunk of shape (B, chunk_size, action_dim) on CPU.
        """
        self.eval()
        return self(images, token_ids, proprioception, attention_mask).cpu()
