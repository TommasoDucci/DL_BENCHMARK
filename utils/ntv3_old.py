"""
Nucleotide Transformer v3 (NTv3) — 100M parameter PyTorch implementation.

Transcribed from the official JAX/Flax source in:
  nucleotide_transformer_v3/layers.py
  nucleotide_transformer_v3/model.py

Module names and hierarchy match the official PyTorch repr exactly so that
pretrained weights can be loaded with load_state_dict().

Forward flow (U-Net):
  Input tokens (B, L)
    → embed_layer         Embedding(11, 16)
    → stem                Conv1d(16→768, k=15) + GELU
    → conv_tower:
        for each of 7 ConvTowerBlocks:
            save x as skip (BEFORE the block)          ← key detail
            x = ConvTowerBlock(x)                      # conv+res_conv+pool
    → transformer_blocks  6 × SelfAttentionBlock
    → deconv_tower:
        for each of 7 DeconvTowerBlocks (in order):
            x = DeconvTowerBlock(x)                    # upsample + res
            x = x + skip[reversed]                     ← add skip AFTER block
    → lm_head             GELU → Linear(768→11)        ← GELU before linear
    → logits (B, L, 11)
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class NTv3Config:
    # 100M defaults
    vocab_size:       int = 11
    token_embed_dim:  int = 16
    embed_dim:        int = 768    # conv_init_embed_dim = embed_dim for 100M
    ffn_dim:          int = 3072   # fc1 projects to 2×ffn_dim (SwiGLU)
    n_heads:          int = 12
    head_dim:         int = 64     # 12 × 64 = 768
    n_layers:         int = 6
    n_downsamples:    int = 7
    rope_base:        int = 10_000
    pad_token_id:     int = 0

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    @property
    def compression(self) -> int:
        return 2 ** self.n_downsamples


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------

class LayerNormFP32(nn.LayerNorm):
    """LayerNorm that upcasts to float32 for numerical stability."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).to(x.dtype)


class ConvBlock(nn.Module):
    """
    Pre-norm convolutional block (no internal residual):
        LayerNorm(x) → Conv1d(k) → GELU
    Shape: (B, L, C) → (B, L, C)
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.conv       = nn.Conv1d(in_channels, out_channels, kernel_size, padding="same")
        self.layer_norm = LayerNormFP32(in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        x = x.transpose(1, 2)          # (B, C, L) for Conv1d
        x = F.gelu(self.conv(x))
        return x.transpose(1, 2)       # (B, L, C)


# ---------------------------------------------------------------------------
# Encoder (conv tower)
# ---------------------------------------------------------------------------

class ResidualConvBlock(nn.Module):
    """x + ConvBlock(k=1)(x)"""
    def __init__(self, dim: int):
        super().__init__()
        self.conv_block = ConvBlock(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class ConvTowerBlock(nn.Module):
    """
    One encoder stage:
        x → ConvBlock(k=5) → ResidualConvBlock(k=1) → AvgPool1d(2)

    Note: the skip connection is saved by Core BEFORE this block is called.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.conv     = ConvBlock(dim, dim, kernel_size=5)
        self.res_conv = ResidualConvBlock(dim)
        self.avg_pool = nn.AvgPool1d(kernel_size=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.res_conv(x)
        x = self.avg_pool(x.transpose(1, 2)).transpose(1, 2)
        return x


# ---------------------------------------------------------------------------
# Transformer (bottleneck)
# ---------------------------------------------------------------------------

class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE), split-half variant — no learnable params.

    Frequencies: 1 / (base ^ (2i / head_dim))  for i = 0 .. head_dim/2 - 1
    Rotation (split-half):
        first_part  = x1 * cos - x2 * sin
        second_part = x2 * cos + x1 * sin
    where x1 = x[..., :half], x2 = x[..., half:]
    """
    def __init__(self, head_dim: int = 64, base: int = 10_000):
        super().__init__()
        self.head_dim = head_dim
        self.base     = base

    def _tables(self, seq_len: int, device: torch.device):
        half  = self.head_dim // 2
        # frequencies: 1 / base^(2i/head_dim) = 1 / base^(i/half)
        freqs = 1.0 / (self.base ** (torch.arange(0, half, device=device).float() / half))
        pos   = torch.arange(seq_len, device=device).float()
        theta = torch.outer(pos, freqs)             # (L, half)
        return theta.cos(), theta.sin()

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        # q, k: (B, H, L, head_dim)
        L       = q.shape[2]
        cos, sin = self._tables(L, q.device)
        cos = cos.unsqueeze(0).unsqueeze(0)         # (1, 1, L, half)
        sin = sin.unsqueeze(0).unsqueeze(0)
        half = self.head_dim // 2

        def rotate(x):
            x1, x2 = x[..., :half], x[..., half:]
            return torch.cat([x1 * cos - x2 * sin,
                              x2 * cos + x1 * sin], dim=-1)

        return rotate(q), rotate(k)


class LinearProjectionHeInit(nn.Module):
    """Linear with He (Kaiming) normal initialisation — wraps a single Linear."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)
        nn.init.kaiming_normal_(self.linear.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with RoPE."""
    def __init__(self, embed_dim: int, n_heads: int, head_dim: int, rope_base: int):
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = head_dim
        self.scale    = math.sqrt(head_dim)

        self.query_head       = LinearProjectionHeInit(embed_dim, embed_dim)
        self.key_head         = LinearProjectionHeInit(embed_dim, embed_dim)
        self.value_head       = LinearProjectionHeInit(embed_dim, embed_dim)
        self.mha_output       = nn.Linear(embed_dim, embed_dim, bias=True)
        self.rotary_embedding = RotaryEmbedding(head_dim=head_dim, base=rope_base)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, _ = x.shape
        H, D    = self.n_heads, self.head_dim

        q = self.query_head(x).view(B, L, H, D).transpose(1, 2)   # (B,H,L,D)
        k = self.key_head(x).view(B, L, H, D).transpose(1, 2)
        v = self.value_head(x).view(B, L, H, D).transpose(1, 2)

        q, k = self.rotary_embedding(q, k)

        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale   # (B,H,L,L)
        if mask is not None:
            mask = mask.bool().unsqueeze(1).unsqueeze(2)  # (B, L) -> (B, 1, 1, L)
            attn = torch.where(mask, attn, torch.full_like(attn, -1e30))
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)                                 # (B,H,L,D)
        out = out.transpose(1, 2).reshape(B, L, H * D)
        return self.mha_output(out)


class SelfAttentionBlock(nn.Module):
    """
    Pre-norm transformer block with SwiGLU FFN:
        x = x + Attention(LayerNorm(x))
        x = x + SwiGLU_FFN(LayerNorm(x))

    SwiGLU: fc1 → 2×ffn_dim, split → SiLU(gate) * value → fc2 → embed_dim
    """
    def __init__(self, cfg: NTv3Config):
        super().__init__()
        self.self_attention_layer_norm = LayerNormFP32(cfg.embed_dim)
        self.final_layer_norm         = LayerNormFP32(cfg.embed_dim)
        self.sa_layer    = MultiHeadAttention(cfg.embed_dim, cfg.n_heads,
                                              cfg.head_dim, cfg.rope_base)
        self.fc1         = nn.Linear(cfg.embed_dim, 2 * cfg.ffn_dim, bias=False)
        self.fc2         = nn.Linear(cfg.ffn_dim,   cfg.embed_dim,   bias=False)
        self._ffn_activation_fn = nn.SiLU()

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # Attention
        x = x + self.sa_layer(self.self_attention_layer_norm(x), mask)
        # SwiGLU FFN
        h           = self.fc1(self.final_layer_norm(x))
        gate, value = h.chunk(2, dim=-1)
        x           = x + self.fc2(self._ffn_activation_fn(gate) * value)
        return x


# ---------------------------------------------------------------------------
# Decoder (deconv tower)
# ---------------------------------------------------------------------------

class UpsamplingDeconvBlock(nn.Module):
    """
    Deconvolution step used in the decoder:
        LayerNorm(x) → [optional repeat×2] → conv → GELU

    `upsample=True`  → main branch: repeat_interleave×2 then Conv1d(k=5)
    `upsample=False` → residual branch: ConvTranspose1d(k=1, stride=1), no repeat

    Shape:
        upsample=True:  (B, L, C) → (B, 2L, C)
        upsample=False: (B, L, C) → (B,  L, C)
    """
    def __init__(self, conv_layer: nn.Module, dim: int, upsample: bool = True):
        super().__init__()
        self.conv       = conv_layer
        self.layer_norm = LayerNormFP32(dim)
        self._upsample  = upsample          # not a registered module → invisible in repr

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        if self._upsample:
            x = x.repeat_interleave(2, dim=1)   # (B, 2L, C) — nearest-neighbour up
        x = x.transpose(1, 2)                   # (B, C, L)
        x = F.gelu(self.conv(x))
        return x.transpose(1, 2)               # (B, L or 2L, C)


class ResidualUpsamplingDeconvBlock(nn.Module):
    """
    Residual wrapper for the decoder (applied AFTER the main branch has upsampled):
        x + conv_block(x)
    where conv_block = UpsamplingDeconvBlock(ConvTranspose1d k=1, upsample=False)
    Shape: (B, L, C) → (B, L, C)  [L here is already the upsampled length]
    """
    def __init__(self, dim: int):
        super().__init__()
        self.conv_block = UpsamplingDeconvBlock(
            nn.ConvTranspose1d(dim, dim, kernel_size=1),
            dim,
            upsample=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class DeconvTowerBlock(nn.Module):
    """
    One decoder stage — SEQUENTIAL (not parallel):
        x = self.conv(x)      # UpsamplingDeconvBlock(k=5, upsample=True): L/2 → L
        x = self.res_conv(x)  # ResidualUpsamplingDeconvBlock(k=1): L → L

    The encoder skip connection is added by Core AFTER this block.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.conv     = UpsamplingDeconvBlock(
            nn.Conv1d(dim, dim, kernel_size=5, padding="same"),
            dim,
            upsample=True,
        )
        self.res_conv = ResidualUpsamplingDeconvBlock(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)        # L/2 → L
        x = self.res_conv(x)    # L   → L (residual refinement)
        return x


# ---------------------------------------------------------------------------
# Stem
# ---------------------------------------------------------------------------

class Stem(nn.Module):
    """Conv1d(k=15) + GELU — projects token embeddings into model dimension."""
    def __init__(self, token_embed_dim: int, embed_dim: int):
        super().__init__()
        self.conv = nn.Conv1d(token_embed_dim, embed_dim, kernel_size=15, padding="same")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = F.gelu(self.conv(x))
        return x.transpose(1, 2)


# ---------------------------------------------------------------------------
# Core (the full U-Net body)
# ---------------------------------------------------------------------------

class Core(nn.Module):
    def __init__(self, cfg: NTv3Config):
        super().__init__()
        self.embed_layer = nn.Embedding(cfg.vocab_size, cfg.token_embed_dim,
                                        padding_idx=cfg.pad_token_id)
        self.stem        = Stem(cfg.token_embed_dim, cfg.embed_dim)

        self.conv_tower_blocks = nn.ModuleList([
            ConvTowerBlock(cfg.embed_dim) for _ in range(cfg.n_downsamples)
        ])
        self.transformer_blocks = nn.ModuleList([
            SelfAttentionBlock(cfg) for _ in range(cfg.n_layers)
        ])
        self.deconv_tower_blocks = nn.ModuleList([
            DeconvTowerBlock(cfg.embed_dim) for _ in range(cfg.n_downsamples)
        ])

        self.lm_head = nn.ModuleDict({
            "hidden_layers": nn.ModuleList(),                           # empty (0 hidden layers)
            "head": nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=True),
        })

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 1. Embed + stem
        x = self.embed_layer(input_ids)     # (B, L, token_embed_dim)
        x = self.stem(x)                    # (B, L, embed_dim)

        # 2. Encoder: save skip BEFORE each block, then apply block
        skips: list[torch.Tensor] = []
        for block in self.conv_tower_blocks:
            skips.append(x)                 # skip = input to this stage
            x = block(x)                   # includes conv, res_conv, pool

        # 3. Transformer bottleneck
        # attention_mask has shape (B, L_orig); x is already downsampled to (B, L_bottleneck, C)
        if attention_mask is not None:
            mask_bottleneck = F.adaptive_max_pool1d(
                attention_mask.float().unsqueeze(1), x.shape[1]
            ).squeeze(1)  # (B, L_bottleneck)
        else:
            mask_bottleneck = None
        for block in self.transformer_blocks:
            x = block(x, mask_bottleneck)

        # 4. Decoder: upsample, then add skip (in reverse order)
        for block, skip in zip(self.deconv_tower_blocks, reversed(skips)):
            x = block(x)                   # L/2 → L (may be L-1 when L was odd)
            x = x + skip[:, :x.shape[1], :]   # trim skip to match upsampled length

        # 5. LM head: GELU → (hidden layers) → head linear
        x = F.gelu(x)
        for layer in self.lm_head["hidden_layers"]:
            x = F.gelu(layer(x))
        x = self.lm_head["head"](x)        # (B, L, vocab_size)
        return x


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class NTv3PreTrained(nn.Module):
    def __init__(self, cfg: NTv3Config | None = None):
        super().__init__()
        if cfg is None:
            cfg = NTv3Config()
        self.core = Core(cfg)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.core(input_ids, attention_mask)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_summary(self) -> dict[str, int]:
        groups = {
            "embed_layer":         0,
            "stem":                0,
            "conv_tower_blocks":   0,
            "transformer_blocks":  0,
            "deconv_tower_blocks": 0,
            "lm_head":             0,
        }
        for name, p in self.named_parameters():
            key = name.split(".")[1] if name.startswith("core.") else name
            if key in groups:
                groups[key] += p.numel()
        return groups


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cfg   = NTv3Config()
    model = NTv3PreTrained(cfg)

    total = model.count_parameters()
    print(f"Total parameters: {total:,}  ({total / 1e6:.2f}M)")
    print(f"Expected by paper: 106,460,000  (106.46M)\n")

    print("Parameter breakdown:")
    for group, count in model.parameter_summary().items():
        print(f"  {group:<25s}: {count:>12,}  ({count / 1e6:.3f}M)")

    print("\n--- repr ---")
    print(model)

    # Forward pass — L must be divisible by 2^7 = 128
    ids    = torch.randint(0, cfg.vocab_size, (2, 512))
    logits = model(ids)
    print(f"\nInput:  {ids.shape}")
    print(f"Output: {logits.shape}  (expected [2, 512, {cfg.vocab_size}])")
