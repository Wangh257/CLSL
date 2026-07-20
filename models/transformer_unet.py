"""SegFormer-style Transformer U-Net for structured-light learning.

This file keeps two practical entry points:
1. TransformerUNet / MyTransformerUNet_End2End:
   hierarchical Transformer encoder + U-Net-like decoder for dense sin/cos
   component prediction.
2. MyTransformer_Light_Singel_Encoder:
   three-modality encoder wrapper that outputs normalized 128-D features for
   the memory-bank contrastive losses in NCE_Average.py.
"""

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class Normalize(nn.Module):
    def __init__(self, power: int = 2, eps: float = 1e-12):
        super(Normalize, self).__init__()
        self.power = power
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(self.power).sum(1, keepdim=True).pow(1.0 / self.power)
        return x.div(norm.clamp_min(self.eps))


class ConvBNAct(nn.Module):
    """Convolution + BN + GELU for overlapping patch embedding/downsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super(ConvBNAct, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape,
            dtype=x.dtype,
            device=x.device,
        )
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, mid_channels: int = None):
        super(DoubleConv, self).__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            ConvBNAct(in_channels, mid_channels),
            ConvBNAct(mid_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super(ResidualConvBlock, self).__init__()
        self.conv1 = ConvBNAct(in_channels, out_channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return self.act(x + identity)


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AttentionGate(nn.Module):
    def __init__(
        self,
        skip_channels: int,
        gate_channels: int,
        inter_channels: int = None,
    ):
        super(AttentionGate, self).__init__()
        if inter_channels is None:
            inter_channels = max(skip_channels // 2, 16)
        self.skip_proj = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.gate_proj = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = F.interpolate(
                gate,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        attn = self.psi(self.skip_proj(skip) + self.gate_proj(gate))
        return skip * attn


class DecoderBlock(nn.Module):
    """U-Net decoder block with skip connection and robust shape alignment."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        bilinear: bool = False,
        use_attention_gate: bool = True,
        use_residual: bool = True,
    ):
        super(DecoderBlock, self).__init__()
        self.bilinear = bilinear

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            up_channels = in_channels
            conv_in_channels = in_channels + skip_channels
        else:
            self.up = nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=2,
                stride=2,
            )
            up_channels = out_channels
            conv_in_channels = up_channels + skip_channels

        self.attention_gate = (
            AttentionGate(skip_channels, up_channels)
            if use_attention_gate
            else None
        )
        if use_residual:
            self.conv = ResidualConvBlock(conv_in_channels, out_channels)
        else:
            self.conv = DoubleConv(conv_in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        if self.attention_gate is not None:
            skip = self.attention_gate(skip, x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class SpatialReductionAttention(nn.Module):
    """PVT/MiT-style attention: full-resolution Q, spatially reduced K/V."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        sr_ratio: int = 1,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super(SpatialReductionAttention, self).__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads.")
        if sr_ratio < 1:
            raise ValueError("sr_ratio must be >= 1.")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.sr_ratio = sr_ratio

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)

        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
        else:
            self.sr = None
            self.norm = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape

        q = self.q(x)
        q = q.reshape(b, n, self.num_heads, self.head_dim)
        q = q.permute(0, 2, 1, 3)

        if self.sr is not None:
            x_2d = x.transpose(1, 2).contiguous().view(b, c, h, w)
            pad_h = max(self.sr_ratio - h, 0)
            pad_w = max(self.sr_ratio - w, 0)
            if pad_h > 0 or pad_w > 0:
                x_2d = F.pad(x_2d, (0, pad_w, 0, pad_h))
            x_2d = self.sr(x_2d)
            kv_input = x_2d.flatten(2).transpose(1, 2).contiguous()
            kv_input = self.norm(kv_input)
        else:
            kv_input = x

        kv = self.kv(kv_input)
        kv = kv.reshape(b, -1, 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = attn @ v
        out = out.transpose(1, 2).contiguous().reshape(b, n, c)
        out = self.proj(out)
        return self.proj_drop(out)


class MixFFN(nn.Module):
    """SegFormer Mix-FFN with depthwise convolution for local spatial bias."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super(MixFFN, self).__init__()
        hidden_dim = int(dim * mlp_ratio)

        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dwconv = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
            groups=hidden_dim,
        )
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, _ = x.shape

        x = self.fc1(x)
        hidden_dim = x.shape[-1]
        x = x.transpose(1, 2).contiguous().view(b, hidden_dim, h, w)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()

        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class TransformerBlock2D(nn.Module):
    """Transformer block whose input and output are both [B, C, H, W]."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        sr_ratio: int = 1,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        layer_scale_init_value: float = 1e-6,
    ):
        super(TransformerBlock2D, self).__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SpatialReductionAttention(
            dim=dim,
            num_heads=num_heads,
            sr_ratio=sr_ratio,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = MixFFN(dim=dim, mlp_ratio=mlp_ratio, drop=drop)
        self.drop_path1 = DropPath(drop_path)
        self.drop_path2 = DropPath(drop_path)
        if layer_scale_init_value > 0:
            self.gamma1 = nn.Parameter(layer_scale_init_value * torch.ones(dim))
            self.gamma2 = nn.Parameter(layer_scale_init_value * torch.ones(dim))
        else:
            self.gamma1 = None
            self.gamma2 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()

        attn_out = self.attn(self.norm1(tokens), h, w)
        if self.gamma1 is not None:
            attn_out = attn_out * self.gamma1
        tokens = tokens + self.drop_path1(attn_out)

        ffn_out = self.ffn(self.norm2(tokens), h, w)
        if self.gamma2 is not None:
            ffn_out = ffn_out * self.gamma2
        tokens = tokens + self.drop_path2(ffn_out)

        return tokens.transpose(1, 2).contiguous().view(b, c, h, w)


class TransformerStage(nn.Module):
    """Overlapping patch embedding followed by SegFormer-style blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 2,
        depth: int = 1,
        num_heads: int = 8,
        sr_ratio: int = 2,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path_rates: Sequence[float] = None,
        layer_scale_init_value: float = 1e-6,
    ):
        super(TransformerStage, self).__init__()
        self.patch_embed = ConvBNAct(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
        )
        if drop_path_rates is None:
            drop_path_rates = [0.0] * depth
        if len(drop_path_rates) != depth:
            raise ValueError("drop_path_rates length must equal depth.")
        self.blocks = nn.Sequential(
            *[
                TransformerBlock2D(
                    dim=out_channels,
                    num_heads=num_heads,
                    sr_ratio=sr_ratio,
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path_rates[i],
                    layer_scale_init_value=layer_scale_init_value,
                )
                for i in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        return self.blocks(x)


def _check_stage_args(
    depths: Sequence[int],
    num_heads: Sequence[int],
    sr_ratios: Sequence[int],
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    if len(depths) != 3:
        raise ValueError("depths must contain three Transformer stage depths.")
    if len(num_heads) != 3:
        raise ValueError("num_heads must contain three Transformer stage head counts.")
    if len(sr_ratios) != 3:
        raise ValueError("sr_ratios must contain three spatial reduction ratios.")
    return tuple(depths), tuple(num_heads), tuple(sr_ratios)


class HierarchicalTransformerEncoder(nn.Module):
    """SegFormer-style hierarchical encoder.

    forward_features(x) returns five multi-scale maps:
    x1=[B, C, H, W], x2=[B, 2C, H/2, W/2], ..., x5=[B, 16C, H/16, W/16].

    forward(x) returns the globally pooled x5 vector for contrastive heads.
    """

    def __init__(
        self,
        n_channels: int = 4,
        base_channels: int = 64,
        depths: Sequence[int] = (2, 2, 2),
        num_heads: Sequence[int] = (4, 8, 8),
        sr_ratios: Sequence[int] = (4, 2, 1),
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path_rate: float = 0.1,
        layer_scale_init_value: float = 1e-6,
    ):
        super(HierarchicalTransformerEncoder, self).__init__()
        depths, num_heads, sr_ratios = _check_stage_args(
            depths,
            num_heads,
            sr_ratios,
        )

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.feature_channels = (c1, c2, c3, c4, c5)
        self.out_channels = c5

        self.stem = DoubleConv(n_channels, c1)
        self.down1 = ConvBNAct(c1, c2, kernel_size=3, stride=2, padding=1)

        total_depth = sum(depths)
        drop_path_rates = torch.linspace(0, drop_path_rate, total_depth).tolist()
        dpr_start = 0

        self.stage2 = TransformerStage(
            in_channels=c2,
            out_channels=c3,
            stride=2,
            depth=depths[0],
            num_heads=num_heads[0],
            sr_ratio=sr_ratios[0],
            mlp_ratio=mlp_ratio,
            drop=drop,
            attn_drop=attn_drop,
            drop_path_rates=drop_path_rates[dpr_start : dpr_start + depths[0]],
            layer_scale_init_value=layer_scale_init_value,
        )
        dpr_start += depths[0]
        self.stage3 = TransformerStage(
            in_channels=c3,
            out_channels=c4,
            stride=2,
            depth=depths[1],
            num_heads=num_heads[1],
            sr_ratio=sr_ratios[1],
            mlp_ratio=mlp_ratio,
            drop=drop,
            attn_drop=attn_drop,
            drop_path_rates=drop_path_rates[dpr_start : dpr_start + depths[1]],
            layer_scale_init_value=layer_scale_init_value,
        )
        dpr_start += depths[1]
        self.stage4 = TransformerStage(
            in_channels=c4,
            out_channels=c5,
            stride=2,
            depth=depths[2],
            num_heads=num_heads[2],
            sr_ratio=sr_ratios[2],
            mlp_ratio=mlp_ratio,
            drop=drop,
            attn_drop=attn_drop,
            drop_path_rates=drop_path_rates[dpr_start : dpr_start + depths[2]],
            layer_scale_init_value=layer_scale_init_value,
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def forward_features(self, x: torch.Tensor):
        x1 = self.stem(x)
        x2 = self.down1(x1)
        x3 = self.stage2(x2)
        x4 = self.stage3(x3)
        x5 = self.stage4(x4)
        return x1, x2, x3, x4, x5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, _, x5 = self.forward_features(x)
        x = self.avgpool(x5)
        return torch.flatten(x, 1)


class TransformerUNetDecoder(nn.Module):
    def __init__(
        self,
        feature_channels: Sequence[int],
        out_channels: int,
        bilinear: bool = False,
        use_attention_gates: bool = True,
        use_residual_decoder: bool = True,
    ):
        super(TransformerUNetDecoder, self).__init__()
        c1, c2, c3, c4, c5 = feature_channels
        self.up1 = DecoderBlock(
            c5,
            c4,
            c4,
            bilinear=bilinear,
            use_attention_gate=use_attention_gates,
            use_residual=use_residual_decoder,
        )
        self.up2 = DecoderBlock(
            c4,
            c3,
            c3,
            bilinear=bilinear,
            use_attention_gate=use_attention_gates,
            use_residual=use_residual_decoder,
        )
        self.up3 = DecoderBlock(
            c3,
            c2,
            c2,
            bilinear=bilinear,
            use_attention_gate=use_attention_gates,
            use_residual=use_residual_decoder,
        )
        self.up4 = DecoderBlock(
            c2,
            c1,
            c1,
            bilinear=bilinear,
            use_attention_gate=use_attention_gates,
            use_residual=use_residual_decoder,
        )
        self.outc = OutConv(c1, out_channels)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        x3: torch.Tensor,
        x4: torch.Tensor,
        x5: torch.Tensor,
    ) -> torch.Tensor:
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


class ContrastiveProjectionHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        feature_dim: int = 128,
        hidden_dim: int = None,
    ):
        super(ContrastiveProjectionHead, self).__init__()
        if hidden_dim is None:
            hidden_dim = in_channels
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
            Normalize(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
        return self.proj(x)


class SinCosPairNormalize(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super(SinCosPairNormalize, self).__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) % 2 != 0:
            raise ValueError("Sin/cos pair normalization requires an even channel count.")
        b, c, h, w = x.shape
        x = x.view(b, c // 2, 2, h, w)
        norm = x.pow(2).sum(dim=2, keepdim=True).sqrt().clamp_min(self.eps)
        x = x / norm
        return x.view(b, c, h, w)


class TransformerUNet(nn.Module):
    """End-to-end SegFormer encoder + U-Net decoder.

    Set n_classes=2 when predicting one sin/cos pair. The default n_classes=8
    follows the code style you pasted.
    """

    def __init__(
        self,
        n_channels: int = 4,
        n_classes: int = 8,
        base_channels: int = 64,
        depths: Sequence[int] = (2, 2, 2),
        num_heads: Sequence[int] = (4, 8, 8),
        sr_ratios: Sequence[int] = (4, 2, 1),
        mlp_ratio: float = 4.0,
        contrastive_dim: int = 128,
        bilinear: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path_rate: float = 0.1,
        layer_scale_init_value: float = 1e-6,
        use_attention_gates: bool = True,
        use_residual_decoder: bool = True,
        normalize_sincos_output: bool = False,
    ):
        super(TransformerUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.normalize_sincos_output = normalize_sincos_output

        self.encoder = HierarchicalTransformerEncoder(
            n_channels=n_channels,
            base_channels=base_channels,
            depths=depths,
            num_heads=num_heads,
            sr_ratios=sr_ratios,
            mlp_ratio=mlp_ratio,
            drop=drop,
            attn_drop=attn_drop,
            drop_path_rate=drop_path_rate,
            layer_scale_init_value=layer_scale_init_value,
        )
        self.decoder = TransformerUNetDecoder(
            self.encoder.feature_channels,
            n_classes,
            bilinear=bilinear,
            use_attention_gates=use_attention_gates,
            use_residual_decoder=use_residual_decoder,
        )
        self.head = ContrastiveProjectionHead(
            self.encoder.out_channels,
            feature_dim=contrastive_dim,
        )
        self.output_norm = (
            SinCosPairNormalize()
            if normalize_sincos_output
            else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        return_contrastive: bool = False,
    ):
        features = self.encoder.forward_features(x)
        logits = self.decoder(*features)
        logits = self.output_norm(logits)

        outputs = [logits]
        if return_features:
            outputs.append(features)
        if return_contrastive:
            outputs.append(self.head(features[-1]))

        if len(outputs) == 1:
            return logits
        return tuple(outputs)

    def forward_features(self, x: torch.Tensor):
        return self.encoder.forward_features(x)

    def forward_contrastive(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


class MyTransformer_Light_Singel_Encoder(nn.Module):
    """Stage-1 three-modality encoder compatible with NCE_Average.py."""

    def __init__(
        self,
        name: str = "segformer_transformer",
        mlp=True,
        n_channels: int = 4,
        feature_dim: int = 128,
        base_channels: int = 64,
        depths: Sequence[int] = (2, 2, 2),
        num_heads: Sequence[int] = (4, 8, 8),
        sr_ratios: Sequence[int] = (4, 2, 1),
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path_rate: float = 0.1,
        layer_scale_init_value: float = 1e-6,
    ):
        super(MyTransformer_Light_Singel_Encoder, self).__init__()
        self.name = name
        self.mlp = mlp
        self.encoder = HierarchicalTransformerEncoder(
            n_channels=n_channels,
            base_channels=base_channels,
            depths=depths,
            num_heads=num_heads,
            sr_ratios=sr_ratios,
            mlp_ratio=mlp_ratio,
            drop=drop,
            attn_drop=attn_drop,
            drop_path_rate=drop_path_rate,
            layer_scale_init_value=layer_scale_init_value,
        )

        if self.mlp:
            dim_mlp = self.encoder.out_channels
            self.fc_f = ContrastiveProjectionHead(dim_mlp, feature_dim)
            self.fc_fenzi = ContrastiveProjectionHead(dim_mlp, feature_dim)
            self.fc_fenmu = ContrastiveProjectionHead(dim_mlp, feature_dim)

    def forward(
        self,
        x_f: torch.Tensor,
        x_fenzi: torch.Tensor,
        x_fenmu: torch.Tensor,
    ):
        fea_f = self.encoder(x_f)
        fea_fenzi = self.encoder(x_fenzi)
        fea_fenmu = self.encoder(x_fenmu)

        if self.mlp:
            fea_f = self.fc_f(fea_f)
            fea_fenzi = self.fc_fenzi(fea_fenzi)
            fea_fenmu = self.fc_fenmu(fea_fenmu)

        return fea_f, fea_fenzi, fea_fenmu


MyTransformerUNet_End2End = TransformerUNet
SegFormerUNet = TransformerUNet
MyTransformer_Light_Single_Encoder = MyTransformer_Light_Singel_Encoder
TransformerMultiModalContrastiveEncoder = MyTransformer_Light_Singel_Encoder


if __name__ == "__main__":
    model = TransformerUNet(n_channels=4, n_classes=8)
    x = torch.randn(2, 4, 128, 128)
    logits, features, contrastive = model(
        x,
        return_features=True,
        return_contrastive=True,
    )
    print(logits.shape)
    print([f.shape for f in features])
    print(contrastive.shape)
