import torch
import torch.nn as nn
import torch.nn.functional as F


class NormalizeCIFAR10(nn.Module):
    """Normalizes raw [0, 1] RGB inputs inside the model so CIFAR-10 and CIFAR-10-C always match."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class DropPath(nn.Module):
    """Per-sample stochastic depth (critical for 3B concatenated batches)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob).div_(keep_prob)
        return x * mask


# ---------------------------------------------------------------------------
# 1. CNN: Pre-Activation WideResNet-28-10 with SiLU (Swish)
# ---------------------------------------------------------------------------

class WideBasicBlock(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, stride: int, drop_rate: float = 0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.act1 = nn.SiLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, out_planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.act2 = nn.SiLU(inplace=True)
        self.dropout = nn.Dropout(p=drop_rate) if drop_rate > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_planes, out_planes, 3, stride=1, padding=1, bias=False)

        self.equal_in_out = (in_planes == out_planes) and (stride == 1)
        self.shortcut = (
            nn.Identity()
            if self.equal_in_out
            else nn.Conv2d(in_planes, out_planes, 1, stride=stride, padding=0, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(x))
        shortcut = x if self.equal_in_out else self.shortcut(out)
        out = self.conv1(out)
        out = self.conv2(self.dropout(self.act2(self.bn2(out))))
        return out + shortcut


class WideResNet(nn.Module):
    def __init__(self, depth: int = 28, widen_factor: int = 10, num_classes: int = 10, drop_rate: float = 0.0):
        super().__init__()
        assert (depth - 4) % 6 == 0, "Depth must be 6n + 4"
        n_blocks = (depth - 4) // 6
        channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]

        self.stem = nn.Conv2d(3, channels[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.stage1 = self._make_stage(channels[0], channels[1], n_blocks, stride=1, drop_rate=drop_rate)
        self.stage2 = self._make_stage(channels[1], channels[2], n_blocks, stride=2, drop_rate=drop_rate)
        self.stage3 = self._make_stage(channels[2], channels[3], n_blocks, stride=2, drop_rate=drop_rate)

        self.bn_out = nn.BatchNorm2d(channels[3])
        self.act_out = nn.SiLU(inplace=True)
        self.fc = nn.Linear(channels[3], num_classes)
        self._init_weights()

    def _make_stage(self, in_c, out_c, n_blocks, stride, drop_rate):
        layers = [WideBasicBlock(in_c, out_c, stride=stride, drop_rate=drop_rate)]
        for _ in range(1, n_blocks):
            layers.append(WideBasicBlock(out_c, out_c, stride=1, drop_rate=drop_rate))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        out = self.act_out(self.bn_out(out))
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


# ---------------------------------------------------------------------------
# 2. Pure Vision Transformer: ViT-Small with SPT + LSA (Lee et al., 2021)
# ---------------------------------------------------------------------------

class ShiftedPatchTokenizer(nn.Module):
    def __init__(self, img_size: int = 32, patch_size: int = 4, in_chans: int = 3, embed_dim: int = 384):
        super().__init__()
        self.shift = patch_size // 2
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans * 5, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        s = self.shift
        x_dr = F.pad(x, (s, 0, s, 0))[:, :, :h, :w]
        x_ul = F.pad(x, (0, s, 0, s))[:, :, s:, s:]
        x_ur = F.pad(x, (s, 0, 0, s))[:, :, s:, :w]
        x_dl = F.pad(x, (0, s, s, 0))[:, :, :h, s:]
        x_cat = torch.cat([x, x_dr, x_ul, x_ur, x_dl], dim=1)
        tokens = self.proj(x_cat).flatten(2).transpose(1, 2)
        return self.norm(tokens)


class LocalitySelfAttention(nn.Module):
    """Multi-head self-attention with learnable temperature and diagonal self-masking."""

    def __init__(self, dim: int, num_heads: int, num_tokens: int, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = nn.Parameter(torch.full((1, num_heads, 1, 1), head_dim ** -0.5))
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.register_buffer("diag_mask", torch.eye(num_tokens, dtype=torch.bool))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale.clamp(min=0.01)
        attn = attn.float().masked_fill(self.diag_mask, float("-inf")).softmax(dim=-1).to(v.dtype)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 2.0,
        drop_path: float = 0.1,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_lsa: bool = False,
        num_tokens: int = 65,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        if use_lsa:
            self.attn = LocalitySelfAttention(dim, num_heads, num_tokens, attn_drop, proj_drop)
        else:
            self.attn = StandardSelfAttention(dim, num_heads, attn_drop, proj_drop)
        self.drop_path1 = DropPath(drop_path)

        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(proj_drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(proj_drop),
        )
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class StandardSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class ViTSPTLSA(nn.Module):
    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        embed_dim: int = 384,
        depth: int = 7,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        drop_path_rate: float = 0.1,
        num_classes: int = 10,
    ):
        super().__init__()
        self.tokenizer = ShiftedPatchTokenizer(img_size, patch_size, 3, embed_dim)
        num_tokens = self.tokenizer.num_patches + 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(0.0)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop_path=dpr[i],
                proj_drop=0.0,
                use_lsa=True,
                num_tokens=num_tokens,
            )
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = self.pos_drop(torch.cat([cls, tokens], dim=1) + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x[:, 0]))


# ---------------------------------------------------------------------------
# 3. Hybrid CNN + Transformer: CCT-7/3x2 & CCT-7/3x1 (Hassani et al., 2021)
# ---------------------------------------------------------------------------

class ConvTokenizer(nn.Module):
    def __init__(self, n_conv_layers: int = 2, in_chans: int = 3, embed_dim: int = 256):
        super().__init__()
        if n_conv_layers == 1:
            chans = [in_chans, embed_dim]
        elif n_conv_layers == 2:
            chans = [in_chans, 64, embed_dim]
        else:
            raise ValueError("n_conv_layers must be 1 or 2")

        layers = []
        for i in range(n_conv_layers):
            layers.extend([
                nn.Conv2d(chans[i], chans[i + 1], kernel_size=3, stride=1, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            ])
        self.conv_layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_layers(x).flatten(2).transpose(1, 2)


class CCT(nn.Module):
    def __init__(
        self,
        n_conv_layers: int = 2,
        embed_dim: int = 256,
        depth: int = 7,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        drop_path_rate: float = 0.1,
        num_classes: int = 10,
    ):
        super().__init__()
        self.tokenizer = ConvTokenizer(n_conv_layers=n_conv_layers, embed_dim=embed_dim)
        seq_len = (32 // (2 ** n_conv_layers)) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, embed_dim))
        self.pos_drop = nn.Dropout(0.0)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop_path=dpr[i],
                proj_drop=0.0,
                use_lsa=False,
            )
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.seq_pool = nn.Linear(embed_dim, 1)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos_drop(self.tokenizer(x) + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        # Sequence Pooling (attention-weighted average across spatial tokens)
        weights = F.softmax(self.seq_pool(x).transpose(-1, -2), dim=-1)
        pooled = torch.matmul(weights, x).squeeze(1)
        return self.head(pooled)


# ---------------------------------------------------------------------------
# Unified Wrapper & Factory
# ---------------------------------------------------------------------------

class NormalizedClassifier(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.norm = NormalizeCIFAR10()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.norm(x))


def build_model(name: str, num_classes: int = 10) -> nn.Module:
    name = name.lower()
    if name == "wrn28_10":
        backbone = WideResNet(depth=28, widen_factor=10, num_classes=num_classes, drop_rate=0.0)
    elif name == "wrn28_4":
        backbone = WideResNet(depth=28, widen_factor=4, num_classes=num_classes, drop_rate=0.0)
    elif name == "wrn40_2":
        backbone = WideResNet(depth=40, widen_factor=2, num_classes=num_classes, drop_rate=0.0)
    elif name == "vit_spt_lsa":
        backbone = ViTSPTLSA(embed_dim=384, depth=7, num_heads=8, mlp_ratio=2.0, num_classes=num_classes)
    elif name == "cct7_3x2":
        backbone = CCT(n_conv_layers=2, embed_dim=256, depth=7, num_heads=4, mlp_ratio=2.0, num_classes=num_classes)
    elif name == "cct7_3x1":
        backbone = CCT(n_conv_layers=1, embed_dim=256, depth=7, num_heads=4, mlp_ratio=2.0, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {name}")
    return NormalizedClassifier(backbone)