"""Séparateur de couches v2 : contexte global par Self-Attention + sortie d'encre multi-étiquettes.

Corrige deux limites structurelles du séparateur v0.8 :
1. Champ réceptif purement local -> ajout d'un bloc Transformer 2D (Multi-Head Self-Attention) au goulot
   d'étranglement (H/32 x W/32), avec porte résiduelle initialisée à zéro (compatibilité exacte avec les poids v0.8).
2. Classes d'encre mutuellement exclusives (softmax) -> passage en multi-étiquettes (sigmoid par classe d'encre),
   permettant la superposition réelle d'encres (ex. texte sur contact, route croisant une faille).
"""
import math
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

NCLS = 7
CLASSES = ["none", "contact", "coastline", "fault", "text", "other_line", "topographic"]


def _sincos_2d_pos(h, w, dim, device, dtype):
    """Encodage positionnel sinusoïdal 2D (1, H*W, dim), indépendant de la taille d'entrée."""
    assert dim % 4 == 0, "bottleneck channels must be divisible by 4"
    half = dim // 2
    omega = torch.exp(torch.arange(0, half, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / half))
    gy = torch.arange(h, device=device, dtype=torch.float32)[:, None] * omega[None, :]
    gx = torch.arange(w, device=device, dtype=torch.float32)[:, None] * omega[None, :]
    ey = torch.cat([gy.sin(), gy.cos()], dim=-1)[:, None, :].expand(h, w, half)
    ex = torch.cat([gx.sin(), gx.cos()], dim=-1)[None, :, :].expand(h, w, half)
    return torch.cat([ey, ex], dim=-1).reshape(1, h * w, dim).to(dtype)


class GlobalContextBlock(nn.Module):
    """Bloc Self-Attention 2D sur la carte de caractéristiques la plus profonde (H/32 x W/32).

    Porte résiduelle `gamma` initialisée à 0 : au pas 0 après chargement des poids v0.8,
    le bloc agit exactement comme l'identité (zéro régression au warm-start).
    """

    def __init__(self, channels, num_heads=8, depth=2, mlp_ratio=2.0, dropout=0.0):
        super().__init__()
        self.channels = channels
        heads = num_heads
        while channels % heads != 0 and heads > 1:
            heads //= 2
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=channels,
                nhead=heads,
                dim_feedforward=int(channels * mlp_ratio),
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(channels)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, feat):
        b, c, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)
        pos = _sincos_2d_pos(h, w, c, feat.device, feat.dtype)
        x = tokens + pos
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x).transpose(1, 2).reshape(b, c, h, w)
        return feat + self.gamma * x


class SeparatorV2(nn.Module):
    """Image uint8 B x 3 x H x W -> (plaque couleur [0,1], logits d'encre B x 7 x H x W).

    Utilise un U-Net `smp` enrichi au goulot par un bloc de contexte global :
    - `ctx_type="coord_att"` : Coordinate Attention (CVPR 2021) sur les 2 derniers étages (~25k params),
    - `ctx_type="transformer"` : Self-Attention 2D (`GlobalContextBlock`),
    - `ctx_type="none"` : identité (équivalent v0.8).
    `multi_label=True` : les canaux d'encre sont interprétés comme probabilités indépendantes (sigmoid) ;
    `multi_label=False` : compatible softmax v0.8.
    """

    def __init__(self, encoder="resnet34", pretrained=False, global_context=True, attn_depth=2,
                 multi_label=True, ctx_type=None):
        super().__init__()
        self.encoder_name = encoder
        self.multi_label = multi_label
        if ctx_type is None:
            ctx_type = "transformer" if global_context else "none"
        self.ctx_type = ctx_type
        self.net = smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=3 + NCLS)
        bottleneck_ch = self.net.encoder.out_channels[-1]
        mid_ch = self.net.encoder.out_channels[-2]
        if ctx_type == "transformer":
            self.ctx = GlobalContextBlock(bottleneck_ch, depth=attn_depth)
            self.ctx_mid = nn.Identity()
        elif ctx_type == "coord_att":
            try:
                from .modules_v2 import CoordAtt
            except ImportError:
                from modules_v2 import CoordAtt
            self.ctx = CoordAtt(bottleneck_ch, zero_init=False)
            self.ctx_mid = CoordAtt(mid_ch, zero_init=False)
        else:
            self.ctx = nn.Identity()
            self.ctx_mid = nn.Identity()

    def ink_probs(self, logits):
        if self.multi_label:
            return torch.sigmoid(logits.float())
        return torch.softmax(logits.float(), dim=1)

    def forward(self, x8):
        x = x8.float() / 255.0
        inp = (x - 0.5) / 0.25
        feats = list(self.net.encoder(inp))
        feats[-2] = self.ctx_mid(feats[-2])
        feats[-1] = self.ctx(feats[-1])
        dec = self.net.decoder(feats)
        o = self.net.segmentation_head(dec)
        plate = (x + torch.tanh(o[:, :3])).clamp(0.0, 1.0)
        return plate, o[:, 3:]

    def load_v08_state(self, state_dict):
        """Charge un state_dict de Separator v0.8 (les portes `gamma` de `ctx`/`ctx_mid` sont mises à 0 -> identité exacte)."""
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        bad_missing = [k for k in missing if not (k.startswith("ctx.") or k.startswith("ctx_mid."))]
        if bad_missing or unexpected:
            raise RuntimeError(f"Unexpected mismatch loading v0.8 separator: missing={bad_missing}, unexpected={unexpected}")
        with torch.no_grad():
            for blk in (self.ctx, self.ctx_mid):
                if hasattr(blk, "gamma"):
                    blk.gamma.zero_()
        return missing
