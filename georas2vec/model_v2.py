"""Architecture v2 GeoRas2Vec : séparation de couches à contexte global + segmentation conjointe + pertes corrigées.

Améliorations clés par rapport à v0.8 :
1. Séparateur v2 (`SeparatorV2`) avec Self-Attention 2D globale et encre multi-label, dégelable en phase 2.
2. Segmenteur 16 canaux (RGB + Lab + plaque + 7 probas d'encre) avec :
   - K affinités multi-distances (10 par défaut pour warm-start v0.8, extensible à 12 avec longue portée 48 px),
   - 1 carte de probabilité de failles,
   - 1 tête auxiliaire de frontières haute-résolution (améliore le rappel des petites unités 40–200 px),
   - 4 classes optionnelles de types de failles (générique, normale, chevauchement, supposée).
3. Perte corrigée (`GeoRas2VecLossV2`) :
   - Masque `has_fault_gt` : les sources sans couche de failles (GEO-LiM, Éthiopie) ne corrompent plus les failles,
   - Pondération douce petites unités (plafonnée x4) + OHEM 10 % sur les coupures difficiles (couleurs proches),
   - Supervision auxiliaire de frontières (BCE + Dice) et supervision conjointe optionnelle du séparateur.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

try:
    from .gc_model import CFG as BASE_CFG, OFFSETS as BASE_OFFSETS, rgb2lab
    from .separator_v2 import SeparatorV2, NCLS as SEP_NCLS
    from .modules_v2 import (
        CoordAtt,
        RelationalAffinityHead,
        StripFaultHead,
        UnitEmbedHead,
        focal_tversky_loss,
        soft_cldice_loss,
        unit_embed_contrastive_loss,
    )
except ImportError:
    from gc_model import CFG as BASE_CFG, OFFSETS as BASE_OFFSETS, rgb2lab
    from separator_v2 import SeparatorV2, NCLS as SEP_NCLS
    from modules_v2 import (
        CoordAtt,
        RelationalAffinityHead,
        StripFaultHead,
        UnitEmbedHead,
        focal_tversky_loss,
        soft_cldice_loss,
        unit_embed_contrastive_loss,
    )

OFFSETS_V2 = list(BASE_OFFSETS)
OFFSETS_V2_EXT = list(BASE_OFFSETS) + [(48, 0), (0, 48)]
FAULT_TYPES = ["generic", "normal", "thrust", "concealed"]

DEFAULT_CFG_V2 = dict(
    arch="unetpp",
    encoder="efficientnet-b4",
    sep_encoder="resnet34",
    sep=True,
    sep_global_context=False,
    sep_ctx_type="none",
    sep_multi_label=True,
    seg_coord_att=False,
    relational_emb=False,
    relational_lab=True,
    relational_weber=True,
    relational_barrier=False,
    relational_ink_barrier=True,
    emb_dim=16,
    fault_strip=True,
    unit_embed=False,
    unit_embed_dim=16,
    input="rgb+lab",
    offsets=OFFSETS_V2,
    n_short=2,
    aux_boundary=False,
    fault_types=False,
    mws_stride=1,
    mws_min_size=20,
    tile=512,
    version="2.1",
)


def boundary_target(inst):
    """Carte binaire (H, W) float32 des frontières 1-px entre instances distinctes."""
    H, W = inst.shape
    b = np.zeros((H, W), dtype=np.float32)
    h_diff = inst[:, 1:] != inst[:, :-1]
    v_diff = inst[1:, :] != inst[:-1, :]
    b[:, 1:] = np.maximum(b[:, 1:], h_diff)
    b[:, :-1] = np.maximum(b[:, :-1], h_diff)
    b[1:, :] = np.maximum(b[1:, :], v_diff)
    b[:-1, :] = np.maximum(b[:-1, :], v_diff)
    return b


def small_unit_weights(inst, offsets, max_w=1.8, ref_area=1200.0, max_offset=3):
    """Poids d'arêtes renforçant les petites unités UNIQUEMENT sur les affinités courte portée (<= max_offset px).
    Préserve la calibration des arêtes répulsives longue portée afin de ne jamais sur-découper les grandes unités."""
    H, W = inst.shape
    K = len(offsets)
    area = np.bincount(inst.ravel())
    w_pix = np.clip(np.sqrt(ref_area / np.maximum(area[inst], 1.0)), 1.0, max_w).astype(np.float32)
    mask = np.ones((K, H, W), dtype=np.float32)
    for k, (dy, dx) in enumerate(offsets):
        if max(abs(dy), abs(dx)) <= max_offset:
            ys, ye, xs, xe = max(0, -dy), H - max(0, dy), max(0, -dx), W - max(0, dx)
            mask[k, ys:ye, xs:xe] = np.maximum(w_pix[ys:ye, xs:xe], w_pix[ys + dy:ye + dy, xs + dx:xe + dx])
    return mask


class GeoRas2VecV2(nn.Module):
    """Réseau unifié v2 (séparateur global + segmenteur relationnel multi-tâches).

    En inférence standard (`return_aux=False`), renvoie exactement `B x (K+1) x H x W`
    (K affinités + 1 faille), 100 % compatible avec `pipeline.infer` / `pipeline.segment` !
    En entraînement (`return_aux=True`), renvoie un dictionnaire avec `aff`, `fault`,
    `fault_base` (optionnel), `boundary` (optionnel), `fault_types` (optionnel), `d_emb` (optionnel), `plate`, `ink`.
    """

    def __init__(self, cfg=None, pretrained=False):
        super().__init__()
        self.cfg = {**DEFAULT_CFG_V2, **(cfg or {})}
        self.K = len(self.cfg["offsets"])
        self.use_rel_barrier = bool(self.cfg.get("relational_barrier", False))
        self.use_rel_ink_barrier = bool(self.cfg.get("relational_ink_barrier", False))
        self.use_aux_boundary = bool(self.cfg.get("aux_boundary", False)) or self.use_rel_barrier
        self.use_fault_types = bool(self.cfg.get("fault_types", False))
        self.n_fault_types = len(FAULT_TYPES) if self.use_fault_types else 0
        self.freeze_sep = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.sep = (
            SeparatorV2(
                encoder=self.cfg.get("sep_encoder", "resnet34"),
                pretrained=pretrained,
                global_context=bool(self.cfg.get("sep_global_context", True)),
                multi_label=bool(self.cfg.get("sep_multi_label", True)),
                ctx_type=self.cfg.get("sep_ctx_type", None),
            )
            if self.cfg.get("sep", True)
            else None
        )
        out_ch = self.K + 1 + (1 if self.use_aux_boundary else 0) + self.n_fault_types
        Arch = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus}[self.cfg["arch"]]
        self.net = Arch(
            self.cfg["encoder"],
            encoder_weights="imagenet" if pretrained else None,
            in_channels=16 if self.sep is not None else 6,
            classes=out_ch,
        )
        bottleneck_ch = self.net.encoder.out_channels[-1]
        self.seg_ctx = CoordAtt(bottleneck_ch, zero_init=False) if self.cfg.get("seg_coord_att", False) else nn.Identity()

        # Canaux de sortie du décodeur (`smp` : 16 par défaut sur Unet/Unet++)
        dec_ch = self.net.segmentation_head[0].in_channels
        use_rel_emb = bool(self.cfg.get("relational_emb", False))
        use_rel_lab = bool(self.cfg.get("relational_lab", False))
        use_any_bar = self.use_rel_barrier or self.use_rel_ink_barrier
        self.rel_head = (
            RelationalAffinityHead(
                dec_ch=dec_ch,
                offsets=self.cfg["offsets"],
                emb_dim=int(self.cfg.get("emb_dim", 16)),
                use_lab_delta=use_rel_lab,
                use_metric_emb=use_rel_emb,
                use_path_barrier=use_any_bar,
                weber_norm=bool(self.cfg.get("relational_weber", False)),
                zero_init=False,
            )
            if (use_rel_emb or use_rel_lab or use_any_bar)
            else None
        )
        self.fault_head = StripFaultHead(dec_ch, mid_ch=24, detach_trunk=True, zero_init=False) if self.cfg.get("fault_strip", False) else None
        self.unit_embed_head = (
            UnitEmbedHead(dec_ch, emb_dim=int(self.cfg.get("unit_embed_dim", 16)), detach_trunk=True)
            if self.cfg.get("unit_embed", False)
            else None
        )

    def set_separator_trainable(self, trainable: bool, freeze_bn: bool = True):
        self.freeze_sep = not trainable
        if self.sep is not None:
            for p in self.sep.parameters():
                p.requires_grad_(trainable)
            if trainable and freeze_bn:
                for m in self.sep.modules():
                    if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                        m.eval()

    def forward(self, x8, return_aux=False):
        with torch.autocast(x8.device.type, enabled=False):
            x = x8.float() / 255.0
            raw_lab = rgb2lab(x)
            base = torch.cat([(x - self.mean) / self.std, raw_lab], dim=1)
            plate = ink = plate_lab = ink_p = None
            if self.sep is not None:
                if self.freeze_sep or not self.training:
                    with torch.no_grad():
                        plate, ink = self.sep.eval()(x8) if self.freeze_sep else self.sep(x8)
                else:
                    plate, ink = self.sep(x8)
                ink_p = self.sep.ink_probs(ink)
                if (self.rel_head is not None and self.rel_head.use_lab_delta) or (self.unit_embed_head is not None and return_aux):
                    plate_lab = rgb2lab(plate.float())
                inp = torch.cat([base, (plate.float() - 0.5) / 0.25, ink_p], dim=1)
            else:
                inp = base

        feats = list(self.net.encoder(inp))
        feats[-1] = self.seg_ctx(feats[-1])
        dec_feat = self.net.decoder(feats)
        raw = self.net.segmentation_head(dec_feat)

        aff = raw[:, : self.K]
        flt_base = raw[:, self.K : self.K + 1]
        flt = flt_base
        idx = self.K + 1
        aux_bd = None
        if self.use_aux_boundary:
            aux_bd = raw[:, idx : idx + 1]
            idx += 1
        aux_ft = raw[:, idx : idx + self.n_fault_types] if self.use_fault_types else None

        d_emb = None
        if self.rel_head is not None:
            b_prob = None
            if self.use_rel_ink_barrier and ink_p is not None:
                # Barrière géodésique issue des encres contact (1) + côte (2) + faille (3) du séparateur (zéro interférence sur dec_feat)
                b_prob = (ink_p[:, 1:2] + ink_p[:, 2:3] + ink_p[:, 3:4]).clamp(0.0, 1.0).detach()
            elif self.use_rel_barrier and aux_bd is not None:
                b_prob = torch.sigmoid(aux_bd.float())
            aff, d_emb = self.rel_head(dec_feat, aff, raw_lab, plate_lab=plate_lab, barrier_prob=b_prob)
        if self.fault_head is not None:
            flt = self.fault_head(dec_feat, flt_base)
        main = torch.cat([aff, flt], dim=1)

        if not return_aux:
            return main

        unit_emb = self.unit_embed_head(dec_feat, raw_lab, plate_lab=plate_lab) if self.unit_embed_head is not None else None

        return {
            "main": main,
            "aff": aff,
            "fault": flt,
            "fault_base": flt_base if self.fault_head is not None else None,
            "d_emb": d_emb,
            "unit_emb": unit_emb,
            "boundary": aux_bd,
            "fault_types": aux_ft,
            "plate": plate,
            "ink": ink,
        }

    def load_v08_checkpoint(self, ckpt_state_dict):
        """Warm-start propre depuis un checkpoint v0.8 (identité bit-à-bit exacte au pas 0)."""
        own = self.state_dict()
        loaded = {}
        for k, v in ckpt_state_dict.items():
            if k not in own:
                continue
            v = v.float()
            if own[k].shape == v.shape:
                loaded[k] = v
            elif k.endswith("segmentation_head.0.weight") and v.shape[1:] == own[k].shape[1:] and v.shape[0] <= own[k].shape[0]:
                w = own[k].clone()
                w[: v.shape[0]] = v
                loaded[k] = w
            elif k.endswith("segmentation_head.0.bias") and v.shape[0] <= own[k].shape[0]:
                b = own[k].clone()
                b[: v.shape[0]] = v
                loaded[k] = b
        res = self.load_state_dict(loaded, strict=False)
        with torch.no_grad():
            if self.sep is not None:
                for blk in (self.sep.ctx, self.sep.ctx_mid):
                    if hasattr(blk, "gamma"):
                        blk.gamma.zero_()
            if hasattr(self.seg_ctx, "gamma"):
                self.seg_ctx.gamma.zero_()
            if self.rel_head is not None:
                self.rel_head.zero_gates_for_warmstart()
            if self.fault_head is not None:
                self.fault_head.gamma.zero_()
        return res


def _soft_dice_loss(prob, target, weight=None, eps=1.0, dims=(0, 2, 3)):
    """Dice pondéré mathématiquement exact : le poids `weight` s'applique UNE seule fois (pas weight² !)."""
    if weight is not None:
        inter = (weight * prob * target).sum(dims)
        denom = (weight * (prob + target)).sum(dims)
    else:
        inter = (prob * target).sum(dims)
        denom = (prob + target).sum(dims)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


class GeoRas2VecLossV2(nn.Module):
    """Perte multi-tâches v2 calibrée pour Mutex Watershed et failles curvilignes :
    - Affinités non biaisées (BCE pondérée + Dice pondéré exact sur coupures),
    - Perte métrique optionnelle sur `d_emb` (attire même unité vers 0, repousse unités distinctes >= 1),
    - Masque strict `has_fault_gt` à dénominateur constant (zéro pic de gradient) + Soft-clDice topologique (CVPR 2021),
    - Tête auxiliaire de frontières haute-résolution dosée + supervision plaque/encre du séparateur.
    """

    def __init__(self, fault_pos_weight=10.0, w_fault=0.55, w_boundary=0.15, w_sep=0.15,
                 w_emb=0.0, w_cldice=0.0, w_unit_emb=0.0, use_tversky=False):
        super().__init__()
        self.fault_pos_weight = fault_pos_weight
        self.w_fault = w_fault
        self.w_boundary = w_boundary
        self.w_sep = w_sep
        self.w_emb = w_emb
        self.w_cldice = w_cldice
        self.w_unit_emb = w_unit_emb
        self.use_tversky = use_tversky

    def _fault_loss_one(self, logits, flt_gt, fmask, pw, use_cldice=True, const_denom=True):
        flt_p = torch.sigmoid(logits)
        bce_f = F.binary_cross_entropy_with_logits(logits, flt_gt, pos_weight=pw, reduction="none") * fmask
        denom = float(fmask.numel()) if const_denom else fmask.sum().clamp(min=1.0)
        region_f = (
            focal_tversky_loss(flt_p, flt_gt, valid_mask=fmask)
            if self.use_tversky
            else _soft_dice_loss(flt_p, flt_gt, weight=fmask, dims=(0, 1, 2, 3))
        )
        loss = bce_f.sum() / denom + region_f
        if use_cldice and self.w_cldice > 0.0:
            loss = loss + self.w_cldice * soft_cldice_loss(flt_p, flt_gt, valid_mask=fmask, iters=3)
        return loss

    def forward(self, out_dict, aff_gt, aff_mask, flt_gt, has_fault_gt=None, bd_gt=None,
                plate_gt=None, plate_mask=None, ink_gt=None, inst_gt=None):
        aff_logits = out_dict["aff"].float()
        flt_logits = out_dict["fault"].float()

        # 1. Affinités calibrées MWS : BCE pondérée + Dice pondéré exact sur les coupures
        bce_w = F.binary_cross_entropy_with_logits(aff_logits, aff_gt, reduction="none") * aff_mask
        l_aff = bce_w.sum() / aff_mask.sum().clamp(min=1.0)
        cut_p = 1.0 - torch.sigmoid(aff_logits)
        cut_t = 1.0 - aff_gt
        l_aff = l_aff + _soft_dice_loss(cut_p, cut_t, weight=aff_mask, dims=(0, 2, 3))

        # 1b. Perte métrique explicite sur l'embedding d'unité (équilibre intra-unité / inter-unités)
        d_emb = out_dict.get("d_emb")
        l_emb = None
        if d_emb is not None and self.w_emb > 0.0:
            w_pos = aff_gt * aff_mask
            w_neg = (1.0 - aff_gt) * aff_mask
            pos_term = (w_pos * (d_emb ** 2)).sum() / w_pos.sum().clamp(min=1.0)
            neg_term = (w_neg * (F.relu(1.0 - d_emb) ** 2)).sum() / w_neg.sum().clamp(min=1.0)
            l_emb = pos_term + neg_term

        # 2. Failles : strictement masquée là où has_fault_gt == 0 (ex. GEO-LiM, Éthiopie)
        if has_fault_gt is None:
            f_valid = torch.ones(flt_gt.shape[0], device=flt_logits.device, dtype=torch.float32)
        else:
            f_valid = has_fault_gt.float().to(flt_logits.device)
        if f_valid.sum() > 0:
            pw = torch.tensor(self.fault_pos_weight, device=flt_logits.device)
            fmask = f_valid.view(-1, 1, 1, 1).expand_as(flt_gt)
            flt_base = out_dict.get("fault_base")
            if flt_base is not None:
                # Supervision 2-étages : tronc de base stable + tête directionnelle découplée optimisée clDice
                l_flt_base = self._fault_loss_one(flt_base.float(), flt_gt, fmask, pw, use_cldice=False, const_denom=True)
                l_flt_ref = self._fault_loss_one(flt_logits, flt_gt, fmask, pw, use_cldice=True, const_denom=False)
                l_flt = 0.5 * l_flt_base + 0.5 * l_flt_ref
            else:
                l_flt = self._fault_loss_one(flt_logits, flt_gt, fmask, pw, use_cldice=True, const_denom=True)
        else:
            l_flt = flt_logits.sum() * 0.0

        total = l_aff + self.w_fault * l_flt
        parts = {"aff": float(l_aff.detach()), "fault": float(l_flt.detach())}
        if l_emb is not None:
            total = total + self.w_emb * l_emb
            parts["emb"] = float(l_emb.detach())

        # 3. Tête auxiliaire de frontières haute-résolution
        if out_dict.get("boundary") is not None and bd_gt is not None:
            bd_logits = out_dict["boundary"].float()
            pw_b = torch.tensor(3.0, device=bd_logits.device)
            l_bd = F.binary_cross_entropy_with_logits(bd_logits, bd_gt, pos_weight=pw_b) + _soft_dice_loss(
                torch.sigmoid(bd_logits), bd_gt, dims=(0, 1, 2, 3)
            )
            total = total + self.w_boundary * l_bd
            parts["boundary"] = float(l_bd.detach())

        # 4. Supervision conjointe douce du séparateur (plaque ancrée + encre calibrée sans saturation)
        if out_dict.get("plate") is not None and out_dict.get("ink") is not None and (plate_gt is not None or ink_gt is not None):
            l_sep = flt_logits.sum() * 0.0
            if plate_gt is not None:
                if plate_mask is not None:
                    wpix = plate_mask
                elif ink_gt is not None:
                    wpix = 1.0 + 4.0 * (ink_gt[:, 6:7] > 0.5).float()
                else:
                    wpix = torch.ones_like(plate_gt[:, :1])
                l_sep = l_sep + (torch.abs(out_dict["plate"].float() - plate_gt) * wpix).sum() / (
                    wpix.sum().clamp(min=1.0) * 3.0
                ) * 4.0
            if ink_gt is not None:
                ink_logits = out_dict["ink"].float()
                l_sep = l_sep + F.binary_cross_entropy_with_logits(ink_logits, ink_gt) + 0.5 * _soft_dice_loss(
                    torch.sigmoid(ink_logits[:, 1:]), ink_gt[:, 1:], dims=(0, 2, 3)
                )
            total = total + self.w_sep * l_sep
            parts["sep"] = float(l_sep.detach())

        # 5. Tête contrastive d'empreinte d'unité géologique (`v2.3`, découplée du tronc)
        unit_emb = out_dict.get("unit_emb")
        if unit_emb is not None and inst_gt is not None and self.w_unit_emb > 0.0:
            l_ue = unit_embed_contrastive_loss(unit_emb.float(), inst_gt, plate_gt=plate_gt)
            total = total + self.w_unit_emb * l_ue
            parts["unit_emb"] = float(l_ue.detach())

        parts["total"] = float(total.detach())
        return total, parts
