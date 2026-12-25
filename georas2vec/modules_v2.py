"""Blocs architecturaux et pertes issus de la littérature vision par ordinateur pour GeoRas2Vec v2.

Chaque bloc est conçu pour être activable indépendamment en ablation contrôlée et compatible
warm-start (porte résiduelle à zéro possible lors du chargement d'un checkpoint v0.8) :

1. `CoordAtt` (Hou et al., CVPR 2021 — Coordinate Attention) :
   Capture le contexte global horizontal (1xW) et vertical (Hx1) pour ~18k paramètres
   (200x plus léger qu'un Transformer 2D sur petit batch, idéal pour routes/grilles/failles continues).
2. `StripFaultHead` (inspiré de Strip Pooling, CVPR 2020 & D-LinkNet, CVPRW 2018) :
   Raffinement directionnel multi-orientations (1x7, 7x1, 3x3 dil=2, 3x3 dil=4) dédié aux
   failles curvilignes fines (1–2 px) pour les distinguer du texte/hachures et ponter les coupures.
3. `RelationalAffinityHead` (inspiré de Discriminative Loss, CVPR 2017 & MALIS) :
   Compare EXPLICITEMENT les deux extrémités `(y, x)` et `(y+dy_k, x+dx_k)` pour chaque décalage `k` :
   - distance cosinus dans un espace d'embedding d'unité appris `E(y,x) ∈ S^{D-1}`,
   - écart perceptuel CIE-Lab `ΔE_k` sur la plaque couleur nettoyée et sur l'image brute,
     modulé par une porte spatiale apprise (qui s'éteint sur les motifs hachurés/pointillés).
4. `soft_cldice_loss` (Shit et al., CVPR 2021 — clDice) :
   Perte topologique différentiable par squelettisation morphologique souple pour la continuité des failles.
5. `tversky_loss` (Salehi et al. / Abraham & Khan, ISBI 2019) :
   Calibration précision/rappel sous fort déséquilibre de classes (< 1 % pixels de failles).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordAtt(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021) avec porte résiduelle zero-gated optionnelle."""

    def __init__(self, channels, reduction=16, zero_init=False):
        super().__init__()
        mid = max(16, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(min(8, mid), mid)
        self.act = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1) if zero_init else torch.ones(1) * 0.5)

    def forward(self, x):
        b, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)                           # B x C x H x 1
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)       # B x C x W x 1
        y = torch.cat([x_h, x_w], dim=2)                            # B x C x (H+W) x 1
        y = self.act(self.gn(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)                               # B x mid x 1 x W
        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        refined = x * a_h * a_w
        return x + self.gamma * (refined - x)


class StripFaultHead(nn.Module):
    """Tête résiduelle multi-orientations (bandes 1x7, 7x1 + dilated 3x3) pour structures linéaires fines.

    Avec `detach_trunk=True` (défaut), le raffinement directionnel n'interfère pas avec les gradients
    d'affinités dans `dec_feat` tout en exploitant les caractéristiques du décodeur + la carte de failles de base.
    """

    def __init__(self, in_ch, mid_ch=24, detach_trunk=True, zero_init=False):
        super().__init__()
        self.detach_trunk = bool(detach_trunk)
        gn_g = min(8, mid_ch)
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch + 1, mid_ch, 1, bias=False),
            nn.GroupNorm(gn_g, mid_ch),
            nn.SiLU(inplace=True),
        )
        self.b_h = nn.Conv2d(mid_ch, mid_ch, kernel_size=(1, 7), padding=(0, 3), groups=mid_ch)
        self.b_v = nn.Conv2d(mid_ch, mid_ch, kernel_size=(7, 1), padding=(3, 0), groups=mid_ch)
        self.b_d2 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=2, dilation=2, groups=mid_ch)
        self.b_d4 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=4, dilation=4, groups=mid_ch)
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_ch * 4, mid_ch, 1, bias=False),
            nn.GroupNorm(gn_g, mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, 1, 1),
        )
        self.gamma = nn.Parameter(torch.zeros(1) if zero_init else torch.ones(1))

    def forward(self, dec_feat, base_fault_logit):
        if self.detach_trunk:
            feat = dec_feat.detach()
            base = base_fault_logit.detach()
        else:
            feat = dec_feat
            base = base_fault_logit
        inp = torch.cat([feat, torch.sigmoid(base.float())], dim=1)
        f = self.proj(inp)
        cat = torch.cat([self.b_h(f), self.b_v(f), self.b_d2(f), self.b_d4(f)], dim=1)
        return base + self.gamma * self.fuse(cat)


def pairwise_feature_l2(feat, offsets, eps=1e-6):
    """Distance L2 exacte entre `(y, x)` et `(y + dy, x + dx)` selon la convention `gc_model.affinity_targets`.

    Entrée : `feat` (B, C, H, W), `offsets` liste de K tuples `(dy, dx)`.
    Sortie : `(B, K, H, W)` float32 (0 hors de la zone valide, masquée par `aff_mask`).
    """
    b, _, h, w = feat.shape
    out = feat.new_zeros((b, len(offsets), h, w))
    for k, (dy, dx) in enumerate(offsets):
        ys, ye = max(0, -dy), h - max(0, dy)
        xs, xe = max(0, -dx), w - max(0, dx)
        diff = feat[:, :, ys:ye, xs:xe] - feat[:, :, ys + dy:ye + dy, xs + dx:xe + dx]
        out[:, k, ys:ye, xs:xe] = torch.sqrt((diff * diff).sum(dim=1) + eps)
    return out


def pairwise_cosine_dist(emb_norm, offsets):
    """Distance cosinus `1 - <E(p), E(p + o_k)>` dans `[0, 2]` pour un embedding L2-normalisé."""
    b, _, h, w = emb_norm.shape
    out = emb_norm.new_zeros((b, len(offsets), h, w))
    for k, (dy, dx) in enumerate(offsets):
        ys, ye = max(0, -dy), h - max(0, dy)
        xs, xe = max(0, -dx), w - max(0, dx)
        sim = (emb_norm[:, :, ys:ye, xs:xe] * emb_norm[:, :, ys + dy:ye + dy, xs + dx:xe + dx]).sum(dim=1)
        out[:, k, ys:ye, xs:xe] = 1.0 - sim
    return out


def pairwise_gate_min(gate, offsets):
    """Combine une porte spatiale `(B, 1, H, W)` aux deux extrémités `(p, p + o_k)` par produit (AND souple)."""
    b, _, h, w = gate.shape
    out = gate.new_zeros((b, len(offsets), h, w))
    for k, (dy, dx) in enumerate(offsets):
        ys, ye = max(0, -dy), h - max(0, dy)
        xs, xe = max(0, -dx), w - max(0, dx)
        out[:, k, ys:ye, xs:xe] = gate[:, 0, ys:ye, xs:xe] * gate[:, 0, ys + dy:ye + dy, xs + dx:xe + dx]
    return out


def pairwise_path_barrier(barrier_prob, offsets):
    """Opérateur barrière géodésique discret exact entre `(y, x)` et `(y + dy, x + dx)`.

    Pour `barrier_prob = sigmoid(boundary_logits)` supervisé par `boundary_target(inst)` (bande 2-px) :
    - Si `max(|dy|, |dx|) == 1` : `min(B(p), B(p+o))` vaut 1 ssi l'arête traverse la frontière (0 faux positif adjacent).
    - Si `max(|dy|, |dx|) >= 2` : `max` sur les points strictement intérieurs du segment `(p, p+o)` (pas <= 2 px,
      garanti de croiser toute bande frontière 2-px sans jamais déclencher sur une frontière externe tangente).
    """
    b, _, h, w = barrier_prob.shape
    bp = barrier_prob[:, 0]
    out = barrier_prob.new_zeros((b, len(offsets), h, w))
    for k, (dy, dx) in enumerate(offsets):
        ys, ye = max(0, -dy), h - max(0, dy)
        xs, xe = max(0, -dx), w - max(0, dx)
        L = max(abs(dy), abs(dx))
        if L <= 1:
            out[:, k, ys:ye, xs:xe] = torch.minimum(
                bp[:, ys:ye, xs:xe],
                bp[:, ys + dy:ye + dy, xs + dx:xe + dx],
            )
        else:
            step = 1 if L <= 9 else 2
            samples = list(range(1, L, step))
            if (L - 1) not in samples:
                samples.append(L - 1)
            acc = None
            for s in samples:
                sy = int(round(dy * s / L))
                sx = int(round(dx * s / L))
                if (sy == 0 and sx == 0) or (sy == dy and sx == dx):
                    continue
                val = bp[:, ys + sy:ye + sy, xs + sx:xe + sx]
                acc = val if acc is None else torch.maximum(acc, val)
            if acc is not None:
                out[:, k, ys:ye, xs:xe] = acc
    return out


class RelationalAffinityHead(nn.Module):
    """Tête d'affinités géodésique relationnelle (GCB-RA : Geodesic Color-Barrier Relational Affinity).

    Combine :
    - `base_aff` : logits convolutionnels classiques (capture motifs, textures, contexte local),
    - `ΔE_plate` / `ΔE_raw` : écarts perceptuels CIE-Lab par décalage, modulés par une porte spatiale apprise
      qui s'active sur les aplats couleur (BRGM/GMNA) et se ferme automatiquement sur les motifs/hachures,
    - `barrier` (optionnel) : opérateur barrière géodésique le long du segment `(p, p + o_k)` issu de la tête
      frontière `B(y, x)` (résout le piège « mêmes couleurs séparées par un trait de contact noir »),
    - `d_emb` (optionnel) : distance cosinus par paire d'un embedding d'unité dense `E(y,x)`.
    """

    def __init__(self, dec_ch, offsets, emb_dim=16, use_lab_delta=True, use_metric_emb=False,
                 use_path_barrier=False, weber_norm=False, zero_init=False):
        super().__init__()
        self.offsets = list(offsets)
        self.K = len(self.offsets)
        self.use_lab_delta = bool(use_lab_delta)
        self.use_metric_emb = bool(use_metric_emb)
        self.use_path_barrier = bool(use_path_barrier)
        self.weber_norm = bool(weber_norm)

        if self.use_metric_emb:
            mid = max(16, min(32, dec_ch))
            self.emb_proj = nn.Sequential(
                nn.Conv2d(dec_ch, mid, 3, padding=1, bias=False),
                nn.GroupNorm(min(8, mid), mid),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, emb_dim, 1),
            )
            self.emb_scale = nn.Parameter(torch.zeros(1, self.K, 1, 1) if zero_init else torch.full((1, self.K, 1, 1), 1.5))
            self.emb_tau = nn.Parameter(torch.full((1, self.K, 1, 1), 0.35))

        if self.use_lab_delta:
            self.gate_proj = nn.Sequential(
                nn.Conv2d(dec_ch, 16, 3, padding=1, bias=False),
                nn.GroupNorm(4, 16),
                nn.SiLU(inplace=True),
                nn.Conv2d(16, 2, 1),
            )
            init_d = 0.0 if zero_init else 0.8
            self.plate_delta_w = nn.Parameter(torch.full((1, self.K, 1, 1), init_d))
            self.raw_delta_w = nn.Parameter(torch.full((1, self.K, 1, 1), init_d * 0.5))
            init_bias = 0.35 if self.weber_norm else 0.15
            self.delta_bias = nn.Parameter(torch.full((1, self.K, 1, 1), init_bias))

        if self.use_path_barrier:
            init_b = 0.0 if zero_init else 0.8
            self.barrier_w = nn.Parameter(torch.full((1, self.K, 1, 1), init_b))
            self.barrier_tau = nn.Parameter(torch.full((1, self.K, 1, 1), 0.25))
            self.barrier_gate = nn.Sequential(
                nn.Conv2d(dec_ch, 16, 3, padding=1, bias=False),
                nn.GroupNorm(4, 16),
                nn.SiLU(inplace=True),
                nn.Conv2d(16, 1, 1),
            )

    def zero_gates_for_warmstart(self):
        with torch.no_grad():
            if self.use_metric_emb:
                self.emb_scale.zero_()
            if self.use_lab_delta:
                self.plate_delta_w.zero_()
                self.raw_delta_w.zero_()
            if self.use_path_barrier:
                self.barrier_w.zero_()

    def _scale_delta(self, d):
        if self.weber_norm:
            # Normalisation de Weber par tuile : invariant au délavage / compression globale des couleurs
            tile_scale = d.mean(dim=(1, 2, 3), keepdim=True).detach() + 0.05
            return torch.log1p(d / tile_scale)
        return torch.log1p(d)

    def forward(self, dec_feat, base_aff, raw_lab, plate_lab=None, barrier_prob=None):
        aff = base_aff
        d_emb = None
        if self.use_metric_emb:
            emb = F.normalize(self.emb_proj(dec_feat).float(), dim=1, eps=1e-6)
            d_emb = pairwise_cosine_dist(emb, self.offsets)
            aff = aff + self.emb_scale * (self.emb_tau - d_emb)

        if self.use_lab_delta:
            gates = torch.sigmoid(self.gate_proj(dec_feat).float())
            g_plate = pairwise_gate_min(gates[:, 0:1], self.offsets)
            g_raw = pairwise_gate_min(gates[:, 1:2], self.offsets)
            d_raw = self._scale_delta(pairwise_feature_l2(raw_lab.float(), self.offsets))
            aff = aff + g_raw * self.raw_delta_w * (self.delta_bias - d_raw)
            if plate_lab is not None:
                d_plate = self._scale_delta(pairwise_feature_l2(plate_lab.float(), self.offsets))
                aff = aff + g_plate * self.plate_delta_w * (self.delta_bias - d_plate)

        if self.use_path_barrier and barrier_prob is not None:
            b_path = pairwise_path_barrier(barrier_prob.float(), self.offsets)
            g_bar = pairwise_gate_min(torch.sigmoid(self.barrier_gate(dec_feat).float()), self.offsets)
            # b_path > tau (contact/côte/faille croisée) -> coupe l'affinité ; modulé par porte spatiale apprise
            aff = aff + g_bar * self.barrier_w * (self.barrier_tau - b_path)

        return aff, d_emb


def _soft_erode(img):
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img):
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def _soft_open(img):
    return _soft_dilate(_soft_erode(img))


def soft_skel(img, iters=3):
    """Squelettisation morphologique souple différentiable (Shit et al., CVPR 2021)."""
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(prob, target, valid_mask=None, iters=3, smooth=1.0):
    """Perte topologique Soft-clDice (Shit et al., CVPR 2021), respectant `valid_mask` (has_fault_gt)."""
    if valid_mask is not None:
        prob = prob * valid_mask
        target = target * valid_mask
    skel_p = soft_skel(prob, iters=iters)
    skel_t = soft_skel(target, iters=iters)
    tprec = ((skel_p * target).sum() + smooth) / (skel_p.sum() + smooth)
    tsens = ((skel_t * prob).sum() + smooth) / (skel_t.sum() + smooth)
    cl_dice = 2.0 * tprec * tsens / (tprec + tsens).clamp(min=1e-6)
    return 1.0 - cl_dice


def focal_tversky_loss(prob, target, valid_mask=None, alpha=0.35, beta=0.65, gamma=0.75, smooth=1.0):
    """Perte Focal Tversky (Abraham & Khan, ISBI 2019) pour forte asymétrie FP/FN (failles fines)."""
    if valid_mask is not None:
        prob = prob * valid_mask
        target = target * valid_mask
    tp = (prob * target).sum()
    fp = (prob * (1.0 - target)).sum()
    fn = ((1.0 - prob) * target).sum()
    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return (1.0 - tversky).clamp(min=1e-6) ** gamma


class UnitEmbedHead(nn.Module):
    """Tête contrastive légère d'empreinte d'unité géologique (`v2.3`, ~13k paramètres).

    Produit un descripteur par pixel L2-normalisé `E(y, x) ∈ S^{D-1}` invariant aux ombres,
    plis, taches de vieux papier et traits topographiques afin de regrouper/propager les
    codes géologiques lus par OCR vers les polygones non étiquetés de la même unité.

    Avec `detach_trunk=True` (défaut), zéro interférence avec le tronc de segmentation/failles v2.2.
    """

    def __init__(self, dec_ch, emb_dim=16, mid_ch=32, detach_trunk=True):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.detach_trunk = bool(detach_trunk)
        gn_g = min(8, mid_ch)
        self.net = nn.Sequential(
            nn.Conv2d(dec_ch + 6, mid_ch, 3, padding=1, bias=False),
            nn.GroupNorm(gn_g, mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(gn_g, mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, self.emb_dim, 1),
        )

    def forward(self, dec_feat, raw_lab, plate_lab=None):
        feat = dec_feat.detach() if self.detach_trunk else dec_feat
        pl = plate_lab if plate_lab is not None else raw_lab
        if self.detach_trunk:
            pl = pl.detach()
        inp = torch.cat([feat.float(), pl.float(), raw_lab.float()], dim=1)
        return F.normalize(self.net(inp), dim=1, eps=1e-6)


def unit_embed_contrastive_loss(
    unit_emb,
    inst_gt,
    plate_gt=None,
    delta_v=0.12,
    margin_diff=0.70,
    same_rgb_thr=0.05,
    diff_rgb_thr=0.12,
    max_units=48,
):
    """Perte contrastive multi-polygones pour `UnitEmbedHead` (v2.3).

    - `L_var` : attire tous les pixels d'un même polygone (y compris sous plis/ombres/topo/texte)
      vers le centroïde L2-normalisé `μ_u` de ce polygone.
    - `L_same` : si `plate_gt` (0..1 RGB propre) est présent, deux polygones distincts ayant la
      même couleur de plaque propre (`||c_u - c_v||_2 < same_rgb_thr`) sont attirés ensemble.
    - `L_diff` : les polygones de couleurs distinctes (`> diff_rgb_thr`, ou tous `u != v` si
      `plate_gt` est absent) sont repoussés au-delà de la marge cosinus `margin_diff`.
    """
    B, D, H, W = unit_emb.shape
    losses = []
    for b in range(B):
        inst = inst_gt[b]
        emb = unit_emb[b].reshape(D, -1)  # D x N
        flat_inst = inst.reshape(-1)
        uids, counts = torch.unique(flat_inst[flat_inst > 0], return_counts=True)
        keep = counts >= 25
        uids, counts = uids[keep], counts[keep]
        if len(uids) < 2:
            continue
        if len(uids) > max_units:
            top = torch.topk(counts, max_units).indices
            uids = uids[top]

        means = []
        var_terms = []
        plate_cols = []
        p_flat = plate_gt[b].reshape(3, -1).float() if plate_gt is not None else None

        for u in uids:
            m = flat_inst == u
            eu = emb[:, m]  # D x Nu
            mu = F.normalize(eu.mean(dim=1, keepdim=True), dim=0, eps=1e-6)
            cos_in = (eu * mu).sum(dim=0)
            var_terms.append((F.relu((1.0 - cos_in) - delta_v) ** 2).mean())
            means.append(mu[:, 0])
            if p_flat is not None:
                plate_cols.append(p_flat[:, m].mean(dim=1))

        M = torch.stack(means, dim=0)  # U x D
        sim = M @ M.t()  # U x U
        U = len(uids)
        off_diag = ~torch.eye(U, dtype=torch.bool, device=unit_emb.device)
        l_var = torch.stack(var_terms).mean()

        if plate_cols:
            C = torch.stack(plate_cols, dim=0)  # U x 3 (0..1)
            cdist = torch.cdist(C, C, p=2)
            same_m = off_diag & (cdist < same_rgb_thr)
            diff_m = off_diag & (cdist > diff_rgb_thr)
            l_same = ((1.0 - sim[same_m]) ** 2).mean() if same_m.any() else unit_emb.new_tensor(0.0)
            l_diff = (F.relu(sim[diff_m] - (1.0 - margin_diff)) ** 2).mean() if diff_m.any() else unit_emb.new_tensor(0.0)
            losses.append(l_var + 0.75 * l_same + l_diff)
        else:
            l_diff = (F.relu(sim[off_diag] - (1.0 - margin_diff)) ** 2).mean()
            losses.append(l_var + l_diff)

    if not losses:
        return unit_emb.sum() * 0.0
    return torch.stack(losses).mean()

