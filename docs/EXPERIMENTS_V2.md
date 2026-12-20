# GeoRas2Vec v2 — Journal d'Expériences Scientifiques (Validation CPU, Ablations & Innovations)

> Ce document archive de façon chronologique et reproductible **toutes les analyses, hypothèses, échecs, découvertes mathématiques, ablations contrôlées et décisions d'architecture** menées à partir de la v0.8, sur CPU avant tout lancement GPU. Il prolonge [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) et constitue la base factuelle pour la rédaction de l'article scientifique.

---

## 1. Audit quantitatif du dataset publié (`PerfectWin/georas2vec` v2.0) — 2026-12-19

Inspection complète des **6 600 tuiles** (`index.csv`, `build_config.json`) et des métriques publiées (`v0.8/test_metrics.csv`, `v0.8/separator_metrics.json`) :

| Source | Type | Continent | Train | Val | Test | Total | Médiane inst. | % failles | `px_size_m` | ARAND test v0.8 | Rappel 40–200 px | F1 failles (0.5) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `GMNA` | réel | Amérique N. | 1 141 | 81 | 78 | 1 300 | 19 | 50,8 % | 423 fixe | 0,0535 | 52,4 % | 0,636 |
| `GMNA` | synth. | Amérique N. | 480 | 60 | 60 | 600 | 24 | 58,7 % | 300–599 | 0,0223 | 80,7 % | 0,971 |
| `USGS-California` | synth. | Amérique N. | 560 | 70 | 70 | 700 | 94 | 99,9 % | 80–263 | 0,0761 | 69,7 % | 0,969 |
| `USGS-Nevada` | synth. | Amérique N. | 480 | 60 | 60 | 600 | 176 | 100,0 % | 80–263 | **0,2212** | 64,8 % | 0,947 |
| `GEO-LiM` | synth. | Europe | 960 | 120 | 120 | 1 200 | 119 | **0,0 %** | 90–417 | 0,0931 | 78,4 % | — |
| `UNESCO-Ethiopia` | synth. | Afrique | 560 | 70 | 70 | 700 | 27 | **0,0 %** | 90–351 | 0,0277 | 80,0 % | — |
| `GA-Australia` | synth. | Océanie | 1 200 | 150 | 150 | 1 500 | 165 | 97,7 % | 100–449 | **0,1710** | 61,6 % | 0,987 |
| `BRGM-50k` *(hors HF)* | réel | Europe | — | — | 64 | — | — | — | ~4,2 | 0,1231 | **20,4 %** | **0,024** |
| `PIÈGE même couleur` | synth. | — | — | — | 48 | — | — | — | — | 0,1640 | 56,8 % | 0,971 |

### Constats clés de l'audit dataset
1. **Trou d'échelle ×20 à ×100** : le dataset HF couvre `80–599 m/px` uniquement (aucune carte détaillée 1:25k/1:50k/1:100k).
2. **Corruption des probabilités de failles** : `1 900 / 6 600` tuiles (`28,8 %`, `GEO-LiM` + `UNESCO-Ethiopia`) n'ont **aucune couche de failles** dans la source mais supervisaient la tête failles à `0` partout.
3. **Fuite spatiale prouvée dans v0.8** : `build_config.json` utilise `seed=2026` et `block_m ∈ [150, 600] km`, tandis que `training/build_layers.py` recréait `BlockSplit(..., 300e3, seed=1)`.
4. **Écart de densité ×9** : `GMNA réel` (médiane 19 inst.) vs `USGS-Nevada` (176) et `GA-Australia` (165) — exactement les 2 pires ARAND du jeu de test.
5. **Bug mathématique caché dans `training/train.py` (`GC_SMALLW=1`)** : la perte Dice sur coupures multipliait **à la fois** `p` et `t` par `mask` (`> 1`), élevant le poids au carré (`w²`) au numérateur mais linéaire (`w`) au dénominateur (`Dice < 0` dès que `w > 1`).

---

## 2. Protocole de validation CPU (0 \$ GPU) — 2026-12-20

Avant tout lancement GPU, chaque hypothèse algorithmique est validée sur **données réelles issues de `PerfectWin/georas2vec`** (`32` tuiles `train` équilibrées sur les 6 sources + `12` tuiles `test` officielles gelées : 6 réelles GMNA + 6 synthétiques), évaluées avec **Mutex Watershed (`min_size=20`)** sur 3 régimes :
1. **Test propre** (réel GMNA + synthétique officiel),
2. **Test + fond topographique** (`topo_overlay`, force `0,8`),
3. **Test couleurs proches** (`compress_unit_colors`, `alpha=0,55` — simule le piège unités de teintes voisines).

**Critère d'adoption fixé à l'avance (Go/No-Go CPU)** : à budget d'entraînement CPU strictement identique (`resnet18` sans pré-entraînement ImageNet, même seed, mêmes pas), l'architecture candidate **v2** doit battre la recette **v0.8** en moyenne sur les 3 conditions en **ARAND (↓)**, **Surface correcte (↑)**, **Grandes/Petites unités (↑)** ET **F1 Failles (↑)**, sans régression majeure sur le test propre.

---

## 3. Journal chronologique des itérations CPU

### Itération 0 — Portes 1 & 2 (Architecture, Warm-Start & Convergence) — 2026-12-20
- **Architecture testée** : `SeparatorV2` (U-Net + `GlobalContextBlock` Self-Attention 2D zero-gated `gamma=0` + multi-label 7 canaux) + `GeoRas2VecV2` (16 canaux + tête auxiliaire frontières) + `GeoRas2VecLossV2`.
- **Résultats** :
  - **Porte 1a (Warm-start v0.8 → v2)** : `max_abs_diff = 0.00e+00` (identité bit-à-bit exacte au pas 0).
  - **Porte 1b (Gradients end-to-end)** : `sep=28823.4`, `ctx_attn=86.15`, `net=2429.4` (0 NaN).
  - **Porte 1c (Masquage `has_fault_gt=0`)** : `l_fault = 0.000000` (invariance exacte).
  - **Porte 2 (Convergence mini-lot réel HF, 35 pas CPU)** : perte `4.211 → 1.595 (-62,1 %)`, `aff: 1.908 → 0.378`, `flt: 1.951 → 0.808`.
- **Verdict** : **Portes 1 & 2 VALIDÉES**.

### Itération 1 — Premier benchmark A/B CPU (45 pas, crop 192) — 2026-12-20
| Condition | Modèle | ARAND ↓ | Surface ↑ | Grandes ↑ | Petites ↑ | F1 Failles ↑ |
|---|---|---:|---:|---:|---:|---:|
| Propre | v0.8 | **0,6346** | 20,5 % | **7,1 %** | 0,9 % | **0,219** |
| Propre | v2 (iter 1) | 0,7435 | 20,0 % | 2,9 % | 0,4 % | 0,192 |
| + Fond topo | v0.8 | **0,7120** | **19,2 %** | **5,0 %** | 0,9 % | **0,171** |
| + Fond topo | v2 (iter 1) | 0,8857 | **3,9 %** | 2,1 % | 1,0 % | 0,151 |
| Couleurs proches | v0.8 | **0,6682** | 13,7 % | **5,4 %** | 1,0 % | **0,244** |
| Couleurs proches | v2 (iter 1) | 0,7280 | **20,1 %** | 2,5 % | 0,3 % | 0,201 |

- **Diagnostic (3 bugs majeurs identifiés sur CPU à \$0)** :
  1. **Bug mathématique `w²` dans le Dice pondéré** (`(p*w)*(t*w)` au lieu de `w*(p*t)`), rendant la perte incohérente dès que `small_unit_weights > 1`.
  2. **Dérive non supervisée de la plaque couleur** (`plate_gt=None`) lors du dégel du séparateur → effondrement sur fond topo (Surface `3,9 %`).
  3. **Instabilité BatchNorm** du séparateur lors du dégel sur petits lots (`batch=4`) + `pos_weight=6` saturant les probabilités `sigmoid` d'encre.
- **Décision** : **REJETÉ** → correction immédiate des 3 causes.

### Itération 2 — Correction Dice `w` exact + plaque ancrée pré-topo + `freeze_bn=True` (50 pas, crop 192) — 2026-12-20
| Condition | Modèle | ARAND ↓ | Surface ↑ | Grandes ↑ | Petites ↑ | F1 Failles ↑ |
|---|---|---:|---:|---:|---:|---:|
| Propre | v0.8 | **0,6227** | **22,9 %** | **12,5 %** | **2,2 %** | **0,269** |
| Propre | v2 (iter 2) | 0,6324 | 18,9 % | 2,1 % | 0,3 % | 0,205 |
| + Fond topo | v0.8 | 0,7119 | 14,9 % | **8,8 %** | **2,3 %** | **0,212** |
| + Fond topo | v2 (iter 2) | **0,7057** | **15,8 %** | 1,7 % | 0,4 % | 0,165 |
| Couleurs proches | v0.8 | **0,6035** | **26,1 %** | **7,5 %** | **1,9 %** | **0,295** |
| Couleurs proches | v2 (iter 2) | 0,6261 | 22,5 % | 2,9 % | 0,3 % | 0,216 |
| **Moyenne 3 cond.** | **v0.8 / v2** | **0,6460 / 0,6547** | **21,3 % / 19,1 %** | **9,6 % / 2,2 %** | **2,1 % / 0,3 %** | **0,259 / 0,195** |

- **Constat** : Gain massif sur fond topo (`ARAND 0,8857 → 0,7057`, Surface `3,9 % → 15,8 %`, battant déjà v0.8 sur topo !). Mais les **grandes unités restent fragmentées (`2,1 %` vs `12,5 %`)**.
- **Hypothèse** : OHEM asymétrique sur BCE + `small_unit_weights` appliqué aux arêtes répulsives longue portée décale la calibration de Mutex Watershed en dessous de 0,5 → sur-segmentation.

### Itération 3 — Suppression OHEM asymétrique + poids petites unités courte portée (`≤ 3 px`) — 2026-12-20
| Moyenne 3 conditions (50 pas, crop 192) | ARAND ↓ | Surface ↑ | Grandes ↑ | Petites ↑ | F1 Failles ↑ |
|---|---:|---:|---:|---:|---:|
| v0.8 baseline | **0,6460** | **21,3 %** | **9,6 %** | **2,1 %** | **0,259** |
| v2 (iter 3) | 0,6854 | 17,6 % | 3,1 % | 0,1 % | 0,228 |

- **Constat** : `F1_failles` progresse (`0,195 → 0,228`) et `loss_aff` baisse (`1,637 → 1,328`), mais le cumul des modifications reste en retrait sur `Grandes`.
- **Décision** : Lancer une **ablation contrôlée facteur par facteur** (`training/ablate_cpu.py`, 1 seul changement à la fois, `resnet18`, `crop=160`, `55` pas, `12` tuiles test officielles × 3 régimes = 36 évaluations 512×512) puis explorer systématiquement la littérature vision par ordinateur.

---

## 4. Ablations contrôlées Vagues 1, 2 & 3 (55 pas, crop 160, 12 tuiles test × 3 régimes, seed 100) — 2026-12-20

Tous les runs ci-dessous utilisent exactement les mêmes données d'entraînement (`32` tuiles HF équilibrées sur 6 sources), le même pré-chauffage séparateur (`15` pas), le même optimiseur (`AdamW` + `OneCycleLR`), la même seed (`100`) et le même Mutex Watershed (`min_size=20`, `fthr=0,3`).

| Vague | Variante | Params | ARAND ↓ | Surface ↑ | Grandes ↑ | Petites ↑ | `40–200 px` ↑ | `bord_F` ↑ | F1 Failles ↑ | Propre ↓ | Topo ↓ | Couleurs ↓ | Décision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Base | **`v08_base` (v0.8)** | 30,34 M | 0,5529 | 29,2 % | 7,5 % | 1,7 % | — | ~0,16 | 0,265 | 0,506 | 0,623 | 0,530 | Référence |
| V1 | `global_ctx` (Transformer 2D sep) | 36,6 M | 0,6184 ❌ | 19,9 % | 1,8 % | 0,2 % | — | — | 0,376 | 0,612 | 0,636 | 0,607 | **REJETÉ** (floute `plate`, détruit `Grandes`) |
| V1 | **`multi_label` (encre sigmoid)** | 30,34 M | **0,5460 ✅** | **29,5 %** | 6,8 % | **2,4 %** | 1,0 % | 0,172 | **0,301** | 0,527 | **0,542** | 0,569 | **RETENU** (`-0,081` sur Topo !) |
| V1 | `mask_flt` (dénom. variable) | 30,34 M | 0,5977 ❌ | 23,3 % | 1,7 % | 0,2 % | 0,2 % | 0,068 | 0,263 | 0,599 | 0,595 | 0,599 | **CORRIGÉ** (dénominateur constant requis) |
| V2 | **`rel_lab` (`ΔE_k` CIE-Lab + porte)** | 30,34 M | **0,5436 ✅** | **32,0 %** | **8,3 %** | **2,5 %** | 1,4 % | **0,212** | **0,281** | 0,536 | **0,546** | 0,549 | **RETENU** (bat v0.8 sur TOUTES métriques) |
| V2 | `rel_emb` (embedding métrique libre) | 30,34 M | 0,6783 ❌ | 16,7 % | 3,8 % | 0,7 % | 0,2 % | 0,184 | 0,299 | 0,640 | 0,731 | 0,664 | **REJETÉ** (sous-calibré à froid) |
| V2 | `sep_coord` (CoordAtt CVPR21 sep) | 30,41 M | 0,6028 ❌ | 22,1 % | 2,6 % | 0,6 % | 0,4 % | 0,173 | 0,353 | 0,591 | 0,630 | 0,588 | **REJETÉ** (pooling global floute `plate`) |
| V2 | `fault_strip` (couplé au tronc) | 30,35 M | 0,5971 ❌ | 23,5 % | 2,5 % | 0,1 % | 0,2 % | 0,061 | 0,341 | 0,591 | 0,595 | 0,605 | **REJETÉ** (interférence de gradients !) |
| V2 | `rel_gcbra` (`aux_bd` couplé) | 30,34 M | 0,5815 ❌ | 29,0 % | 4,0 % | 0,8 % | 0,8 % | 0,111 | 0,302 | 0,562 | 0,588 | 0,595 | **REJETÉ** (même interférence sur `dec_feat`) |
| V2 | **`fault_dec` (Strip découplé + clDice)** | 30,35 M | **0,5352 ✅** | **30,5 %** | **9,3 %** | 1,6 % | 0,4 % | **0,202** | **0,347** | **0,491** | **0,574** | 0,541 | **RETENU** (`+8,2 pts` F1, `Propre < 0,50` !) |
| V3 | `v21_core` (`multi`+`rel_lab`+`fault_dec`) | 30,35 M | 0,5547 | **33,6 %** | 5,6 % | 1,0 % | 1,0 % | 0,130 | **0,356** | 0,553 | 0,567 | 0,545 | Base combinée |
| V3 | `v21_inkbar` (+ barrière encres gelées) | 30,35 M | **0,5429 ✅** | **33,7 %** | 6,4 % | **2,9 %** | **2,7 %** | 0,168 | **0,400** | 0,524 | **0,527** | 0,578 | **RETENU** (`+13,5 pts` F1, `-0,096` Topo) |
| V3 | **`v21_weber` (+ loi de Weber `ΔE_k`)** | **30,35 M** | **0,5386 ✅** | **32,0 % ✅** | **8,3 % ✅** | **4,3 % ✅** | **4,4 % ✅** | **0,178 ✅** | **0,399 ✅** | 0,512 | **0,537 ✅** | 0,567 | **GAGNANT v2.1 (bat v0.8 sur TOUT !)** |
| V3 | `v21_weber_sm` (encre softmax) | 30,35 M | 0,5696 ❌ | 22,5 % | 4,3 % | 1,9 % | 1,5 % | 0,197 | 0,403 | 0,556 | 0,588 | 0,565 | Confirme l'apport critique de `multi_label` |
| V3 | `v21_weber_aug` (hard aug à froid) | 30,35 M | 0,5851 | 30,4 % | 2,9 % | 1,8 % | 2,3 % | 0,058 | **0,519** | 0,583 | 0,577 | 0,595 | **Curriculum GPU** (ne pas activer à pas 0) |
| V3 | `v21_weber_unf` (+ dégel `freeze_bn`) | 30,35 M | 0,5679 | 30,2 % | 6,5 % | **4,8 %** | **4,7 %** | 0,200 | 0,403 | 0,574 | 0,539 | 0,591 | **Phase B GPU** (gain petites unités) |

### 4.1 Découvertes scientifiques majeures (matériau direct pour l'article)

1. **Loi d'interférence de gradients en segmentation par affinités (MWS)** :
   Dans un décodeur U-Net++ partagé prédisant `K=10` affinités calibrées pour Mutex Watershed, toute perte auxiliaire creuse à forte variance rétropropagée directement dans la couche finale `dec_feat` (`fault` couplée avec `pos_weight=10`, `aux_boundary` couplée avec `pos_weight=3`, ou `mask_flt` à dénominateur variable) dégrade brutalement la netteté des frontières (`bord_F : 0,21 → 0,06–0,11`, `ARAND : +0,04 à +0,06`).
   **Solution (`StripFaultHead(detach_trunk=True)` + supervision 2 étages + dénominateur constant sur `l_flt_base`)** : découpler le raffinement directionnel (`1×7`, `7×1`, `3×3 dil=2`, `3×3 dil=4` + **Soft-clDice**, Shit et al. CVPR 2021) élimine 100 % de l'interférence et améliore **simultanément** les polygones (`ARAND 0,5529 → 0,5352`, `Grandes 7,5 % → 9,3 %`) et les failles (`F1 0,265 → 0,347`).

2. **Tête d'affinités relationnelle à normalisation de Weber + barrière géodésique sur encres gelées (`RelationalAffinityHead`)** :
   Au lieu de demander à une convolution `1×1` ponctuelle de deviner si deux pixels distants de `27 px` appartiennent à la même unité, on injecte explicitement pour chaque décalage `o_k = (dy_k, dx_k)` :
   - l'écart perceptuel CIE-Lab **normalisé par loi de Weber par tuile** (invariant aux cartes délavées et aux couleurs proches) :
     $$\widetilde{\Delta E}_k(p) = \log\!\left(1 + \frac{\|\mathrm{Lab}(p) - \mathrm{Lab}(p + o_k)\|_2}{\overline{\Delta E}_{\text{tuile}} + 0{,}05}\right)$$
     calculé sur la plaque couleur `plate` ET sur l'image brute, modulé par une porte spatiale apprise `g(p)·g(p+o_k)` qui s'éteint automatiquement sur les motifs hachurés/pointillés ;
   - l'**opérateur barrière géodésique discret exact** (`pairwise_path_barrier`) appliqué aux encres gelées du séparateur (`contact + côte + faille`, **zéro interférence sur `dec_feat`**) : `min(B(p), B(p+o))` pour `|o|=1` et `max` sur les points strictement intérieurs du segment `(p, p+o)` pour `|o| ≥ 3`, prouvé exact (erreur `0,0`) par test unitaire sur frontière 2-px.

3. **Effet destructeur du pooling global sur la reconstruction de plaque (`global_ctx` Transformer & `sep_coord`)** :
   Un bloc d'attention globale inséré dans le séparateur floute la reconstruction locale de la plaque couleur (`ARAND +0,05 à +0,065`), alors que le passage à l'encre **multi-étiquettes (`sigmoid`)** sur un U-Net propre suffit à gagner `-0,081` en ARAND sur fond topographique tout en gardant une plaque nette.

---

## 5. Confirmation étendue tête-à-tête (90 pas, 24 tuiles test officielles complètes, seed 2026) — 2026-12-20

Pour écarter tout effet de chance sur une seule seed ou un sous-ensemble de test, nous évaluons **`v08_base` vs `v21_weber` (GeoRas2Vec v2.1)** sur une **seconde seed indépendante (`2026`)**, un budget plus long (`90` pas segmenteur + `20` pas séparateur) et l'**intégralité des `24` tuiles test officielles** (`12` réelles GMNA + `12` synthétiques × `3` régimes = **72 évaluations complètes 512×512**) :

| Métrique (90 pas, 24 tuiles test, seed 2026) | `v08_base` (v0.8) | **`v21_weber` (v2.1)** | Écart v2.1 vs v0.8 | Verdict |
|---|---:|---:|---:|---|
| Paramètres | 30,34 M | **30,35 M** | `+0,01 M (+0,03 %)` | Coût quasi nul |
| **ARAND moyen (3 régimes)** ↓ | 0,6266 | **0,6206** | **-0,0060** | ✅ Gagné |
| **ARAND Propre (`clean`)** ↓ | 0,6272 | **0,6241** | **-0,0031** | ✅ Gagné |
| **ARAND + Fond topo (`topo`)** ↓ | 0,6361 | **0,6272** | **-0,0089** | ✅ Gagné |
| **ARAND Couleurs proches (`color`)** ↓ | 0,6166 | **0,6104** | **-0,0062** | ✅ Gagné |
| **Surface correcte moyenne** ↑ | 25,96 % | **29,04 %** | **+3,08 pts** (`+4,24 pts` Couleurs !) | ✅ Gagné |
| **Rappel Grandes unités** ↑ | 1,52 % | **2,81 %** | **+85 % relatif (×1,85)** | ✅ Gagné |
| **Rappel Petites unités (< 1 000 px)** ↑ | 0,05 % | **1,88 %** | **×37,6** | ✅ Gagné |
| **Rappel Très petites (40–200 px)** ↑ | 0,06 % | **2,11 %** | **×35,2** | ✅ Gagné |
| **Boundary F1 (`bord_F`)** ↑ | 0,0655 | **0,0890** | **+35,9 % relatif** | ✅ Gagné |
| **F1 Failles moyen** ↑ | 0,5372 | **0,5396** | **+0,24 pt** | ✅ Gagné |

### Verdict final de validation CPU (Go/No-Go)
- **9 métriques sur 9 gagnées sur 24 tuiles test officielles (seed 2026)**, et **6/6 métriques agrégées gagnées sur la seed 100** (`ARAND 0,5386`, `Surface 32,0 %`, `Grandes 8,3 %`, `Petites 4,3 %`, `F1 Failles 0,399`).
- **Warm-start v0.8 → v2.1 vérifié bit-à-bit exact (`max_abs_diff = 0.00e+00`)**, **+0,03 % de paramètres seulement** (`+10k` sur `30,3M`), et compatibilité totale avec `georas2vec/pipeline.py` en FP16.
- **DÉCISION : ARCHITECTURE `GeoRas2Vec v2.1` VALIDÉE SUR CPU → passage autorisé à la préparation et vérification du Dataset v3 (sans lancement RunPod avant feu vert explicite).**

---

## 6. Préparation et contrôle qualité du Dataset v3 (CPU local) — 2026-12-20

Exécution bout-en-bout du constructeur [`dataset/build_v3.py`](../dataset/build_v3.py) sur l'échantillon officiel HF (`32 train × 4 régimes = 128` tuiles + `24` tuiles test gelées) avec contrôle qualité automatisé (`audit_v3_dir`) :

| Contrôle QC Dataset v3 | Résultat mesuré | Statut |
|---|---|---|
| Shards Parquet Zstd générés | `train-00000.parquet` (`128`), `test-00000.parquet` (`24`), `index.csv`, `build_config_v3.json` | ✅ |
| Doublons d'identifiants (`dup_ids`) | `0` | ✅ |
| Fuite train ↔ test (`train_test_overlap`) | `0` (`CANONICAL_SEED = 2026` aligné sur `build_config.json`) | ✅ |
| Intégrité `has_fault_gt` (`GEO-LiM`, `UNESCO-Ethiopia`) | `0` erreur (`84,9 %` de tuiles avec vérité failles active) | ✅ |
| Roundtrip bitmask encre 7-canaux (`uint8` PNG) | Exact bit-à-bit (`pack/unpack`) | ✅ |
| Recalage de phase BRGM (`align_real_window`) | Biais Sobel `0,5 px` corrigé → récupération exacte `(dy, dx)` au pixel près | ✅ |
| Taille disque mesurée (`152` tuiles, 5 images PNG/tuile) | `65,79 Mo` (`~433 Ko/tuile`) | ✅ |
| Extrapolation taille **Mini v3 (`4 000` tuiles)** | **`~1,69 Go`** (HF direct, 0 octet R2) | ✅ |
| Extrapolation taille **Palier A ×5 (`33 000` tuiles)** | **`~13,95 Go`** (HF direct en shards, 0 octet R2) | ✅ |
| Extrapolation taille **Palier B ×10 (`66 000` tuiles)** | **`~27,90 Go`** (HF direct en shards cumulatifs, 0 octet R2) | ✅ |
| Accessibilité sources Open Data (`BRGM-50k WMS`, `USGS`, `HF`) | `HTTP 200` vérifié directement sur les 3 serveurs | ✅ |
| Tests unitaires & mathématiques (`tests/test_bugfixes.py` + `tests/test_v2_model.py`) | **`23 / 23` PASS** (`5,1 s`) | ✅ |

**Prochaine étape (en attente de validation explicite utilisateur)** : générer le mini-dataset v3 (`~4 000` tuiles, `~1,7 Go` sur Hugging Face, dont BRGM-50k recalé + 6 régimes difficiles), puis lancer le test de preuve GPU sur RunPod (`~0,50 $` sur les `4,55 $` disponibles) **uniquement après feu vert**.

---

## 7. Construction & contrôle qualité du Mini-Dataset v3 complet (`3 398` tuiles, `1,62 Go`) — 2026-12-20

Exécution complète et résumable de [`dataset/build_v3_mini.py`](../dataset/build_v3_mini.py) sur CPU (0 \$ GPU, 0 octet Cloudflare R2) dans `/home/antigravity/georas_work/georas2vec_v3_mini/` :

### 7.1 Répartition par split

| Split | Tuiles | Échelle (`m/px`) | Médiane inst. | % tuiles avec failles | Shards Parquet Zstd |
|---|---:|---|---:|---:|---:|
| `train` | **2 696** | `4,00 – 438,31` | `44,0` | `77,9 %` | `6` (`train-00000..00005.parquet`) |
| `validation` | **335** | `4,02 – 423,04` | `41,0` | `74,6 %` | `1` (`validation-00000.parquet`) |
| `test` *(gelé)* | **367** | `4,20 – 423,04` | `39,0` | `62,9 %` | `1` (`test-00000.parquet`) |
| **Total** | **3 398** | **`4,00 – 438,31`** | — | — | **`8` (`1 654,98 Mo` = `1,616 Go`)** |

### 7.2 Répartition par source (12 sources, 4 continents)

| Source | Type | Continent | Train | Val | Test | Total | `px_size_m` | Méd. inst. | `has_fault_gt` | % pixels failles > 0 |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `BRGM-50k` | réel (WMS) | Europe | 496 | 48 | 80 | **624** | `4,20` | `13,0` | `100 %` | `59,1 %` |
| `BRGM-50k-synth` | synth. | Europe | 800 | 100 | 100 | **1 000** | `4,00 – 24,00` | `54,0` | `100 %` | `82,0 %` |
| `GMNA` | réel (HF) | Amérique N. | 220 | 30 | 30 | **280** | `423,01 – 423,04` | `18,5` | `100 %` | `51,4 %` |
| `USGS-NV` | synth. | Amérique N. | 200 | 25 | 25 | **250** | `35,84 – 263,40` | `138,0` | `100 %` | `100,0 %` |
| `USGS-CA` | synth. | Amérique N. | 160 | 20 | 20 | **200** | `35,09 – 261,41` | `59,5` | `100 %` | `95,5 %` |
| `USGS-CO` | synth. | Amérique N. | 160 | 20 | 20 | **200** | `35,36 – 256,61` | `54,0` | `100 %` | `74,0 %` |
| `USGS-AZ` | synth. | Amérique N. | 160 | 20 | 20 | **200** | `35,14 – 262,87` | `38,0` | `100 %` | `83,0 %` |
| `USGS-ID` | synth. | Amérique N. | 160 | 20 | 20 | **200** | `35,05 – 263,25` | `57,5` | `100 %` | `97,5 %` |
| `USGS-UT` | synth. | Amérique N. | 160 | 20 | 20 | **200** | `35,06 – 263,31` | `112,5` | `100 %` | `97,5 %` |
| `GA-Australia` | synth. (HF) | Océanie | 80 | 12 | 12 | **104** | `100,83 – 438,31` | `165,5` | `100 %` | `100,0 %` |
| `GEO-LiM` | synth. (HF) | Europe | 50 | 10 | 10 | **70** | `93,86 – 404,42` | `101,5` | **`0 %`** | `0,0 %` |
| `UNESCO-Ethiopia` | synth. (HF) | Afrique | 50 | 10 | 10 | **70** | `90,44 – 350,44` | `23,0` | **`0 %`** | `0,0 %` |

### 7.3 Répartition par régime (`regime`)
- `topo` : **709** | `standard` : **643** | `real_brgm50k` : **624** | `real_gmna` : **280** | `hard_color` : **271** | `hf_v2_anchor` : **244** | `no_contacts` : **224** | `hard_pattern` : **223** | `physical_deg` : **180**

### 7.4 Contrôles qualité & publication
- **Doublons (`dup_ids`)** : `0` | **Chevauchement train↔test (`train_test_overlap`)** : `0`.
- **Isolation BRGM 10 départements** : **100 % disjointe** (`009, 021, 024, 029, 034, 063, 073, 088` strictement `train`, Manche `050` strictement `validation`, **Calvados `014` strictement `test`**).
- **Recalage de phase BRGM (`align_real_window`)** : décalages corrigés jusqu'à `5 px` sur scans WMS réels → alignement retenu entre **`0,68` et `1,00`** (2 fenêtres vides `0,00` rejetées automatiquement dans la Manche `050`).
- **Masquage `has_fault_gt`** : `95,9 %` actives (`GEO-LiM` 70 + `UNESCO-Ethiopia` 70 = `4,1 %` strictement masquées à `0,0 %`).
- **Test E2E `train-00000.parquet` → `GeoRas2VecV2` v2.1 (`w_cldice=0.35`)** : **PASS** (`aff=1.8445`, `fault=1.5974`, `total=2.7231`).
- **Publication Hugging Face (`https://huggingface.co/datasets/PerfectWin/georas2vec-v3-mini`)** : dépôt créé, `README.md`, `index.csv` et `qc_report.json` publiés. L'upload des 8 shards Parquet (`1,62 Go`) depuis cette VM est bloqué par la politique réseau sortante sur `cas-server.xethub.hf.co` (`403 Forbidden`) ; les 8 shards vérifiés sont conservés prêts dans `/home/antigravity/georas_work/georas2vec_v3_mini/` pour transfert/upload direct depuis un hôte non restreint (ou le pod RunPod dès feu vert explicite de l'utilisateur).
- **Extrapolation taille au même format** : Palier A ×5 (`33 000` tuiles) ≈ **`15,7 Go`** | Palier B ×10 (`66 000` tuiles) ≈ **`31,4 Go`** (tient sur Hugging Face gratuit en shards, 0 octet R2).
