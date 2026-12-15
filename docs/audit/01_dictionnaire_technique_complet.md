# Dictionnaire Technique Complet — GeoRas2Vec (v0.8.0)

> **Dépôt audité** : `PerfectWin7777/georas2vec` (commit `9d93dc3`, version `0.8.0`, licence code Apache-2.0, poids/dataset CC BY-SA 4.0)
> **Volume de code** : 5 086 lignes Python réparties sur 44 fichiers `.py`, 2 styles QML (`.xml`), 8 notebooks Kaggle (`.ipynb`) et 1 exemple CSV.

---

## 1. Vue d'ensemble des 7 modèles embarqués (Hugging Face)

Déclarés dans [`assets.py`](../../georas2vec/assets.py#L8-L18) (`PerfectWin/georas2vec-model`, révision par défaut `v0.8`) :

| Clé `FILES` | Fichier | Architecture / Algorithme | Rôle exact | Poids / Taille estimée |
|---|---|---|---|---|
| `weights` | `best_fp16.pt` | `GeoRas2VecNet` : U-Net (ResNet-34) séparateur figé + U-Net++ (EfficientNet-B4) 16 canaux → 11 sorties | Séparation de couches (plaque couleur + 7 encres) puis affinités multi-distances (10 décalages) + probabilité de faille | ~85–95 Mo (FP16) |
| `code_reader` | `code_reader.pt` | `CRNN` (7 blocs Conv2D-BN-ReLU + BiLSTM 2 couches 128×2 + CTC, 65 classes) | Lecture des codes géologiques spéciaux (`Є`, `Ʀ`, `ℙ`, exposants, petites capitales) vers code canonique | ~5 Mo |
| `swatch_encoder` | `swatch_enc.pt` | `Enc` (CNN 5 couches 6→32→64→128 + GAP + concat moyenne/écart-type RGB → projection L2-normalisée dim 96, InfoNCE τ=0.07) | Empreinte couleur + motif des cases de légende et morceaux de polygones | ~0,6 Mo |
| `naming` | `naming_model.pkl` | `HistGradientBoostingClassifier` (scikit-learn 1.9.1, 22 features) | Score l'appartenance d'un mot OCR à chaque polygone candidat dans un rayon de 110 px | < 1 Mo |
| `ranker` | `legend_ranker_sw.pkl` | `HistGradientBoostingClassifier` (25 features : couleur + OCR + encre + lectures internes + `sw_sim/sw_rank/sw_gap`) | Classement final `(polygone, code)` et probabilité de confiance (seuil sûr ≥ 0,80) | < 1 Mo |
| `water` | `water_model.pkl` | `HistGradientBoostingClassifier` (20 features couleur, forme, bord, mots non-codes) | Détection des zones sans unité géologique (mer, lac, glace, hors-carte ; seuil ≥ 0,90) | < 1 Mo |
| `propagation` | `prop_model.pkl` | `HistGradientBoostingClassifier` (12 ou 15 features distance signature Lab + distance spatiale) | Décide si un polygone non nommé peut hériter du code de l'ancre la plus proche en couleur/motif (seuil ≥ 0,80) | < 1 Mo |

---

## 2. Dictionnaire exhaustif du package cœur (`georas2vec/`)

### 2.1 [`georas2vec/__init__.py`](../../georas2vec/__init__.py)
- **`_HERE`** : chemin absolu du dossier `georas2vec/`, inséré dans `sys.path[0]` à l'import (effet de bord global permettant les imports plats `import pipeline`, `import naming_model`).
- **`__version__`** : `"0.8.0"`.
- Exporte **`fetch_assets`**.

### 2.2 [`georas2vec/assets.py`](../../georas2vec/assets.py)
- **Constantes** :
  - `REPO_ID` (défaut `"PerfectWin/georas2vec-model"`, env `GEORAS2VEC_REPO`)
  - `REVISION` (défaut `"v0.8"`, env `GEORAS2VEC_REVISION`)
  - `FILES` : dictionnaire des 7 rôles → noms de fichiers.
- **Fonctions** :
  - `fetch_assets(folder=None)` : résout le dossier local (`folder` ou env `GEORAS2VEC_ASSETS`) ou télécharge via `huggingface_hub.hf_hub_download`. Lève `FileNotFoundError` si un des 7 fichiers manque en mode hors-ligne.

### 2.3 [`georas2vec/separator.py`](../../georas2vec/separator.py)
- **Constantes** : `NCLS = 7`, `CLASSES = ["none", "contact", "coastline", "fault", "text", "other_line", "topographic"]`.
- **Classe [`Separator(nn.Module)`](../../georas2vec/separator.py#L17-L26)** :
  - `__init__(self, encoder="resnet34", pretrained=False)` : `smp.Unet(encoder, in_channels=3, classes=10)`.
  - `forward(self, x8)` : entrée `uint8` `(B, 3, H, W)` multiples de 32 ; normalise `(x/255 - 0.5)/0.25` ; renvoie `(plate, logits_ink)` où `plate = (x + tanh(o[:, :3])).clamp(0, 1)` (prédiction résiduelle de la plaque sans encre).

### 2.4 [`georas2vec/gc_model.py`](../../georas2vec/gc_model.py)
- **Constantes** :
  - `CFG` : `arch="unetpp"`, `encoder="efficientnet-b4"`, `input="rgb+lab"`, `offsets=[(1,0),(0,1),(3,0),(0,3),(9,0),(0,9),(9,9),(9,-9),(27,0),(0,27)]` (`K=10`, dont `n_short=2` arêtes attractives et 8 arêtes répulsives), `mws_stride=1`, `mws_min_size=40`, `tile=512`.
  - `OFFSETS`, `N_SHORT`, `K` : raccourcis mutables (attention : mis à jour globalement dans `pipeline.load_model`).
- **Fonctions** :
  - `fill_holes(inst)` : labellise chaque composante connexe de `inst == 0` comme une région distincte (pour calculer des affinités valides partout).
  - `affinity_targets(inst)` : génère les `K` cartes cibles d'affinité binaires `a == b` et leur masque de validité.
  - `_find(parent, x)` *(Numba `@njit`)* : Union-Find avec compression de chemin par halving.
  - `_mws_core(n, u, v, rep)` *(Numba `@njit`)* : algorithme **Mutex Watershed** exact en temps quasi-linéaire — traite les arêtes triées par poids décroissant, maintient une liste chaînée de contraintes mutex par composante, bloque les fusions incompatibles.
  - `mutex_watershed(aff, stride=1, min_size=40)` : construit le graphe des `K` décalages (attractifs `k < 2`, répulsifs `1 - aff` pour `k >= 2`), trie avec `np.argsort(-w, kind="stable")`, exécute `_mws_core`, puis absorbe les régions `< min_size` par transformée de distance euclidienne (`distance_transform_edt`).
  - `rgb2lab(x)` : conversion sRGB `[0,1]` → CIE-Lab normalisé `(L/50 - 1, a/64, b/64)` en PyTorch (illuminant D65).
- **Classe [`GeoRas2VecNet(nn.Module)`](../../georas2vec/gc_model.py#L109-L135)** :
  - Buffers `mean`/`std` ImageNet. Instancie `self.sep = Separator()` si `cfg.get("sep")` (v0.8, 16 canaux d'entrée : 3 RGB norm + 3 Lab norm + 3 plaque norm + 7 probas softmax d'encre) sinon 6 canaux (v0.7).
  - `forward(self, x8)` : désactive l'autocast FP16 pendant la conversion RGB→Lab et l'appel à `self.sep` (sous `torch.no_grad()`), puis passe dans `smp.UnetPlusPlus` (sorties : `K+1 = 11` canaux logits).

### 2.5 [`georas2vec/fault_seg.py`](../../georas2vec/fault_seg.py)
- **`segments(pf, thr=0.15, close=1, min_px=6)`** : seuille la carte de probabilité de failles `pf > thr`, ferme les micro-coupures (`binary_closing` 3×3), squelettise (`skimage.morphology.skeletonize`), détecte les jonctions (`nb >= 3`), découpe le squelette aux jonctions, parcourt chaque branche en 8-connexité (priorité aux pas cardinaux), filtre `< min_px`, et raccroche les extrémités aux centroïdes des jonctions dans une fenêtre 7×7.

### 2.6 [`georas2vec/code_reader.py`](../../georas2vec/code_reader.py)
- **Constantes** : `FONTS` (5 polices Linux système), `CHARS` (64 caractères `A-Za-z0-9*?`), `IDX` (1..64, `0` = blanc CTC), `H=32`, `WMAX=192`, `SUP`/`UNSUP` (tables Unicode exposants `⁰-⁹`).
- **Fonctions** :
  - `canon(code)` : convertit exposants Unicode en chiffres et supprime les espaces.
  - `printed(code, rng)` : *(utilitaire synthétique non appelé par `render`)* remplace `CA→Є`, `TR→Ʀ`, `IP→ℙ`, `PZ→Pz`, exposants et petites capitales `ʟ`/`ᴇ`.
  - `random_code(rng)` : génère des codes géologiques aléatoires de style USGS (préfixe + ère + 0..4 suffixes + `*`).
  - `tokens(code, rng)` : convertit un code canonique en jetons typographiques `(texte, échelle, dy, chevauchement)` simulant `Є/€`, `T+R` superposés ou `Ʀ`, `Pz/Mz`, `ℙ`, exposants et petites capitales.
  - `render(code, rng)` : rend une image synthétique RGB du code avec fond coloré, motifs aléatoires (points, triangles, traits, taches), cadre optionnel, rotation ±3°, flou gaussien, bruit gaussien et compression JPEG 40–90.
  - `to_tensor(im)` : redimensionne à `H=32` (largeur max `192`), remplit à droite en blanc `(1.0)`.
  - `decode(logits)` : décodage CTC glouton (argmax, suppression des doublons consécutifs et du blanc `0`).
- **Classes** :
  - [`CRNN(nn.Module)`](../../georas2vec/code_reader.py#L141-L152) : CNN 7 couches (réduit `H: 32→1`, `W: 192→48`) + BiLSTM 2 couches (`256→256`) + FC (`256→65`).
  - [`Reader`](../../georas2vec/code_reader.py#L167-L178) : charge les poids sur CPU ; `read(images)` renvoie `[(code, confiance_moyenne_max_softmax), ...]`.

### 2.7 [`georas2vec/legend_reader.py`](../../georas2vec/legend_reader.py)
- **`find_swatches(rgb, min_w=30, max_w=400, min_h=18, max_h=160)`** : détecte les cases de légende rectangulaires comme composantes connexes 4-voisines de pixels non noirs (`rgb.max(2) >= 110`), ratio `1.2 ≤ w/h ≤ 5.0`, taux de remplissage `≥ 0.55`, entourées à `≥ 60 %` par un anneau sombre de 1 px.
- **`clean_code(t)`** : nettoie un texte EasyOCR (`| → l`, filtre regex).
- **`read_codes(rgb, S, reader, mag=3, log=None)`** : agrandit chaque case ×3 et lit le texte interne via EasyOCR (v1, utilisé par `read_legend` CLI).
- **`swatch_colours(rgb, S)`** : calcule la couleur hexadécimale médiane hors pixels sombres.
- **`read_legend_v2(rgb, code_reader)`** : chaîne v0.7/v0.8 utilisée par `vectorize.py` : `find_swatches` → `code_reader.read` → calcul `couleur_hex`, `feat` (12D Lab), `swatch` (`32×64` nettoyée), déduplication par `code` en gardant la meilleure confiance.
- **`read_legend(rgb, reader=None)`** : version CLI basée sur EasyOCR seul.

### 2.8 [`georas2vec/leader.py`](../../georas2vec/leader.py)
- **`prepare(reg)`** : calcule et met en cache dans `reg` le masque `lead_dark` (`lum < 100` et saturation `< 70`) et `lead_mask` (hors frontières de polygones dilatées 1 px et hors failles dilatées 3 px).
- **`trace(reg, wd, max_len=160, gap=6)`** : autour de la boîte englobante du mot (`±14 px`), extrait les composantes connexes sombres fines et rectilignes touchant presque la boîte (`dist ≤ 2.5 px`, valeur propre principale `≥ 9`, résidu P90 `≤ 1.3 px`), prolonge le rayon pas à pas en tolérant `gap=6 px` de coupure, avance de 2 px dans le polygone cible, renvoie `[(ty, tx, longueur), ...]`.

### 2.9 [`georas2vec/naming_model.py`](../../georas2vec/naming_model.py)
- **Constantes & état global** : `RADIUS = 110`, `VOCAB`, `VSET`, `_FLAT`, `_CANON`, `SUP`, `FEATS` (22 caractéristiques). *(Attention : lit `naming_cache/vocab.pkl` à l'import si présent).*
- **Fonctions** :
  - `_flat_keys(code)` : génère les variantes OCR probables d'un code (exposant supprimé/aplati, `l→L/I/1`, `e→E`, `TR→R/Tr`, `*` retiré).
  - `canon_lookup(c)` : associe un code canonique lu par `CRNN` au code exact du vocabulaire légende.
  - `set_vocab(codes)` : réinitialise les globals `VOCAB`, `VSET`, `_FLAT`, `_CANON`.
  - `to_codes(txt)` / `to_code(txt)` : normalise un texte OCR (`[^A-Za-z0-9€Є⁰-⁹]` supprimé), cherche correspondance exacte (`1.0`), variantes (`0.90`/`0.85`), ou `difflib.get_close_matches(..., cutoff=0.75)` (`0.75`).
  - `candidates(reg, wd)` : génère les 22 features par polygone candidat dans `±110 px` (distances centre/boîte, recouvrement hors encre, rayon inscrit par EDT, profil sombre droit boîte→polygone, limites croisées, traits de rappel `leader.trace`, taille texte, confiance OCR).
  - `assign(D, score)` : résolution itérative (max 4 passes) des conflits « un seul code par polygone » ; un mot perdant passe à son candidat suivant si `score > 0.15`.
  - `load_region(f)`, `build(files)`, `report(D, choice, title)` + bloc `__main__` : entraînement et évaluation de `naming_model.pkl`.

### 2.10 [`georas2vec/swatch_match.py`](../../georas2vec/swatch_match.py)
- **Constantes** : `PH = 32`, `PW = 64` (exécute `torch.set_num_threads(4)` à l'import).
- **Classe [`Enc(nn.Module)`](../../georas2vec/swatch_match.py#L61-L71)** : CNN léger prenant `[x, x - mean(x)]` (6 canaux) → vecteur 128D + concat `[mean, std]` (6D) → linéaire `134→96` → normalisation L2.
- **Fonctions** :
  - `swatch_image(crop)` : efface les pixels sombres (`max < 110`, dilatés 2 px) en les remplaçant par la médiane des pixels clairs, puis redimensionne en `64×32`.
  - `embed_images(enc, imgs, bs=512)` : inférence par lots CPU.
  - `poly_embeddings(enc, rgb, inst, ids, n=3, seed=0)` : tire jusqu'à `n=3` pixels par polygone, découpe une fenêtre `64×128` autour de chaque pixel, redimensionne en `32×64`, moyenne les embeddings L2-normalisés.
  - `load_encoder(path)`, `tens(a)`, `augment(x)`, `legend_swatches()`, `poly_patches(...)` + bloc `__main__` (entraînement InfoNCE sur 3 000 pas, `tau=0.07`, batch 128).

### 2.11 [`georas2vec/water.py`](../../georas2vec/water.py)
- **`WFEATS`** : 20 features (`L, a, b, Lc, ac, bc, Lf, af, bf, sL, sa, sb, log_aire, blanc, bleu, chroma, bord, n_mots, n_mots_codes, compacite`).
- **`region_feats(rgb, lab, words=None, codes_vocab=None)`** : calcule les 20 descripteurs par polygone (`codes_vocab` est accepté en argument mais inutilisé dans le corps).

### 2.12 [`georas2vec/propagate.py`](../../georas2vec/propagate.py)
- **Constantes** : `PFEATS` (12 features), `PFEATS_LEG` (15 features), `WHITE_L=94.0`, `WHITE_C=4.0`, `ANCHOR_SRC="code lu sur la carte"`, `RADIUS=2048.0`.
- **Fonctions** :
  - `features(P, F, anchor, exclude=None, min_area=40, chunk=1500, legend_feats=None)` : pour chaque polygone `≥ 40 px`, calcule la distance euclidienne dans l'espace des signatures 12D (`swatch_features`) vers toutes les ancres par blocs de 1 500, extrait le 1er et 2e meilleur code (`d1`, `d2`, `ratio`), le nombre d'ancres (`n_anc1`), les distances spatiales normalisées (`dist_xy1`, `dist_xy_c1`, `n_near_c1`), la cohérence avec le ranker (`rank_top_eq`, `rank_conf`), et les écarts `dL`/`dab`.
  - `propagate(P, F, model, thr=None, legend_feats=None)` : propage le code `c1` aux polygones non nommés (hors eau et hors zones blanches papier/glace) si `p >= thr` (défaut `0.8`), et rétrograde en suggestion les anciens noms issus uniquement de `"couleur de la légende"` si `p < thr`.
  - `clean_anchors(F, anchor, ratio=0.5, min_support=3)` : *(définie mais jamais appelée dans `pipeline.py`)* détecte et corrige/supprime les ancres aberrantes en couleur.

### 2.13 [`georas2vec/pipeline.py`](../../georas2vec/pipeline.py)
Orchestrateur central (661 lignes) divisé en 6 étapes :
- **Constantes & EnvVars** : `SMOOTH_PX=1.0`, `FAULT_THR=0.2`, `MWS_MIN=20`, `MWS_BETA=1.0`, `INFER_SCALE` (`GEORAS2VEC_SCALE=1.5`), `INFER_FUSE` (`GEORAS2VEC_FUSE=1`), `FAULT_LINE_THR=0.05`, `OCR_ALLOW` (`GEORAS2VEC_OCR_ALLOW=1`), `READ_CONF=0.6`, `SWATCH_ENC=None`, `CODE_READER=None`, `SLIVER_PX=200`, `WATER_THR=0.9`, `LANG` (`GEORAS2VEC_LANG="en"`), `BLOCK` (`GEORAS2VEC_BLOCK=2048`), `LAST={}` (cache global d'inspection), `OUT_NAMES`, `QML_UNITS`, `QML_FAULTS`.
- **Étape 1–2 (Inférence & Segmentation)** : `load_model`, `_run`, `_tta` (4 miroirs avec ré-indexation exacte des offsets), `infer` (fenêtres glissantes 512×512 pas 384 avec fenêtre de Hann), `mws`, `segment_scale`, `segment` (intersection des partitions ×1.0 et ×1.5 + `remove_small`).
- **Étape 3 (Vectorisation)** : `vectorize_units` (extraction `rasterio.features.shapes` → nœudage topologique `shapely.node` → `polygonize` → `coverage_simplify` sans trous ni recouvrements → `dissolve` + `make_valid`), `vectorize_faults`.
- **Étape 4 (OCR)** : `code_alphabet`, `read_text` (fenêtres 1024×1024 recouvrement 96 px, `mag_ratio=2.0`), `reread_codes` (relecture via `CRNN`).
- **Étape 5 (Nommage, Eau, Propagation & Nettoyage)** : `swatch_features` (vecteur 12D Lab : médiane globale, médiane moitié claire, médiane moitié sombre, écart-type / 4), `ocr_candidates`, `word_ink`, `inside_reads`, `rank_pairs`, `add_swatch_feats`, `name_polygons`, `poly_signatures`, `propagate_codes`, `merge_same_code` (Union-Find des polygones adjacents de même code), `merge_slivers` (fusion des polygones non nommés `< 200 px` vers le voisin à plus longue frontière), `absorb_slivers` *(jamais appelée)*, `mark_water`.
- **Étape 6 (Export & Exécution)** : `clean_age`, `export_gpkg` (écrit les 3 couches + table `layer_styles` QGIS + enregistrement `gpkg_contents`), `analyse_blocks` (découpe en blocs 2048×2048 sans chevauchement), `finish`, `run`.

### 2.14 [`georas2vec/seg_eval.py`](../../georas2vec/seg_eval.py)
- **`mws(aff, min_size=40, beta=1.0, sigma=0.0)`**, **`remove_small(lab, min_size)`**, **`mode_filter(lab, r=1, passes=1)`**, **`boundary_f(gt, pred, tol=1)`**, **`metrics(pred, pf, inst, flt, fthr=0.5)`** (ARAND, VI split/merge, boundary F1, rappel unités ≥ 1000 px / < 1000 px / < 200 px, surface correcte, TP/FP/FN failles tolérance 2 px), **`VARIANTS`** (28 presets), `run_one`, `summarize`.

---

## 3. Scripts utilisateur, tests et construction de données

| Fichier | Rôle | Fonctions / Points clés |
|---|---|---|
| [`scripts/vectorize.py`](../../scripts/vectorize.py) | CLI principale (`raster legend out`) | `load_legend`, lecture auto par `--legend-box` ou image, `--save-legend`, `--assets`, `--lang`, `--tta`. Monkey-patche `PL.read_text` pour injecter `PL.reread_codes`. |
| [`tests/qgis_check.py`](../../tests/qgis_check.py) | Validation PyQGIS 3.34 headless | Vérifie validité OGR, chargement auto QML, SCR, 0 géométries invalides, 0 chevauchements (`|Σaire - aire(union)|/aire(union) < 1e-6`), rendu PNG coloré et sauvegarde `.qgz`. |
| [`dataset/build_tiles.py`](../../dataset/build_tiles.py) | Générateur du dataset (réel + synthétique) | Chargeurs `load_gmna`, `load_geolim`, `load_ethiopia`, `load_australia`, `load_usgs_state` ; `Source`, `BlockSplit`, `generalize`, `render_map(layers=True/False)`, `synth_tile`, `real_tiles`, `ShardWriter` (Parquet Zstd + métadonnées HF), `decode`. |
| [`training/train.py`](../../training/train.py) | Entraînement v0.7 U-Net++ EffNet-B4 | `TrainSet` (35 % réel / 65 % synthétique, `color_aug`), `loss_fn` (BCE + Dice coupures + 0.5×(BCE pos_weight=10 + Dice) failles), EMA 0.999, OneCycleLR, export FP16. |
| [`training/brgm_tiles.py`](../../training/brgm_tiles.py) | Extraction tuiles BRGM 1:50k (WMS + BD Charm-50) | `layers`, `windows`, `fetch` (WMS `SCAN_D_GEOL50`), `labels`, `alignment` (seuil ≥ 0.55), `build`. |
| [`training/topo_aug.py`](../../training/topo_aug.py) | Augmentation fond topographique procédural | `topo_overlay` (courbes de niveau, parcelles/haies, routes, chemins, villages, toponymes, points cotés, quadrillage), `restyle_faults`. |
| [`training/build_layers.py`](../../training/build_layers.py) | Dataset paires exactes `(image, plate, ink)` | Appelle `build_tiles.synth_tile(..., layers=True)` + `topo_aug.topo_overlay` (p=0.5, classe 6). |
| [`training/separator.py`](../../training/separator.py) & [`training/train_separator.py`](../../training/train_separator.py) | Prototype séparateur (ResNet-18 CPU) | `Separator`, `pad32`, `separate`, `clean` ; perte `10×L1_pondérée_encre + CrossEntropy_pondérée`. |
| [`training/train_code_reader.py`](../../training/train_code_reader.py) | Entraînement CRNN + CTC | 14 000 pas, batch 64, 100 % synthétique (60 % GMNA, 15 % autres, 25 % aléatoire). |
| [`training/usgs_cmp.py`](../../training/usgs_cmp.py) & [`training/brgm_test.py`](../../training/brgm_test.py) | Benchmarks gelés officiels | Évaluent la chaîne publiée (fusion multi-échelle + failles vectorisées) sur 78 tuiles USGS et 3 fenêtres BRGM Calvados. |
| `training/eval/*.py` (18 scripts) | Bancs d'évaluation & entraînement méta-modèles | `prop_train.py`, `rank_swatch.py`, `water_train.py`, `usgs_diag.py`, `small_diag.py`, `split_post.py`, `fault_bench.py`, `scale_bench.py`, `fuse_bench.py`, `e2e_real.py`, `e2e_region.py`, `e2e_zone.py`, `naming_bench.py`, `naming_eval.py`, `naming_v08_test.py`, `bench_auto.py`, `prop_cache.py`, `seg_cache.py`. |
| `training/kaggle/*.ipynb` (8 notebooks) | Expériences GPU Kaggle T4 | `georas2vec-layers.ipynb` (v0.8 publiée), `georas2vec-refine.ipynb` (affinage BRGM), `-joint`, `-ft07`, `-seed`, `-film`, `-film2`, `-mix-test`. |

---

## 4. Dépendances techniques (`requirements.txt` vs réelles)

| Bibliothèque | `requirements.txt` | Usage réel & remarques critiques |
|---|---|---|
| `torch` | `>=2.2` | Inférence & entraînement (CPU uniquement dans `pipeline.py` !). |
| `segmentation-models-pytorch` | `==0.6.0` | U-Net (ResNet-34) + U-Net++ (EfficientNet-B4). |
| `timm` | `==1.0.31` | Backbones de `smp`. |
| `numba` | `>=0.60` | Compilation JIT de `_mws_core` (latence de 1re compilation ~3–6 s). |
| `scikit-learn` | `==1.9.1` | **Pin exact imposé par `pickle`** : tout changement de version casse les 4 `.pkl` ! |
| `easyocr` | `==1.7.2` | Détection + OCR texte sur la carte (lent sur CPU, anglais uniquement). |
| `rasterio`, `geopandas`, `shapely` | `>=1.4`, `>=1.0`, `>=2.0` | Lecture GeoTIFF, topologie `coverage_simplify` (requiert Shapely ≥ 2.0 + GEOS ≥ 3.12), export GPKG. |
| `numpy`, `scipy`, `pandas`, `scikit-image` | non pinnés / `>=0.24` | Traitement d'image, Lab, morphologie, EDT, squelettisation. |
| `huggingface_hub` | `>=0.24` | Téléchargement des poids. |
| **Absentes de `requirements.txt`** | *(manquantes)* | **`Pillow`** (importée directement par `vectorize.py`, `code_reader.py`, `legend_reader.py`, `swatch_match.py`, `build_tiles.py`), **`pyarrow`** & **`datasets`** (training/dataset), **`opencv-python`** (`usgs_diag.py`), **`matplotlib`** (`build_tiles.py`, `train.py`), **`qgis`** (`tests/qgis_check.py`). |
