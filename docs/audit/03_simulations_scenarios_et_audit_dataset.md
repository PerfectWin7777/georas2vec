# Simulations de Scénarios & Audit Complet du Dataset — GeoRas2Vec

---

## Partie A — Simulations de scénarios (en projection et en service)

Chaque scénario ci-dessous est analysé en suivant ligne par ligne l'exécution réelle du pipeline v0.8 (`vectorize.py` → `pipeline.py` → sous-modules) et confronté aux résultats mesurés et aux vérifications exécutées sur le code.

### 1. Scénarios nominaux (fonctionnement attendu)

| Scénario | Entrée | Comportement réel du modèle | Score / Verdict |
|---|---|---|---|
| **S1.1 — Carte petit-échelle propre + CSV légende avec boîtes** | Extrait carré `2048×2048` USGS GMNA (300 dpi, SCR métrique) + `legende.csv` (`x0,y0,x1,y1`) | Segmentation ×1.0 + ×1.5 très précise, 0 chevauchement topologique, OCR + `code_reader` lisent les codes, propagation étend les noms. | **Succès élevé** : 93,4 % grandes unités, 98,2 % aire, F1 failles 0,78, ~70 % aire nommée juste (93,7 % précision). Temps ~3 min CPU. |
| **S1.2 — Carte petit-échelle + fond topo synthétique** | Extrait `2048×2048` avec courbes de niveau, routes, toponymes | Le séparateur v0.8 extrait la plaque couleur propre et empêche le segmenteur de découper le long des routes. | **Succès** : 96,8 % aire, F1 failles 0,79 (gain majeur vs v0.7 à 73,7 % / 0,44). |

### 2. Scénarios complexes (chaînes multi-étapes & géométries difficiles)

| Scénario | Difficulté | Où le modèle échoue / dégrade | Cause racine & amélioration |
|---|---|---|---|
| **S2.1 — Carte géologique détaillée 1:50 000 (BRGM) avec filons, lentilles étroites et failles fines** | Petites unités (< 1 000 px), fond topo IGN dense, failles identiques aux routes | **54,2 % des petites unités sont ratées** (48 % fusionnées avec un voisin pourtant bien distinct : ΔE médian = 28,5) ; **F1 failles = 0,45** ; `merge_slivers` absorbe encore les petites unités `< 200 px` non nommées ; codes BRGM (`b2Cg`, `O_Ey`, `C3-4`, `γ3`) ratés par `to_codes` et `CRNN`. | 1) Vérité terrain BRGM mal alignée sur petites unités ; 2) `merge_slivers` sans garde-fou ΔE ; 3) alphabet `CRNN`/`to_codes` trop restrictif. → Remplacer `merge_slivers` par `absorb_slivers` sur la plaque couleur ; entraîner séparateur + segmenteur conjointement avec perte robuste au désalignement. |
| **S2.2 — Chaîne complète 100 % automatique avec planche de légende imprimée (850 entrées)** | Détection de 850 cases, lecture codes spéciaux, discrimination de teintes très proches | L'aire correctement nommée **chute à 37,5 %** (de 11,6 % à 69,0 % selon la zone) ; `swatch_enc` ne sépare pas bien les centaines de nuances proches et `poly_embeddings` contamine les petits polygones avec leurs voisins. | 1) Patches `64×128` non masqués ; 2) aucune normalisation colorimétrique carte↔légende (dérive de scan entre la feuille et la planche de légende !) ; 3) pas de raisonnement global par graphe. |
| **S2.3 — Petite unité étiquetée par un trait de rappel courbe ou traversant un contact/texte** | Trait de rappel long (> 160 px), courbe ou brisé par un fond topo | `leader.trace()` **rejette** tout trait courbe (test PCA `percentile(res, 90) > 1.3`), tout trait > 160 px, et tout trait masqué par une coupure > 6 px ou non noir (`lum < 100`). | Détecteur purement géométrique rectiligne. → Utiliser la couche `ink == text/leader` du séparateur + suivi de courbe (path tracing / graphe squelette). |

### 3. Scénarios imprévus (hors distribution du dataset)

| Scénario | Situation absente du dataset | Comportement réel | Cause & remède |
|---|---|---|---|
| **S3.1 — Carte géologique africaine / asiatique / sud-américaine (ex. Cameroun, Maroc, Japon, Brésil)** | Codes grecs (`γ`, `β`, `μ`, `ξ`), tirets (`P2-3`), cyrillique/CJK, ou légendes sans bordure noire / carrées (`w/h ≈ 1.0`) | `find_swatches` retourne **0 case** (filtre `1.2 ≤ w/h ≤ 5.0` et anneau sombre ≥ 60 %) ; `to_codes` efface les lettres grecques (`β → ""`) ; EasyOCR anglais ne lit pas les scripts non latins. | Filtres géométriques et regex codés en dur pour l'USGS. → Détecteur de légende appris (YOLO/RT-DETR layout) + OCR multilingue/Unicode + alphabet extensible dynamiquement depuis la légende. |
| **S3.2 — Scan historique plié, jauni, incliné, avec ombrage relief (hillshade) ou tampon/annotation manuscrite** | Dégradations absentes de `build_tiles.py` | Les plis sombres sont détectés comme **failles** ou **contacts** ; le hillshade fait varier `L*` au sein d'une même unité → sur-segmentation ou échec de propagation Lab ; les marges/cartouches hors-carte sont vectorisés en faux polygones géologiques. | `build_tiles.py` ne simule ni plis, ni ombrage topographique, ni marge de carte. → Détecteur de cadre cartographique (neatline) + augmentations réalistes (hillshade, plis, taches, dégradés d'éclairage). |
| **S3.3 — Raster GeoTIFF 1-bande palettisé, 16-bit ou en degrés WGS 84 (`EPSG:4326`)** | Format SIG standard hors RGB uint8 métrique | **Crash immédiat** (`s.read([1,2,3])`) sur 1-bande ; couleurs corrompues en 16-bit ; `area_km2 = 0.000` et `longueur_km = 0.00` en `EPSG:4326`. | Absence de normalisation d'entrée raster et de calcul géodésique (`pyproj.Geod` ou projection locale métrique). |

### 4. Scénarios contradictoires (informations incompatibles)

| Scénario | Contradiction | Comportement réel | Risque / Remède |
|---|---|---|---|
| **S4.1 — Deux étiquettes différentes dans un même polygone fusionné par erreur** | Ex. `K` et `lK` lus à l'intérieur d'un même polygone (sous-segmentation) | `naming_model.assign()` garde **un seul code** (meilleur score) et pousse l'autre étiquette sur un polygone voisin (faux nom !) au lieu de **re-découper** le polygone ! | Le nommage ne rétroagit jamais sur la segmentation. → **Rétroaction sémantique** : 2 ancres sûres incompatibles dans un même polygone doivent déclencher une re-segmentation guidée par graines (seeded watershed / plate color split). |
| **S4.2 — Code lu sur la carte contredisant fortement la couleur de la légende** | Erreur OCR (`J` lu au lieu de `T`) ou dérive couleur du scan | Le `ranker` tranche par compromis GBDT ; si le score OCR est fort, une ancre erronée peut être créée et **se propager** à d'autres polygones car `clean_anchors()` n'est **pas appelée** dans `pipeline.py` ! | Brancher et améliorer `clean_anchors()` avant propagation, et vérifier la cohérence globale couleur↔code sur toute la feuille. |
| **S4.3 — Légende incomplète (codes présents sur la carte mais absents de `legende.csv`)** | L'utilisateur oublie 10 codes dans son CSV | `OCR_ALLOW` restreint l'alphabet ; `to_codes()` retourne `[]` ; ces polygones restent non identifiés et ne sont même pas signalés comme « code lu hors légende ». | Conserver `texte_lu_brut` même hors vocabulaire et ajouter une alerte `source = "code lu absent de la légende"`. |
| **S4.4 — Même code imprimé dans deux cases de légende différentes (ex. terre vs mer, ou faciès)** | Ex. `TQ` présent 2 fois dans la planche de légende | `legend_reader.py:97` fait `.drop_duplicates("code")` et **jette la 2e case** (et sa couleur/motif !), créant un conflit couleur sur la moitié des polygones `TQ`. | Autoriser plusieurs swatches par code (`code` + `swatch_id`) dans la table légende et le ranker. |

### 5. Scénarios de longue durée / grandes cartes (maintien du contexte)

| Scénario | Échelle | Comportement réel | Cause & remède |
|---|---|---|---|
| **S5.1 — Feuille complète haute résolution `15 000 × 12 000 px` (ex. scan 1:50 000 complet)** | 48 blocs de `2048×2048` (dont 13 blocs de bord non carrés) | 1) **Crash garanti** sur les blocs du bord droit (`H > W`, ex. `2048 × 664`) via `naming_model.py:104` ! 2) **Perte totale des étiquettes** sur les blocs du bord inférieur (`W > H`, ex. `1760 × 2048` pour `x ≥ 1760`). 3) **Coutures droites** tous les 2048 px sur toutes les unités non nommées. 4) **Textes et traits de rappel coupés** aux frontières de blocs. 5) Temps d'exécution **~2h30 sur CPU** et pic RAM élevé (`s.read([1,2,3])` charge 540 Mo + `lab` + `pf` + copies Lab float64 = > 6 Go RAM). | Corriger `H, W` dans `naming_model.py`/`leader.py`, passer à un **tuilage chevauchant** (overlap 256 px) avec fusion d'affinités/instances (stitched MWS), lecture raster fenêtrée (`rasterio.Window`), inférence GPU + FP16 batchée. |
| **S5.2 — Campagne multi-feuilles (série de 50 cartes adjacentes)** | 50 feuilles à vectoriser en série | Aucun raccordement géométrique ni attributaire entre feuilles voisines (discontinuités aux bords de feuilles), aucune capitalisation de la palette/légende d'une feuille à l'autre. | Ajouter un mode « série cartographique » avec mémoire de palette/légende partagée et raccordement topologique inter-feuilles. |

### 6. Scénarios de défaillance reproductibles (résumé des tests exécutés)

Nos scripts d'analyse statique et de simulation exécutés sur le dépôt ont confirmé **5 défaillances déterministes** :
1. `Block 2048×400`, mot en `x=[350, 390]` → `X1 = 500 >= W = 400` → **`IndexError` dans `naming_model.py` / `leader.py`**.
2. `Block 400×2048`, mot en `x=[1500, 1540]` → `x0=1500, x1=399` → **mot silencieusement rejeté**.
3. Codes `γ3`, `β` dans `naming_model.to_codes()` → `raw='3'`, `raw=''` → **0 % de reconnaissance**.
4. `--legend-box 120,8400,2600,11000 --save-legend out.csv` → `x0, y0` relatifs au crop → **réutilisation du CSV lit des pixels hors légende**.
5. `build_tiles.py:687` → `distance_transform_edt(inst > 0)` → **étiquettes synthétiques placées loin de la mer plutôt qu'au centre des polygones**.

---

## Partie B — Audit complet et stratégie d'amélioration du dataset

### 1. Composition réelle du dataset (`PerfectWin/georas2vec` + données locales)

D'après `dataset/build_tiles.py`, `docs/img/dataset_overview.png` et `docs/EXPERIMENTS.md` :

| Source | Type | Continent | Tuiles (512²) | Part | Failles ? | Échelle (`px_m`) | Problèmes identifiés |
|---|---|---|---:|---:|---|---|---|
| **USGS GMNA (real)** | Scan réel | Amérique du N. | 1 300 | 19,7 % | Oui | ~300–600 m | **Seule source réelle publiée sur HF** ; carte petit-échelle 1:5M sans fond topo. |
| **USGS GMNA (synth)** | Synthétique | Amérique du N. | 600 | 9,1 % | Oui | 300–600 m | Même géographie que GMNA réel (risque de recouvrement de blocs si seeds différents). |
| **USGS California** | Synthétique | Amérique du N. | 700 | 10,6 % | Oui | 80–380 m | Style synthétique identique aux autres sources. |
| **USGS Nevada** | Synthétique | Amérique du N. | 600 | 9,1 % | Oui | 80–380 m | Idem. |
| **GEO-LiM** | Synthétique | Europe | 1 200 | 18,2 % | **NON (`None`)** | 90–420 m | Carte lithologique uniquement (pas d'âges), **0 faille** (biais négatif sur failles). |
| **UNESCO-Ethiopia** | Synthétique | Afrique | 700 | 10,6 % | **NON (`None`)** | 90–420 m | Un seul pays africain, **0 faille**. |
| **GA-Australia** | Synthétique | Océanie | 1 500 | 22,7 % | Oui | 100–450 m | Couches empilées par ère. |
| **TOTAL HF** | **20 % réel / 80 % synth.** | **4 continents** | **6 600** | **100 %** | **57 % avec failles** | **703 125 polygones** | **0 tuile Asie, 0 Amérique du Sud, 0 scan réel détaillé (1:50k/1:100k).** |
| *BRGM 1:50k (local)* | Scan réel + BD Charm-50 | Europe (France) | ~400–768 | *(hors HF)* | Oui | ~4,2 m | Non publié sur HF ; désalignement vecteur/scan (seuil 55 %) dégradant les petites unités. |
| *layers_ds (local)* | Synthétique couches | 6 sources | ~2 400 | *(hors HF)* | Oui | Multi | Non publié ; 50 % `topo_aug` procédural trop homogène. |
| *naming/swatch/water caches* | Scan réel GMNA | Amérique du N. | ~quelques dizaines de zones 2048² | *(hors HF)* | Oui | 300 dpi | **100 % USGS GMNA uniquement** ; aucun exemple BRGM ou international. |

### 2. Défauts de qualité, biais et risques de fuite de données détectés

1. **Biais extrême de diversité des scans réels (1 seule série sur HF)** :
   - Sur 6 600 tuiles HF, **100 % des scans réels** viennent de la seule carte *USGS GMNA* (style uniforme, sans fond topo, sans hachures complexes, sans plis).
   - Les 4 méta-modèles (`naming_model`, `legend_ranker_sw`, `water_model`, `prop_model`) + `swatch_enc` sont entraînés **exclusivement sur GMNA**.
2. **Déséquilibre géographique et thématique** :
   - Amérique du Nord = **48,5 %** des tuiles ; Asie = **0 %** ; Amérique du Sud = **0 %** ; Afrique = 1 pays sans failles.
   - **32 % des tuiles synthétiques** (GEO-LiM + Éthiopie = 1 900 tuiles) ont `faults = None` : dans `train.py`, elles supervisent la tête failles à `0` partout, ce qui est incohérent si les formations présentent des discontinuités structurales réelles non cartographiées dans ces fichiers !
3. **Shift de distribution de taille des polygones (confirmé par `dataset_overview.png`)** :
   - Les tuiles synthétiques ont une densité **~3,5× supérieure** en très petits polygones (50–200 px) par rapport aux scans réels GMNA.
4. **Erreurs d'annotation générées par `build_tiles.py`** :
   - **Bug EDT (`ligne 687`)** : étiquettes mal placées sur terre, traits de rappel sous-représentés.
   - **Désynchronisation image / vérité terrain (`ligne 845`)** : `Uf = generalize(U[1::2, 1::2], 1)` supprime des petites unités *après* le rendu RGB `render_map()` → l'image montre un polygone entouré d'un contact noir et étiqueté, mais la vérité terrain dit « pas de polygone ici » !
   - **Priorité arbitraire des classes d'encre (`lignes 642, 658, 749`)** : le sous-échantillonnage `.max()` fait que `other_line (5)` écrase `fault (3)` et `contact (1)` ; les noms de mers et les degrés du graticule sont étiquetés `other_line (5)` au lieu de `text (4)`.
   - **Wrap-around de `np.roll` (`ligne 575`)** : crée de faux contacts sur la ligne `y=0` et la colonne `x=0`.
5. **Désalignement vecteur/scan sur les tuiles BRGM (`training/brgm_tiles.py`)** :
   - Le seuil d'alignement `≥ 55 %` à `±2 px` laisse passer jusqu'à **45 % de frontières vectorielles décalées** par rapport au scan imprimé, ce qui enseigne au réseau à fusionner les petites unités (chute 63,4 % → 45,8 %).
6. **Risques de fuite de données (Data Leakage)** :
   - **Fuite de stacking dans `legend_ranker_sw.pkl` ([`rank_swatch.py:74`](../../training/eval/rank_swatch.py#L74))** : `swatch_enc.pt` est entraîné sur la feuille NORD, puis le ranker final est entraîné sur **NORD + SUD** avec les prédictions *in-sample* de `swatch_enc` sur NORD → le GBDT sur-pondère `sw_sim` et devient sur-confiant en production !
   - **Fuite spatiale potentielle entre `layers_ds` et le split test officiel** : [`build_layers.py:12,45`](../../training/build_layers.py#L12) recrée son propre `BlockSplit(v, 300e3, seed=1)` et découpe `train/validation` par `i % 10` sans exclure les blocs du split `test` officiel du dataset HF ! Si des tuiles `GMNA` de `layers_ds` (utilisées dans `georas2vec-layers` et `georas2vec-refine`) tombent dans les blocs test officiels, le séparateur/segmenteur voit la géométrie du jeu de test.
   - **Absence de zone tampon (buffer)** dans `BlockSplit` : les blocs `train` et `test` sont tirés aléatoirement sur une grille adjacente (corrélation spatiale/géologique immédiate aux bordures).
   - **Validation purement synthétique de `code_reader.pt`** : aucun jeu de validation annoté de vraies cases/étiquettes scannées.

---

### 3. Stratégie de nettoyage, restructuration et enrichissement (Dataset v2)

#### A. Nettoyage immédiat (sans collecter de nouvelles données)
1. **Corriger les 4 bugs de `build_tiles.py`** :
   - Calculer `generalize` *avant* le rendu (ou rendre depuis `Uf` sur-échantillonné) pour garantir une correspondance pixel-exacte image ↔ vérité terrain.
   - Corriger l'EDT des étiquettes (`ndi.distance_transform_edt(~boundaries)`).
   - Corriger les priorités des classes d'encre (masques multi-label binaires par pixel : un pixel peut être à la fois `text` ET `fault`, ou priorité explicite `fault > contact > coast > text > topo > other_line`) et corriger l'étiquetage des textes de mer/graticule en `text`.
   - Supprimer `np.roll` aux bords de tuiles.
2. **Garantir zéro fuite spatiale** :
   - Geler un **registre canonique de polygones géographiques `test_holdout.geojson`** (avec tampon ≥ 20 km autour des zones test) partagé par `build_tiles.py`, `build_layers.py`, `brgm_tiles.py` et tous les notebooks.
   - Masquer la perte `failles` (`fault_mask = 0`) sur les sources sans couche de failles (`GEO-LiM`, `UNESCO-Ethiopia`) au lieu de les labelliser négatives !
3. **Corriger le désalignement BRGM** :
   - Recaler localement les vecteurs BD Charm-50 sur les scans `SCAN_D_GEOL50` par flot optique / déformation élastique dense (ou recalage affin par fenêtre de 512 px maximisant l'alignement de gradient) **avant** rasterisation ; relever le seuil d'alignement à ≥ 80 %.
4. **Éliminer la fuite de stacking sur le nommage** :
   - Entraîner `swatch_enc` en **validation croisée K-fold spatiale (Out-Of-Fold)** afin que `legend_ranker_sw` ne voie jamais d'embeddings *in-sample*.

#### B. Restructuration (Format unifié v2)
- Publier un dataset unifié multi-tâches (Parquet + WebDataset/Lance) contenant :
  - `rgb`, `instances`, `faults`, **`fault_types`** (générique / normale / chevauchement / supposée), **`has_fault_gt`** (booléen), **`plate`**, **`ink_multilabel`** (7 bits), **`texts_boxes`** (boîtes + chaîne + code canonique + orientation + point cible trait de rappel), **`legend_swatches`**.
- Séparer explicitement les splits par **série cartographique tenue à l'écart (Leave-One-Series-Out)** en plus du split spatial interne, pour mesurer la vraie généralisation zéro-shot.

#### C. Enrichissement (combler les angles morts)
1. **Nouvelles séries réelles ouvertes (scans + vecteurs officiels)** :
   - **USGS NGMDB / GeoMAC / cartes 1:24k–1:100k** (avec vrais fonds topo US Topo !) — domaine public.
   - **BGS (Royaume-Uni) 1:50 000** (OpenGeoscience) — fond topo OS + vecteurs alignés.
   - **BRGM France 1:50 000** (étendre à 20–30 départements géologiquement variés : Alpes, Pyrénées, Massif central, Bassin parisien, Bretagne) + **vraies planches de légendes BRGM**.
   - **GSC (Canada), GeoSciML / OneGeology, SGB/CPRM (Brésil, Amérique du Sud), GSJ (Japon, Asie), CGS/BRGM Afrique** (cartes ouvertes avec vecteurs).
2. **Vrais fonds topographiques composites** :
   - Au lieu d'un `topo_overlay` 100 % procédural, **superposer de vrais fonds topographiques vectoriels/raster open data** (OpenTopoMap, IGN SCAN25/Plan IGN, USGS Topo, courbes SRTM/Copernicus DEM + routes/bâti OpenStreetMap) en mode `multiply` sur les plaques synthétiques → donne des paires `(image, plate, ink)` 100 % exactes et réalistes !
3. **Enrichissement `code_reader` & `swatch_enc`** :
   - Étendre l'alphabet à Unicode géologique complet (grec `α-ω`, tirets `-`, `/`, `.`, exposants, indices) et ajouter des **vraies coupes d'étiquettes annotées** (BRGM + USGS + BGS) avec texte incliné/courbe.
   - Simuler des dégradations physiques réalistes (plis, jaunissement inhomogène, hillshade, tramage offset CMJN, dérive colorimétrique entre scan carte et scan légende).
