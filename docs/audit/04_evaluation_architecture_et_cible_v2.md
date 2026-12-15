# Audit de l'Architecture, Algorithmes & Architecture Cible (v2.0)

---

## 1. Diagnostic architectural du système actuel (v0.8)

L'architecture v0.8 comporte **7 modèles indépendants** exécutés dans un pipeline strictement séquentiel (feed-forward), sans boucle de rétroaction ni partage de représentations :

1. **Séparateur de couches** (`U-Net ResNet-34`, 24M params) — prédit `plate` (3 ch) + `ink` (7 classes softmax) **figé en `torch.no_grad()`**.
2. **Segmenteur d'affinités & failles** (`U-Net++ EfficientNet-B4`, 21M params) — lit 16 canaux → 10 affinités multi-échelles + 1 carte failles ; exécuté **2 fois** (×1.0 et ×1.5) par fenêtres glissantes 512² non batchées.
3. **Mutex Watershed** (`Numba JIT`) — partitionne les affinités à ×1.0 et ×1.5, puis intersecte les 2 partitions.
4. **Squelettisation failles** (`fault_seg.py`) — morphologie + graphe sur la carte de failles ×1.0.
5. **Détection texte + OCR** (`EasyOCR` CPU + `CRNN` CTC 65 classes) + **traits de rappel** (`leader.py` PCA rectiligne).
6. **Comparateur de cases** (`swatch_match.Enc` CNN 96D) + **4 GBDT scikit-learn** (`naming`, `ranker`, `water`, `propagation`).
7. **Post-traitement & export SIG** (`merge_same_code`, `merge_slivers`, `shapely.coverage_simplify`, `sqlite3` GPKG + QML).

### Forces réelles de cette architecture
- **Séparation en couches (plaque + encres)** : idée brillante et scientifiquement validée (`EXPERIMENTS.md` §4–5) qui résout le conflit sémantique « trait noir fin = contact (USGS) vs route (BRGM) » là où le joint-training et FiLM ont échoué.
- **Affinités + Mutex Watershed** : garantit des partitions propres sans nombre de classes fixé, gère un nombre arbitraire de polygones, sans sur-paramétrage.
- **Vectorisation topologique par `shapely.node` + `coverage_simplify`** : production de GeoPackages 100 % valides, sans trous ni chevauchements.
- **Traçabilité anti-hallucination** : chaque nom porte sa provenance (`source`), sa probabilité calibrée et 3 suggestions.

### Limites structurelles majeures
1. **Zéro contexte global / non-local dans le séparateur et le segmenteur** : le séparateur ResNet-34 a un champ réceptif local insuffisant pour savoir si un trait noir appartient au réseau routier continu de la feuille ou coupe transversalement deux formations géologiques de couleurs différentes.
2. **Double exécution coûteuse et découplage du séparateur** : le séparateur est figé → ses erreurs (routes classées failles) ne sont jamais corrigées par le gradient du segmenteur ; la fusion ×1.0 + ×1.5 multiplie le temps de calcul par ~3,25.
3. **Pipeline unidirectionnel (pas de rétroaction sémantique)** : si l'OCR trouve deux codes sûrs distincts dans un même polygone fusionné, le pipeline écrase l'un des codes au lieu de re-découper le polygone.
4. **Raisonnement local myope sur le nommage** : pas de normalisation colorimétrique carte ↔ planche de légende, pas de résolution conjointe globale (graphe d'adjacence + assignation globale optimale), et patches `swatch_enc` contaminés par les voisins.
5. **Sérialisation `pickle` fragile** : 4 modèles `.pkl` verrouillés sur `scikit-learn==1.9.1`, incompatibles avec ONNX / déploiement multi-plateforme sécurisé.

---

## 2. Améliorations réalisables SANS réentraînement (Gains immédiats)

Ces modifications ne nécessitent **aucun GPU ni aucun réentraînement**, corrigent les bugs bloquants et améliorent fortement la qualité et la vitesse dès maintenant :

| # | Amélioration (0 réentraînement) | Impact attendu | Fichiers concernés |
|---|---|---|---|
| **S1** | **Corriger le bug non-carré `H, W`** (remplacer `N = inst.shape[0]` par `H, W = inst.shape`) | Élimine le **crash production** sur bord droit et la **perte d'étiquettes** sur bord inférieur. | [`naming_model.py`](../../georas2vec/naming_model.py#L104), [`leader.py`](../../georas2vec/leader.py#L27) |
| **S2** | **Support GPU automatique + batching des tuiles 512²** (`device="cuda" if available else "cpu"`, batch=8/16, `amp.autocast`, `easyocr gpu=True`) | **Accélération ×10 à ×30** (2048² passe de ~3 min CPU à ~8–15 s sur T4/L4). | [`pipeline.py`](../../georas2vec/pipeline.py#L23-L80), [`vectorize.py`](../../scripts/vectorize.py#L73) |
| **S3** | **Blocs chevauchants (overlap 256 px)** dans `analyse_blocks` + déduplication OCR + fusion des étiquettes/affinités au bord | Supprime les **coutures droites** tous les 2048 px et récupère les textes/traits coupés aux bords. | [`pipeline.py`](../../georas2vec/pipeline.py#L602-L618) |
| **S4** | **Masquer les pixels hors-polygone dans `poly_embeddings`** + érosion adaptative (remplissage miroir/médiane) | Améliore nettement `sw_sim` sur petits polygones et bandes étroites sans réentraîner `Enc`. | [`swatch_match.py`](../../georas2vec/swatch_match.py#L87-L104) |
| **S5** | **Normalisation colorimétrique carte ↔ légende (adaptation affine Lab sur les ancres OCR sûres)** | Corrige le décalage d'impression/scan entre la planche de légende et la carte → gros gain attendu sur le nommage réaliste (actuellement 37,5 %). | [`pipeline.py`](../../georas2vec/pipeline.py#L373-L410) |
| **S6** | **Brancher `clean_anchors()` avant propagation** + remplacer `merge_slivers` aveugle par `absorb_slivers` sur la **plaque couleur** (sans encre !) | Réduit la propagation d'erreurs OCR et évite de détruire les vraies petites unités contrastées (ΔE > 15). | [`pipeline.py`](../../georas2vec/pipeline.py#L425-L524), [`propagate.py`](../../georas2vec/propagate.py#L87-L114) |
| **S7** | **Rétroaction OCR → Re-segmentation guidée** : si ≥ 2 ancres OCR sûres de codes différents tombent dans un même polygone, lancer un seeded watershed sur la plaque couleur | Corrige directement les fusions d'unités adjacentes sans toucher aux poids du réseau. | [`pipeline.py`](../../georas2vec/pipeline.py) |
| **S8** | **Fixes SIG & CLI** : lecture raster 1-bande/palette/16-bit, offset `--legend-box` dans `--save-legend`, calcul géodésique `area_km2`/`length_km` multi-CRS, traduction `geology_faults` en anglais, respect de `lg.nom`, intégration native de `code_reader` dans `pipeline.run()` (fin du monkey-patch), multi-swatches par code. | Fiabilité SIG 100 % sur tous types de GeoTIFF et projections. | [`vectorize.py`](../../scripts/vectorize.py), [`pipeline.py`](../../georas2vec/pipeline.py), [`legend_reader.py`](../../georas2vec/legend_reader.py) |
| **S9** | **Remplacer `to_codes()` regex rigide** par normalisation dynamique pilotée par le vocabulaire de la légende (grec, tirets, slashes, indices) | Débloque immédiatement les légendes BRGM/européennes/africaines. | [`naming_model.py`](../../georas2vec/naming_model.py#L28-L88) |

---

## 3. Améliorations nécessitant un RÉENTRAÎNEMENT (Saut qualitatif majeur)

| # | Composant à réentraîner | Modification architecturale / algorithmique | Gains visés |
|---|---|---|---|
| **R1** | **Séparateur v2 (Contexte non-local + multi-label)** | Remplacer `U-Net ResNet-34` par un encodeur hybride **ConvNeXt-Small / Swin-T / SegFormer-B2** (ou U-Net avec bloc **Self-Attention au goulot d'étranglement + ASPP**) ; passer de Softmax 7 classes exclusives à **7 têtes binaires multi-label (BCE + Dice)** + perte perceptuelle LPIPS/Lab sur la plaque. Entraîner sur **vrais fonds topo composites** + vraies feuilles BRGM/USGS/BGS. | Précision `fault` du séparateur > 0,80 sur BRGM réel ; disparition de la confusion routes/failles ; meilleure gestion des superpositions texte+faille. |
| **R2** | **Segmenteur v2 (End-to-end différentiable + pyramide multi-échelle intégrée)** | 1) **Dégeler le séparateur** (LR ×0.1) en phase 2 d'entraînement conjoint pour aligner ses gradients sur la segmentation finale. 2) Intégrer une **tête multi-échelle FPN / affinités jusqu'à 48 px** + supervision auxiliaire **contours haute-résolution + types de failles (4 classes : générique/normale/chevauchement/supposée)**. 3) Perte d'affinités **robuste au désalignement (boundary-relaxed / focal Dice)** sur les scans réels imparfaits (BRGM). | Supprime le besoin de la double passe ×1.0+×1.5 (×2,5 plus rapide) ; petites unités BRGM **45,8 % → > 75 %** ; failles BRGM **F1 0,45 → > 0,72** ; USGS ≥ 94,5 %. |
| **R3** | **Détecteur de mise en page (Layout + Neatline + Swatches)** | Ajouter un détecteur léger (**RT-DETR-Nano** ou **YOLOv8n-seg** / **DocLayout-YOLO** fine-tuné) identifiant : `zone_carte (neatline)`, `bloc_legende`, `case_legende (swatch)`, `cartouche/coupe/hors_carte`. | Autonomie complète sur une feuille scannée brute (avec marges, légende latérale, coupes) sans `--legend-box` manuel ni filtre rectangulaire rigide. |
| **R4** | **Détection texte + OCR géologique unifié v2** | Remplacer EasyOCR par un détecteur orienté (**DBNet++ / PaddleOCR PP-OCRv4 det** ou **CRAFT** entraîné sur textes de cartes) + **`code_reader v2` (ViT-STR / PARSeq ou CRNN-ResNet + Attention/CTC)** avec alphabet Unicode complet (latin + grec + tirets/slashes + exposants/indices), entraîné sur synthétique réaliste **+ vraies coupes annotées** (USGS + BRGM + BGS). | Résout les textes pivotés/courbes, les petits codes manqués par EasyOCR, et les notations européennes/internationales. |
| **R5** | **Comparateur de cases v2 (`swatch_enc v2`) + Métrique invariante au scan** | Remplacer le petit CNN 5 couches par un **DINOv2-small / ConvNeXt-Nano** (gelé partiellement ou LoRA) avec **masquage binaire du polygone en entrée (RGB + masque + transformée spectrale/Gabor de texture)**, entraîné par **SupCon / ArcFace** avec fortes augmentations colorimétriques inter-scans (simulant la différence planche légende ↔ carte). | Nommage réaliste sur légende imprimée : **37,5 % → 65–75 %** d'aire correctement nommée ; discrimination des motifs (hachures, points, croix) même à teinte identique. |
| **R6** | **Raisonnement global par Graphe (GNN / CRF sur graphe d'adjacence des polygones)** | Remplacer la chaîne fragmentée `naming_model` + `legend_ranker` + `prop_model` + `water_model` par un **Graph Attention Network (GATv2)** léger (ou **LightGBM/CatBoost OOF + inférence MRF/ILP globale**) sur le graphe des polygones (nœuds = features plaque + embedding swatch + OCR + eau ; arêtes = contraste plaque ΔE, présence de contact/faille, longueur de frontière). Export en **ONNX** (fin des `.pkl` fragiles). | Résolution globale des contradictions, propagation consciente des failles et des contacts, calibration fiable des probabilités, 0 fuite de stacking. |

---

## 4. Architecture cible améliorée (GeoRas2Vec v2.0 — Autonome)

```mermaid
flowchart TD
    IN["Raster GeoTIFF brut (1/3/4 bandes, 8/16-bit, tout CRS)"] --> PRE["Normalisation Raster + Lecture Fenêtrée (Overlap 256 px)"]
    PRE --> LAY["1. Détecteur de Mise en Page (RT-DETR / Layout)"]
    LAY -->|Neatline| MAP["Zone Carte Principale"]
    LAY -->|Bloc Légende + Cases| LEG["2. Lecteur de Légende v2 (Multi-swatches + PARSeq/CRNN Unicode)"]

    MAP --> SEP["3. Séparateur de Couches v2 (ConvNeXt/SegFormer + Attention, Multi-label 7 encres)"]
    SEP -->|Plaque Couleur Propre + 7 Probas Encres| SEG["4. Segmenteur Conjoint v2 (Affinités Multi-échelles + Failles Typées)"]
    SEG --> MWS["Mutex Watershed Stitched (GPU/C++/Numba)"]
    SEG --> FLT["Graphe de Failles Typées (Normale / Chevauchement / Supposée)"]

    MAP --> OCR["5. Détecteur Texte Orienté + OCR Géologique Unicode + Traceur Traits Courbes"]
    SEP -->|Couche Encre Texte/Traits| OCR

    MWS --> FEEDBACK{"6. Boucle de Rétroaction Sémantique\n(2 ancres OCR sûres dans 1 polygone ?)"}
    OCR --> FEEDBACK
    FEEDBACK -->|Oui : Sous-segmentation| RESPLIT["Re-découpage Guidé sur Plaque Couleur"]
    RESPLIT --> GRAPH
    FEEDBACK -->|Non| GRAPH

    LEG --> CAL["Calibration Colorimétrique Carte <-> Légende (sur Ancres Sûres)"]
    SEP -->|Plaque Couleur| SW["Encodeur Cases/Motifs Masqué v2 (ConvNeXt-Nano + Texture)"]
    CAL --> SW
    SW --> GRAPH["7. Inférence Globale sur Graphe de Polygones (GATv2 / LightGBM-ONNX + MRF)\nNommage + Eau/Hors-carte + Propagation + Nettoyage Ancres"]

    GRAPH --> VEC["8. Vectorisation Topologique + Calcul Géodésique Multi-CRS"]
    FLT --> VEC
    VEC --> QA["9. Auto-Évaluation Qualité (Score Confiance, Topologie, Alertes Zones Ambiguës)"]
    QA --> GPKG["GeoPackage QGIS + Couche 'à_valider' (Active Learning)"]
    GPKG -.->|Corrections Géologue QGIS| LOOP["10. Pipeline MLOps / Réentraînement Incrémental Automatisé"]
    LOOP -.-> SEP
```

### Ce qui change fondamentalement vers une IA « mesurable, évolutive et autonome »
1. **Boucle d'auto-contrôle qualité (`QA` intégrée)** : le système calcule automatiquement ses propres indicateurs de fiabilité par carte (taux d'aire nommée haute confiance, nombre de conflits OCR résolus, densité d'encre résiduelle, validité topologique, anomalies de distribution ΔE) et génère une couche SIG dédiée `review_queue` listant les 5–10 % de polygones/failles à plus forte incertitude.
2. **Apprentissage continu (Human-in-the-Loop QGIS → MLOps)** : quand un géologue corrige 15 polygones ou 10 cases de légende dans QGIS, un script `georas2vec feedback --edited map.gpkg` extrait automatiquement les deltas vérifiés, les ajoute au dataset versionné (DVC/HF) avec contrôle d'alignement, et déclenche un fine-tuning LoRA/incrémental validé sur le benchmark gelé avant promotion automatique du modèle.
3. **Export universel & zéro dette de sérialisation** : tous les modèles exportés en **PyTorch Safetensors + ONNX Runtime** (disparition de `pickle` et du pin `scikit-learn==1.9.1`).
