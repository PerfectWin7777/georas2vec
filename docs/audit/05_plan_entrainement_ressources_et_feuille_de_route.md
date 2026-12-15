# Plan d'Entraînement, Ressources Nécessaires & Feuille de Route vers l'Autonomie

---

## 1. Plan d'entraînement complet (Pipeline reproductible v2.0)

Chaque étape est soumise à des **portes de validation automatisées (quality gates)** sur un benchmark gelé multi-séries (USGS official + BRGM Calvados + 1 série inédite BGS/USGS-24k + synthétique 4 continents) sans aucune fuite spatiale.

### Étape 0 — Gel du benchmark & construction du Dataset v2
- **Action** : Corriger `build_tiles.py` (EDT, ordre `generalize`, multi-label encre), créer `test_holdout.geojson` (tampon ≥ 20 km), recaler BRGM (20–30 départements), ajouter USGS 1:24k–1:100k + BGS 1:50k + vrais fonds topo composites (OSM/IGN/USGS Topo), annoter ~500 vraies coupes de codes + ~100 planches de légendes.
- **Volume cible** : ~15 000–20 000 tuiles 512² (dont ~40 % réelles multi-séries + ~60 % synthétiques multi-couches avec vrais fonds topo).
- **Contrôle** : Vérification automatique de 0 chevauchement spatial train/val/test, alignement réel ≥ 80 %, distribution équilibrée de tailles de polygones.

### Étape 1 — Entraînement du Séparateur de couches v2
- **Architecture** : U-Net / SegFormer-B2 ou ConvNeXt-Small + bloc attention goulot (multi-label 7 encres + plaque résiduelle).
- **Données** : Paires exactes synthétiques (vrais fonds topo composites, 70 % du batch) + vraies tuiles BRGM/USGS/BGS avec masques d'encre dérivés des vecteurs recalés (30 %, perte plaque masquée).
- **Recette** : 25 000 pas, batch 16, crop 512, AdamW (`LR=3e-4`, OneCycleLR, BF16/FP16), perte `10×L1_Lab(plate) + BCEWithLogits + FocalDice(ink_multilabel)`.
- **Critère d'acceptation** : Erreur plaque sur encre < 11/255 ; précision `fault` sur BRGM réel **≥ 0,75** (vs 0,07 en v0.8 et 0,51 en refine) ; IoU `topographic` ≥ 0,75.

### Étape 2 — Entraînement conjoint du Segmenteur v2 (2 phases)
- **Phase 2a (Warm-up, 15 000 pas)** : Séparateur gelé, segmenteur 16 ch initialisé depuis v0.8 (ou ConvNeXt-Small/EffNet-B4 FPN), perte affinités (10–14 offsets) + OHEM léger + perte **failles typées (4 classes)** masquée là où `has_fault_gt=False`.
- **Phase 2b (Co-adaptation end-to-end, 10 000 pas)** : Séparateur **dégelé** à `LR=3e-5` (10× inférieur au segmenteur `3e-4`), EMA 0,999, curriculum réel augmenté en fin de run (45 % réel multi-séries / 55 % synthétique).
- **Critère d'acceptation** : USGS large **≥ 94,0 %**, small **≥ 79 %**, area **≥ 98,3 %**, fault F1 **≥ 0,80** ; BRGM large **≥ 87 %**, small **≥ 70 %** (vs 45,8 %), area **≥ 92 %**, fault F1 **≥ 0,68** (vs 0,45).

### Étape 3 — Modèles de Layout, OCR Géologique & Comparateur de Cases
- **3a — Layout (`RT-DETR-Nano` / `YOLOv8n`)** : fine-tuning ~50 époques sur 300–500 feuilles annotées (neatline, bloc légende, cases). Cible : mAP@50 ≥ 0,95.
- **3b — `code_reader v2` (PARSeq / CRNN-ResNet Unicode)** : pré-entraînement 30 000 pas synthétique (latin + grec + tirets + inclinaisons ±20°) + fine-tuning 3 000 pas sur vraies coupes annotées (USGS + BRGM + BGS). Cible : exact-match réel ≥ 92 %.
- **3c — `swatch_enc v2` (ConvNeXt-Nano masqué + texture)** : entraînement SupCon/ArcFace en **5-fold spatial OOF** avec fortes augmentations inter-scans (shift colorimétrique/gamma/flou/tramage). Cible : Top-1 réel inter-feuilles ≥ 65 %, Top-3 ≥ 85 %.

### Étape 4 — Modèle de Raisonnement Global (Graphe / GBDT-ONNX OOF)
- **Action** : Générer les features **strictement Out-Of-Fold** de `swatch_enc v2`, `code_reader v2` et segmentation sur toutes les zones multi-séries (USGS + BRGM + BGS). Entraîner LightGBM/CatBoost (exportés en **ONNX**) + couche d'inférence MRF/GATv2 (résolution globale + nettoyage ancres + eau).
- **Critère d'acceptation** : Aire correctement nommée sur planche légende réelle imprimée **≥ 60 %** (vs 37,5 % en v0.7/v0.8) avec précision **≥ 92 %** ; 0 erreur critique sur `tests/qgis_check.py`.

---

## 2. Ressources précises nécessaires pour entraîner en autonomie

| Ressource | Utilité exacte | Indispensable / Facultatif | Solution recommandée | Alternatives Open Source / Gratuites | Budget estimé |
|---|---|---|---|---|---|
| **GPU / Infrastructure de calcul** | Entraînement séparateur v2, segmenteur v2, layout, OCR, swatch_enc + benchmarks | **INDISPENSABLE** (CPU impossible pour les 25k pas vision) | **1× GPU 24 Go VRAM** (NVIDIA RTX 4090 / L4 / A10G) via **RunPod**, **Lambda Labs**, **Vast.ai** ou **Modal** (~30–50 h GPU au total pour v2 complet) | **Kaggle GPU** (30 h/sem gratuites T4×2 / P100) ou **Google Colab Pro** (L4/A100), mais limité en session (12 h) et disque | **\$25 – \$80** sur RunPod/Vast.ai (RTX 4090 à ~\$0,40–\$0,70/h) ou **\$0** sur Kaggle (plus lent, sessions fragmentées) |
| **Stockage (Datasets & Checkpoints)** | Héberger ~50–150 Go de rasters sources (USGS, BRGM, BGS), Parquet v2, checkpoints et logs | **INDISPENSABLE** | **Hugging Face Hub** (repos dataset/model) + volume NVMe cloud (100–200 Go pendant l'entraînement) | **Hugging Face Hub** (gratuit jusqu'à ~100 Go/repo public), **Cloudflare R2** (10 Go gratuit, 0 frais egress), disque local | **\$0 – \$15 / mois** (HF gratuit + volume cloud temporaire) |
| **Données / Datasets sources** | Rasters & vecteurs géologiques multi-séries + fonds topo réels | **INDISPENSABLE** | Téléchargement automatisé (scripts Python) : **USGS NGMDB/GMNA**, **BRGM WMS + BD Charm-50**, **BGS OpenGeoscience**, **GA-Australia**, **OSM / Copernicus DEM** | **100 % Open Data gratuit** (licences Domaine Public / Etalab / OGL / CC BY) | **\$0** |
| **Modèles de base (Pretrained)** | Poids d'initialisation backbones vision, OCR, layout | **INDISPENSABLE** | `timm` (ConvNeXt / EfficientNet / SegFormer), `DINOv2`, `PP-OCRv4`, `RT-DETR`, checkpoints `PerfectWin/georas2vec-model` v0.8 | **100 % Open Source gratuit** (Apache-2.0 / MIT) | **\$0** |
| **API externes (LLM / VLM)** | *Optionnel* : pré-annotation semi-auto des légendes complexes (extraction `nom`, `age`, `lithologie` depuis texte imprimé à côté des cases) ou contrôle qualité sémantique | **FACULTATIF** (le cœur géospatial n'a **pas** besoin d'API payante pour tourner !) | **OpenAI API** (GPT-4o / GPT-4.1) ou **Gemini API** (Gemini 2.5 Flash/Pro) **uniquement** pour l'extraction structurée de légendes complexes et l'assistance à la pré-annotation du dataset | **Qwen2.5-VL-7B** ou **InternVL2.5-8B** en local sur le même GPU 24 Go (100 % open source, \$0 par appel) | **\$0** (open source) ou **\$10 – \$30** (API VLM pour pré-annoter 500 légendes) |
| **Suivi d'expériences & MLOps (Évaluation)** | Tracker métriques, artefacts, hyperparamètres, comparaisons automatiques vs seuils d'adoption | **FORTEMENT RECOMMANDÉ** | **Weights & Biases (W&B)** (gratuit pour usage perso) ou **MLflow** | **MLflow** ou **TensorBoard** auto-hébergé + **DVC** (100 % open source) | **\$0** |
| **Environnement logiciel** | Exécution reproductible, tests SIG & export | **INDISPENSABLE** | Docker image CUDA 12.4 + Python 3.12 + PyTorch 2.x + `onnxruntime-gpu` + GDAL/GEOS 3.12 + PyQGIS headless + `pytest` | **100 % Open Source** | **\$0** |
| **Annotation humaine ciblée** | Corriger ~500 coupes de codes réels + ~100 légendes + ~300 zones neatline | **INDISPENSABLE** (petit volume, énorme ROI) | **Label Studio** ou **CVAT** auto-hébergé + **QGIS** (pour validation SIG) | **100 % Open Source** | **\$0** (temps interne ~2–4 jours, réduit de 80 % par pré-annotation VLM) |

### Synthèse budgétaire totale pour une v2 complète et autonome
- **Budget minimal (100 % Open Source + Kaggle)** : **\$0** (mais ~3–4 semaines à cause des limites de session Kaggle 12 h).
- **Budget recommandé (rapide, propre, totalement autonome)** : **\$50 à \$120 au total** (RunPod/Lambda GPU ~60 h + stockage temporaire + optionnellement \$20 d'API VLM pour accélérer la pré-annotation des légendes).

### Clés API et accès dont j'aurai besoin (et comment les configurer en toute sécurité)

> [!CAUTION]
> **Ne colle jamais tes clés API directement dans le chat.** Une fois que tu décides quelle plateforme utiliser, configure-les uniquement via des variables d'environnement ou un gestionnaire de secrets sécurisé.

Voici la liste exacte des **seules clés utiles** selon le mode choisi :
1. **`HF_TOKEN`** *(Indispensable pour l'autonomie complète)* — Token Hugging Face avec droits *Write* sur `PerfectWin/georas2vec` (dataset) et `PerfectWin/georas2vec-model` (publication automatique des modèles validés).
2. **Clé d'un fournisseur GPU cloud** *(Indispensable si entraînement autonome hors Kaggle)* — **une seule au choix** :
   - `RUNPOD_API_KEY` *(recommandé, simple et économique)*, **OU**
   - `MODAL_TOKEN_ID` + `MODAL_TOKEN_SECRET` *(serverless GPU très fluide pour l'automatisation)*, **OU**
   - `KAGGLE_USERNAME` + `KAGGLE_KEY` *(gratuit, API Kaggle pour pousser/lancer les kernels automatiquement)*.
3. **`WANDB_API_KEY`** *(Facultatif — remplaçable par MLflow local gratuit)* — Suivi des courbes et benchmarks.
4. **`OPENAI_API_KEY` ou `GEMINI_API_KEY`** *(Facultatif — remplaçable par Qwen2.5-VL open source sur GPU)* — Uniquement si tu veux automatiser la lecture sémantique des textes de légendes (nom, âge, lithologie) et la pré-annotation du dataset.

*(Note : le token GitHub pour `PerfectWin7777/georas2vec` est déjà connecté dans cet environnement.)*

---

## 3. Feuille de route vers l'autonomie (M0 → M4)

| Phase | Horizon | Objectifs concrets | Livrables & KPIs mesurables |
|---|---|---|---|
| **Phase 0 — Stabilisation & Quick Wins (0 réentraînement)** | **Semaine 1** | Corriger les 16 bugs audités (`H,W` non carré, `--legend-box`, raster 1-bande/16-bit, CRS géodésique, traduction failles, `clean_anchors`, `absorb_slivers` sur plaque), activer GPU + batching + blocs chevauchants, masquer `poly_embeddings`, ajouter calibration couleur carte↔légende et suite `pytest` + CI GitHub Actions. | **0 crash** sur cartes non carrées/1-bande ; vitesse **×15 sur GPU** ; 0 couture inter-blocs ; CI verte ; nommage réaliste +10–15 pts sans réentraîner. |
| **Phase 1 — Dataset v2 propre & multi-séries** | **Semaines 2–3** | Corriger `build_tiles.py` (EDT, ordre `generalize`, multi-label encre), geler `test_holdout.geojson` (zéro fuite), recaler BRGM (25 départements), intégrer USGS 1:24k–1:100k + BGS 1:50k + vrais fonds topo composites, constituer le jeu de validation réel OCR/légendes. | Dataset v2 (15k–20k tuiles) publié sur HF ; alignement réel ≥ 80 % ; 0 fuite vérifiée automatiquement. |
| **Phase 2 — Réentraînement Cœur Vision (Séparateur v2 + Segmenteur v2)** | **Semaines 4–5** | Entraîner Séparateur v2 (attention + multi-label) puis Segmenteur v2 conjoint (dégel progressif + failles typées). Export Safetensors + ONNX. | BRGM petites unités **> 70 %** (vs 45,8 %), failles BRGM **F1 > 0,68** (vs 0,45), USGS **≥ 94 %** maintenu ; inférence mono-passe ×2,5 plus rapide. |
| **Phase 3 — Autonomie Légende, OCR Unicode & Raisonnement Global** | **Semaines 6–7** | Déployer détecteur de layout (`neatline` + légende auto), `code_reader v2` Unicode (grec, tirets, incliné), `swatch_enc v2` OOF masqué, et graphe global (GATv2 / LightGBM-ONNX + rétroaction re-split). | **Carte brute → GPKG sans `--legend-box`** ; nommage réaliste **≥ 60–70 %** (vs 37,5 %) à précision ≥ 92 % ; support cartes BRGM, africaines, asiatiques. |
| **Phase 4 — Système Autonome & Apprentissage Continu (MLOps)** | **Semaine 8+** | Intégrer module d'auto-évaluation qualité (`review_queue` dans GPKG), commande `georas2vec feedback` (ingestion des corrections QGIS), orchestration automatique d'entraînement GPU + gates de non-régression + publication HF automatique. | Cycle fermé mesurable : chaque carte corrigée améliore le modèle suivant sans intervention manuelle d'ingénierie ; monitoring continu des métriques. |
