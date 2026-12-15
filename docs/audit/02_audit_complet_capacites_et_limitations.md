# Rapport d'Audit Complet, Capacités et Limitations — GeoRas2Vec (v0.8)

> **Constat liminaire essentiel** : `GeoRas2Vec` n'est **pas** un agent autonome ni un LLM conversationnel — c'est un **pipeline spécialisé de vision par ordinateur + apprentissage tabulaire** (7 modèles hétérogènes chaînés séquentiellement) dédié à la vectorisation de cartes géologiques scannées en GeoPackage SIG. La qualité scientifique et expérimentale du projet (en particulier `docs/EXPERIMENTS.md`) est remarquablement rigoureuse, mais le code de production présente **des bugs bloquants, des limites structurelles sévères sur les cartes hors-USGS et aucune boucle d'autonomie ou d'auto-évaluation**.

---

## 1. État réel du projet : ce qui fonctionne vs partiel vs absent

| Composant | Statut réel | Ce qui fonctionne réellement | Ce qui est partiel, fragile ou non branché |
|---|---|---|---|
| **Séparation de couches (v0.8)** | Fonctionnel (partiel hors USGS) | Reconstruit proprement la plaque couleur même sous fond topo (erreur L1 82→13,9) ; protège la segmentation contre les routes/courbes de niveau (+23 pts d'aire sur topo). | Confond massivement routes et failles sur les vraies cartes BRGM (précision 7 % en v0.8 ; 51 % dans `refine` non encore publié). Séparateur figé en `no_grad`, non entraîné conjointement. |
| **Segmentation des unités** | Solide (petites échelles) | 93,4 % grandes / 78,7 % petites / 98,2 % surface sur USGS GMNA ; 90,8 % surface sur BRGM Calvados. | **Chute sévère des petites unités BRGM (45,8 %)** : 48 % sont fusionnées dans le voisin malgré un fort contraste (ΔE médian 28,5). |
| **Détection & vectorisation de failles** | Fonctionnel (USGS), faible (BRGM) | F1 = 0,78 sur USGS (avec ou sans topo synthétique), squelettisation et raccrochage aux jonctions. | F1 = 0,45 sur BRGM 1:50k (rappel faible). Toutes les failles sortent en `type = "indéterminée"` (aucune classification normale/inverse/chevauchement/supposée alors que le générateur synthétique les dessine !). |
| **Vectorisation topologique SIG** | Très solide | Polygones valides, 0 trou, 0 chevauchement (`shapely.node` + `coverage_simplify`), styles QML intégrés, testé avec PyQGIS. | Unités de surface/longueur fausses si le SCR n'est pas métrique ; colonnes de la couche failles non traduites en anglais. |
| **Lecture automatique de légende** | Expérimental / Fragile | Détecte des cases rectangulaires bordées de noir et lit les codes USGS avec `code_reader.pt`. | **31,8 %→37,5 % seulement d'aire correctement nommée en conditions réalistes** (contre 69,9 % en légende idéalisée). Échoue sur légendes sans cadre noir, cases carrées (`w/h < 1.2`), code à côté de la case, ou notations européennes/africaines (`γ3`, `β`, `C3-4`). |
| **OCR & rattachement texte→polygone** | Solide (USGS), fragile ailleurs | Bons résultats sur USGS (94,1 % précision des noms lus), gestion des traits de rappel (`leader.py`). | **Bug critique sur blocs non carrés**, coupure aux bords de blocs 2048 px, dépendance totale au détecteur EasyOCR anglais (rate les petits textes/symboles spéciaux), aucun support des textes pivotés/courbes. |
| **Propagation par couleur** | Fonctionnel (sous conditions) | Gain réel de +5 à +8 pts de surface nommée à précision ~90–94 %. | `clean_anchors()` codée dans `propagate.py` mais **jamais appelée** ; confond les paires d'unités de couleurs proches (`lK`/`K`, Quaternaire/Tertiaire) ; ne propage pas les motifs (uniquement un vecteur Lab 12D). |
| **Traitement multi-blocs (grandes cartes)** | Partiel / Buggé | Garde la RAM bornée par blocs de 2048 px. | **Blocs sans recouvrement** (coutures droites sur zones non nommées, textes/traits coupés aux bords) + **crash/perte silencieuse sur les bords droit et inférieur** (blocs non carrés). |
| **Autonomie, GPU inférence & MLOps** | Absent | CLI reproductible (`vectorize.py`), poids versionnés sur Hugging Face. | **Inférence 100 % CPU hardcodée**, pas de packaging (`pyproject.toml`), pas de suite de tests unitaires automatisée (seul `qgis_check.py`), aucune boucle d'apprentissage continu ni auto-contrôle qualité. |

---

## 2. Inventaire des 16 bugs et incohérences vérifiés dans le code

### Bugs critiques (crash ou corruption silencieuse des résultats)

1. **[CRITIQUE] Hypothèse d'image carrée (`N = inst.shape[0]`) — Crash ou perte massive de noms sur 99 % des vraies cartes**
   - **Localisation** : [`naming_model.py:104-109, 141-143`](../../georas2vec/naming_model.py#L104-L109) et [`leader.py:27-30, 68, 77`](../../georas2vec/leader.py#L27-L30).
   - **Effet vérifié** : Dans `analyse_blocks`, les blocs des bords droit (`H > W`, ex. `2048×400`) et inférieur (`W > H`, ex. `400×2048`) ne sont pas carrés.
     - Si `H > W` : `sx` est borné à `H-1` au lieu de `W-1` → **`IndexError` (crash en production)** sur `lum[sy, sx]` et `D[iy, ix]`.
     - Si `W > H` : `x1` est borné à `H-1` ; tout mot ayant `x0 ≥ H` donne `x1 - x0 < 2` et est **silencieusement ignoré** (toute la bande inférieure droite de la carte perd 100 % de ses étiquettes !).

2. **[CRITIQUE] Coordonnées erronées lors de `--legend-box` + `--save-legend`**
   - **Localisation** : [`scripts/vectorize.py:58-68`](../../scripts/vectorize.py#L58-L68).
   - **Effet** : `read_legend_v2(limg, ...)` calcule `(x0, y0, x1, y1)` dans le repère du recadrage `limg`, **sans ajouter l'offset `(x0_box, y0_box)`**. Si l'utilisateur réutilise le CSV sauvegardé (`--save-legend`) comme entrée, `load_legend` découpe les cases en haut à gauche de la carte (hors légende) !

3. **[CRITIQUE] Raster 1-bande (palette indexée) ou 16-bit non supporté**
   - **Localisation** : [`scripts/vectorize.py:54-55`](../../scripts/vectorize.py#L54-L55).
   - **Effet** : `s.read([1, 2, 3])` lève immédiatement une `IndexError` sur les GeoTIFF palettisés 1-bande (format très répandu pour les scans USGS/BRGM/IGN) et corrompt par débordement (`astype(uint8)`) les rasters 16-bit.

4. **[CRITIQUE] Bug d'implantation des étiquettes dans le générateur synthétique (`build_tiles.py`)**
   - **Localisation** : [`dataset/build_tiles.py:687`](../../dataset/build_tiles.py#L687).
   - **Effet** : `dist = ndi.distance_transform_edt(inst > 0)` calcule la distance à la **mer** (`inst == 0`), et **non** aux frontières entre polygones ! Conséquence : pour tous les polygones terrestres ne touchant pas la mer, les étiquettes synthétiques sont placées au bord le plus éloigné de la mer au lieu du centre du polygone, et les traits de rappel ne sont presque jamais déclenchés sur terre.

### Bugs majeurs (dégradation silencieuse de qualité ou comportement incohérent)

5. **[MAJEUR] Incompatibilité avec les codes géologiques internationaux (lettres grecques, tirets, slashes)**
   - **Localisation** : [`naming_model.py:72`](../../georas2vec/naming_model.py#L72), [`code_reader.py:14`](../../georas2vec/code_reader.py#L14).
   - **Effet vérifié** : Les symboles `γ`, `β`, `δ`, `η`, `ρ`, `-`, `/` (omniprésents sur cartes BRGM, européennes, africaines, asiatiques) sont supprimés par la regex de `to_codes()` et absents de `CHARS` du `CRNN`. `β → ""`, `γ3 → "3"` (échec total).

6. **[MAJEUR] Surfaces (`area_km2`) et longueurs (`longueur_km`) fausses hors SCR métrique**
   - **Localisation** : [`pipeline.py:168`](../../georas2vec/pipeline.py#L168), [`pipeline.py:634`](../../georas2vec/pipeline.py#L634).
   - **Effet** : Divise `P.area` par `1e6` et `F.length` par `1000` sans vérifier les unités du CRS (`crs.is_geographic` ou pieds US). Sur une carte en WGS 84 (`EPSG:4326`), toutes les surfaces affichent `0.000 km²`.

7. **[MAJEUR] Contamination par les polygones voisins dans `swatch_match.poly_embeddings`**
   - **Localisation** : [`swatch_match.py:87-98`](../../georas2vec/swatch_match.py#L87-L98).
   - **Effet** : Découpe des patches `64×128` centrés sur des pixels aléatoires du polygone **sans masquer les pixels hors polygone** et sans érosion interne (contrairement à l'entraînement `poly_patches` qui érode de 6 px !). Tout polygone petit ou allongé a un embedding dominé par ses voisins.

8. **[MAJEUR] `merge_slivers` détruit des vraies petites unités géologiques**
   - **Localisation** : [`pipeline.py:469-497`](../../georas2vec/pipeline.py#L469-L497).
   - **Effet** : Fusionne aveuglément tout polygone non nommé `< 200 px` dans le voisin à la plus longue frontière **sans vérifier la différence de couleur** (alors que `absorb_slivers` juste en dessous, lignes 500–524, vérifiait `d <= 25.0`, mais n'est jamais appelée !).

9. **[MAJEUR] `pipeline.run()` n'utilise PAS `code_reader` si appelé hors `scripts/vectorize.py`**
   - **Localisation** : [`scripts/vectorize.py:74-75`](../../scripts/vectorize.py#L74-L75).
   - **Effet** : Le branchement du `CRNN` se fait par **monkey-patching** de `PL.read_text` dans le script CLI uniquement ! Un utilisateur appelant l'API Python `pipeline.run()` obtient des résultats dégradés sans avertissement.

10. **[MAJEUR] Écrasement de la colonne `nom` fournie par l'utilisateur dans `legende.csv`**
    - **Localisation** : [`pipeline.py:627`](../../georas2vec/pipeline.py#L627).
    - **Effet** : Reconstruit `P["nom"]` à partir de `code + " – " + lithologie`, en ignorant totalement `lg["nom"]`.

11. **[MAJEUR] Couche failles non traduite en anglais (`--lang en`)**
    - **Localisation** : [`pipeline.py:167-168, 638-643`](../../georas2vec/pipeline.py#L638-L643).
    - **Effet** : En mode `--lang en` (défaut !), la couche `geology_faults` conserve les attributs français `type = "indéterminée"` et `longueur_km`.

12. **[MODÉRÉ] Code mort / fonctions non branchées et effets de bord à l'import**
    - `propagate.clean_anchors` et `pipeline.absorb_slivers` : codées, jamais appelées.
    - `naming_model.py:16-21` lit `naming_cache/` sur disque dès l'`import` ; `swatch_match.py:8` force `torch.set_num_threads(4)` dès l'`import` ; `georas2vec/__init__.py` modifie `sys.path`.
    - `pipeline.py:549` : `os.environ.get("GEORAS2VEC_LANG", os.environ.get("GEORAS2VEC_LANG", "en"))` (doublon).
    - `water.py:10` : paramètre `codes_vocab` ignoré (utilise le global mutable `NM.VOCAB`).
    - `requirements.txt` : `Pillow` manquante ; `scikit-learn==1.9.1` pinné au patch près à cause de la sérialisation `pickle` (risque de sécurité + incompatibilité).
    - `fault_seg.py:30-43` : si une branche possède une micro-boucle interne ou un pixel de degré 3 résiduel, le parcours glouton abandonne la sous-branche ; et `ids[0]` raccroche arbitrairement à une seule jonction si 2 jonctions sont à ≤ 3 px.

---

## 3. Cartographie des capacités et limites (8 domaines)

| Domaine | Niveau actuel | Évaluation détaillée (faits mesurés dans le dépôt) | Causes racines des limites |
|---|---|---|---|
| **1. Compréhension** | **Moyen (visuel local), Faible (sémantique)** | Comprend bien les frontières de couleur/encre et la topologie 2D sur cartes petit-échelle (98,2 % d'aire USGS). Ne comprend **ni la géologie** (stratigraphie, âge relatif, cohérence des contacts), **ni la mise en page** (légende hors rectangle noir, encarts, coupes, cartouche), **ni la typologie des failles** (normale/inverse/chevauchement). | Architecture purement locale (CNN U-Net++) sans contexte global ni modèle de mise en page (Document Layout Analysis) ; pas de connaissance géologique structurée. |
| **2. Raisonnement** | **Très limité (heuristique + GBDT local)** | Résout des associations locales texte↔polygone (rayon 110 px, traits de rappel droits) et une propagation couleur 1-NN supervisée. **Incapable de raisonnement multi-étapes** : ne résout pas les contraintes globales (ex. « si ce polygone est `K` et que cette faille décale la couche, le compartiment en face est `K` »), ni les conflits entre plusieurs étiquettes sur une même grande formation. | Chaque module prend une décision myope (locale ou 1-vs-all) ; pas d'inférence conjointe sur graphe d'adjacence (CRF/MRF/GNN) ni de vérification de cohérence globale. |
| **3. Mémoire** | **Statique et fragmentée** | Mémorise uniquement les ancres d'une carte pendant un appel `run()` via la matrice `F` (signatures Lab 12D). **Oublie tout d'une carte à l'autre** et perd le contexte spatial entre blocs de 2048 px (pas de recouvrement). Aucune mémoire persistante des palettes/séries cartographiques déjà validées. | Découpage strict sans chevauchement (`analyse_blocks`) ; aucune base de connaissances ni mémoire épisodique/adaptative inter-feuilles. |
| **4. Apprentissage** | **Hors-ligne uniquement (manuel)** | L'entraînement est 100 % statique : 8 notebooks Kaggle manuels pour la segmentation + scripts locaux séparés pour `code_reader`, `swatch_enc`, `naming`, `ranker`, `water`, `propagation`. **Zéro apprentissage incrémental ou auto-adaptatif** à partir des corrections QGIS de l'utilisateur. | Absence de pipeline MLOps unifié, de boucle de rétroaction (feedback QGIS → dataset), et couplage rigide entre les 7 modèles entraînés séparément. |
| **5. Généralisation** | **Forte en petite échelle, faible hors-domaine** | Généralise bien à 4 continents en synthétique (91,8 % aire) et tolère le fond topo synthétique (96,8 % aire). **Chute brutale sur séries réelles inédites** : BRGM 1:50k petites unités 45,8 % et failles F1 0,45 ; nommage réaliste tombe à **37,5 %** d'aire (11,6 %–69,0 % selon la zone) ; échec sur codes européens/grec/tirets et cartes historiques décolorées/pliées/non-orthorectifiées. | **99 % des données réelles d'entraînement proviennent d'une seule série (USGS GMNA)** ; nommage/swatch/eau/propagation entraînés **exclusivement** sur GMNA ; `code_reader` 100 % synthétique. |
| **6. Fiabilité** | **Bonne en précision (conservateur), faible en rappel** | Excellente philosophie « anti-hallucination » : ne génère jamais un code absent de la légende et fournit source + confiance + 3 suggestions. Précision des noms écrits : 87,6 %–93,7 %. En revanche : **taux élevé de non-identifiés (62,5 % de l'aire en réaliste)**, erreurs sur paires de couleurs proches (`lK`/`K`), failles manquées sur BRGM, et **crashes silencieux sur blocs non carrés**. | Calibration imparfaite des GBDT (fuite OOF dans `rank_swatch.py`), confusion couleur/motif des cases de légende, bugs d'implémentation non couverts par tests unitaires. |
| **7. Autonomie** | **Faible (niveau L1 — outil CLI assisté)** | Exécute la chaîne raster → GPKG en une commande **si** le raster est proprement géoréférencé RGB 8-bit et si la légende est fournie ou au format USGS exact. **Nécessite une intervention humaine** pour : découper le cartouche/hors-carte, vérifier/corriger la légende CSV, valider ~60 % des polygones non nommés, corriger les failles BRGM, relancer les entraînements. | Pas de détection automatique de la zone cartographique (neatline) ni de la légende, pas d'auto-évaluation de la qualité en sortie, pas d'orchestrateur d'entraînement autonome. |
| **8. Performance** | **Lente (CPU-bound), mémoire non optimisée** | **~3 min sur CPU pour 2048×2048 px** → ~1 h 30 à 2 h pour une feuille scannée complète `12000×10000 px` ! Inférence exécutée **deux fois** (×1.0 + ×1.5 = ×3,25 pixels traités, dont le séparateur + EfficientNet-B4 + Mutex Watershed O(E log E) mono-cœur Numba + EasyOCR CPU). | GPU totalement inutilisé à l'inférence (`map_location="cpu"`, `gpu=False`) ; pas de batching des tuiles 512×512 ; pas d'ONNX/TensorRT ; le raster complet est chargé en RAM (`s.read([1,2,3])`). |
