<div align="center">

# GeoRas2Vec

### Scanned geological map → GIS vector map. Units, faults and names, in one command.

**Raster in, GeoPackage out** (QGIS / ArcGIS): polygons of geological units, fault lines, and unit names read
**only from the map itself and its legend**.

[![Model](https://img.shields.io/badge/🤗%20Model-georas2vec--model-yellow)](https://huggingface.co/PerfectWin/georas2vec-model)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-georas2vec-yellow)](https://huggingface.co/datasets/PerfectWin/georas2vec)
![QGIS](https://img.shields.io/badge/QGIS-3.34%2B-green)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Version](https://img.shields.io/badge/version-0.8-informational)
[![License](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)

</div>

![Real scanned maps: input, official vector map, GeoRas2Vec output](docs/img/results_real_scans.png)

---

## Why

Millions of geological maps exist only as paper sheets or scans. Turning one of them into a GIS layer is still
done **by hand**: digitising every contact and every fault, then typing every unit code. That takes days to weeks per sheet.
GeoRas2Vec does it automatically and records, for every name it writes, **where the name comes from and how sure it is**.

## What you get

One **GeoPackage** that opens directly in QGIS, with styles already applied:

| layer | content |
|---|---|
| `geology` | one polygon per unit, with its attributes (below) |
| `geology_faults` | fault traces as lines (shown above the units in QGIS) |
| `geology_legend` | table (no geometry) with the legend entries used |

Attributes of `geology`:

| column | meaning |
|---|---|
| `code` | unit code as printed on the map (empty when not identified) |
| `name`, `age`, `lithology` | copied from **your legend** for that code. GeoRas2Vec finds the code; it never guesses an age or a lithology |
| `source` | how the code was found: `read on the map`, `same colour as a unit read on the map`, `unidentified (probable suggestion)`, `unidentified`, `water / outside the map` |
| `confidence` | probability that the code is right |
| `text_read` | the text actually read by the OCR |
| `suggestions` | the 3 most likely codes with their probabilities, so a geologist can decide quickly when the model is not sure |
| `legend_colour`, `map_colour` | colour of the legend swatch / colour measured on the scan |
| `area_km2` | polygon area |

Use `--lang fr` for French layer and column names (`geologie`, `nom`, `lithologie`…).

> **Tip, map looks rotated in QGIS?** The GeoPackage keeps the projection of the input raster. If your QGIS project
> uses another CRS (often WGS 84), QGIS reprojects on the fly and an oblique map projection looks tilted. Right-click
> the `geology` layer → *Layer CRS* → *Set Project CRS from Layer* to see it exactly like the scan.

Geometries are valid, polygons have **no gaps and no overlaps** (shared boundaries are simplified once,
topologically), small fragments left by the segmentation are merged into their neighbours, and the QGIS styles are
embedded in the file.

## Results

Every number below is measured on data **never seen during training**: spatially separated test blocks and a
held-out map region.

### Polygons and faults

| test (large units / small units / area in the correct polygon / fault F1) | v0.7 | **v0.8** |
|---|---|---|
| real scans, USGS GMNA 300 dpi (78 tiles, official test split) | **94.5** / 77.0 / **98.5** / 0.78 | 93.4 / **78.7** / 98.2 / 0.78 |
| same scans with a topographic background printed over them | 85.5 / 73.0 / 73.7 / 0.44 | **90.6** / **75.6** / **96.8** / **0.79** |
| BRGM 1:50 000 sheet, Calvados (map series never seen in training) | 83.1 / **63.4** / 70.4 / 0.07 | **84.7** / 45.8 / **90.8** / **0.45** |
| synthetic maps, 4 continents (530 tiles) | 87.5 / 76.2 / 91.2 / 0.98 | **88.0** / **76.6** / **91.8** / 0.97 |

<sub>A reference unit is recovered when a predicted polygon matches it with IoU ≥ 0.5; small = &lt; 1000 px.
Fault F1: line level, 2 px tolerance. v0.7 with its default enlarged scale ×1.25, v0.8 with ×1.5. Synthetic row: metric of
the training notebook. All protocols and every run
behind these numbers: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).</sub>

![Official test split scores (v0.7)](docs/img/results_test_scores.png)

### New in v0.8: maps printed over a topographic base

Detailed geological maps (for example the French 1:50 000 sheets) print the geology over a full topographic map:
contour lines, roads, field boundaries, villages, place names. Up to v0.7 the network had learned a shortcut that
is true on small-scale maps: *a thin black line is a unit boundary*. On a detailed sheet most thin black lines are
roads, so v0.7 cut the units along every road and contour line, and found almost none of the faults.

**What we tried first.** Training one network on both kinds of maps (real 1:50 000 sheets added to the training
data, synthetic topographic backgrounds, rebalanced batches, a network conditioned on the map style). Each of these
models learned the detailed maps but lost 2 to 4 points on the small-scale scans: the same visual sign has opposite
meanings in the two kinds of maps, and a network deciding from a local window can only compromise. A diagnostic
confirmed it: erasing the black ink from the USGS scans costs v0.7 13 points, even though the unit colours are
intact.

**What v0.8 does.** It reads a map the way it was printed, as a stack of layers. A *layer separator* first predicts
the colour plate (the map as if no ink had been printed) and the kind of ink on every pixel: contact, fault,
coastline, text, other line, topographic background. The segmentation network then reads the image together with
these layers. The separator is trained on exact pairs produced by our map renderer (same map with and without
each ink layer). The segmentation network starts from v0.7 weights, so it keeps what v0.7 knew.

![Layer separation on a BRGM sheet](docs/img/layers_brgm.png)

Result: on maps with a topographic background the area in the correct polygon goes from 73.7 % to 96.8 % and fault
detection no longer degrades (F1 0.78–0.79 with or without background); on the French sheet the area goes from 70 %
to 91 % and faults are found (F1 0.07 → 0.45). The price is 1.1 points on large units of clean small-scale scans;
small units are better than with v0.7.
v0.7 stays available: `GEORAS2VEC_REVISION=v0.7`.

![Four continents](docs/img/results_continents.png)

### Names

End to end on a held-out 6144 × 6144 px region of the USGS *Geologic Map of North America*
(polygons and names both predicted; measured with the v0.7 segmentation network):

| | area named | names correct | area correctly named |
|---|---|---|---|
| names from text only | 65.9 % | 94.1 % | 62.0 % |
| **+ colour propagation (GeoRas2Vec)** | **74.7 %** | **93.7 %** | **69.9 %** |

> **Important — idealised legend.** In this experiment the legend colours were measured on the scan itself (median
> colour of each unit's polygons elsewhere on the same map series), which is close to a perfect legend.

**Realistic setting (v0.7)** — the printed legend (USGS explanation sheet) is read automatically: swatch boxes,
codes read by our geological code reader, colours; polygons predicted; 4 held-out zones of the southern sheet; the
naming models and the swatch comparator were trained on the northern sheet only:

| | text + legend | + colour propagation | names correct |
|---|---|---|---|
| real legend, colour signatures only | 17.2 % | 23.6 % | 90.1 % |
| **real legend + learned swatch comparator (v0.7)** | **31.8 %** | **37.5 %** | **87.6 %** |

<sub>Area correctly named, mean of 4 zones of 2048 × 2048 px; per zone 11.6 %–69.0 % with v0.7. Telling apart
hundreds of similar legend swatches remains the main limit; the first suggestion is often right, so a quick
validation step by the user recovers more.</sub>

![Where do the names come from](docs/img/naming_region.png)

![Zoom with unit codes](docs/img/naming_zoom.png)

## How it works

![From pixels to geometry](docs/img/method_geometry.png)

1. **Layer separation and segmentation**: a U-Net (ResNet-34) separates the printed layers: colour plate and seven
   kinds of ink. A U-Net++ (EfficientNet-B4) reads RGB + CIE-Lab + these layers. For every pixel it predicts whether
   the pixel belongs to the same unit as its neighbours at 10 offsets (1–27 px). It also predicts a fault
   probability map.
2. **Polygons**: a mutex watershed turns the affinities into regions. It runs twice, at scale 1 and on the image
   enlarged ×1.5 (×1.25 before v0.8), and the two partitions are intersected. Scale 1 separates large units; the enlarged scale finds
   small ones.
3. **Faults**: the fault map is skeletonised, split at junctions and traced into ordered lines.
4. **Vectorisation**: shared boundaries are noded and simplified once for the whole map, so there are no gaps
   and no overlaps.

![From text to names](docs/img/method_naming.png)

5. **Reading the map**: OCR is restricted to the characters of the legend codes. Codes are decoded with the
   conventions of geological maps: small-capital age prefixes ʟ/ᴇ, Triassic Ʀ, Cambrian Є and superscripts.
6. **Naming**: a gradient-boosting ranker links each code to its polygon from distance, leader lines and the
   colour of the legend swatch. A name is written only when confidence is ≥ 0.8.
7. **Colour propagation**: a unit is usually labelled on only a few of its polygons. Codes read with certainty
   become *anchors*. A polygon with the same colour and pattern anywhere on the map receives that code when a
   second learned model judges the match safe. These names are flagged
   `source_nom = "même couleur qu'une unité lue sur la carte"`, so you always know where a name comes from.
8. **Export**: the result is a GeoPackage with embedded QGIS styles. Polygons that cannot be named stay
   *Unité non identifiée* and keep 3 suggestions. **GeoRas2Vec never writes a code that is not printed on the
   map or its legend.**

Large maps are processed in blocks of 2048 px, so memory stays bounded. Propagation and the merging of
neighbouring polygons with the same code run over the whole map at once.

## Quick start

```bash
git clone https://github.com/PerfectWin7777/georas2vec.git
cd georas2vec
pip install -r requirements.txt
python scripts/vectorize.py my_map.tif my_legend.csv my_map.gpkg            # add --lang fr for French names
```

No legend CSV? Give an **image of the printed legend** (or a rectangle of the map) and GeoRas2Vec reads it
automatically: swatch boxes, unit codes (with a reader trained for geological codes: Є, Ʀ, superscripts, small capitals)
and colours. Review the legend it read with `--save-legend`:

```bash
python scripts/vectorize.py my_map.tif legend_scan.png my_map.gpkg --save-legend legend_read.csv
python scripts/vectorize.py my_map.tif my_legend.csv my_map.gpkg --legend-box 120,8400,2600,11000
```

- `my_map.tif` must be georeferenced (any CRS).
- `my_legend.csv` has one row per legend entry: `code` (as printed on the map), optional `nom`, `age`,
  `lithologie`, and either the pixel box of the legend swatch (`x0,y0,x1,y1`, recommended) or its colour
  (`couleur_hex`). See [`examples/legende_exemple.csv`](examples/legende_exemple.csv).
- The model files (≈ 100 MB) are downloaded once from
  [Hugging Face](https://huggingface.co/PerfectWin/georas2vec-model). To work offline, put them in a folder and
  pass `--assets that_folder`.
- `tests/qgis_check.py out.gpkg render.png` checks a GeoPackage with PyQGIS: layers, styles, geometry validity,
  overlaps and rendering.

A 2048 × 2048 px map takes about 3 minutes on a laptop CPU.

## Training data

![Dataset overview](docs/img/dataset_overview.png)

[PerfectWin/georas2vec](https://huggingface.co/datasets/PerfectWin/georas2vec) contains 6 600 tiles of
512 × 512 px from **4 continents**. Each tile has pixel-exact unit instances and faults. Two kinds of tiles are
mixed:

- real USGS GMNA scans;
- official vector maps from 6 sources, rendered as realistic printed-and-scanned geological maps.

The code that builds the tiles is in [`dataset/`](dataset/).

![Dataset thumbnails](docs/img/dataset_thumbnails.png)

## Synthetic map generator: near-real scanned maps

Real scans with a matching official vector map are rare. GeoRas2Vec includes its own generator: it takes **any
geological vector map** and produces the scan a paper copy of it would have given, with pixel-exact ground truth.

![Real BRGM scan, new generator, previous generator](docs/img/synthetic_vs_real.jpg)

<sub>Calvados, 1:50 000. Left: the real BRGM scan. Centre: the new generator, from the official vector data of the
same place. Right: the previous generator. Colours differ on purpose: every tile is a new "edition" of the map. Scans © BRGM.</sub>

The map is not drawn and then filtered. It is **printed ink by ink, then scanned**:

- **printing**: translucent inks, halftone screens, slight misregistration between plates, paper grain, ageing, folds;
- **geology**: unit colours measured on 201 real sheets of the training split, patterns, contacts, faults with teeth,
  unit codes with leader lines, dips;
- **topographic base**: real IGN data in France, real terrain elsewhere, procedural relief when offline;
- **scanner**: blur, sharpening, correlated noise, 8-bit palettes, JPEG;
- **ground truth**: unit instances, faults, clean colour plate, seven ink masks, position of every printed text. The
  black plate is never shifted, and a boundary that cannot be seen by its colours always gets a printed line.

How close is it? Measured on 64 tiles of the Calvados sheets never looked at before the measurement. The renderer was
tuned on two other departments; an earlier, separate Calvados batch had revealed three defects, fixed beforehand.

| | real vs real | **new generator** | previous generator |
|---|---|---|---|
| distance to real scans (KID, 0 = same distribution) | 0.36 | **2.8** | 115.8 |
| mean gap over 19 physical statistics (in real IQR) | – | **0.38** | 3.26 |
| classifier on physical statistics (50 % = cannot tell) | 46 % | **85 %** | 100 % |
| classifier on deep features (50 % = cannot tell) | 50 % | **98 %** | 100 % |

**Not identical yet**: a classifier trained for this task still recognises the synthetic tiles, mostly from the
content of the topographic base. The effect on the trained network has not been measured yet, and the published
datasets were built before this generator.

```python
import sys; sys.path.insert(0, "dataset")
import geopandas as gpd, numpy as np, build_tiles as G

g = gpd.read_file("units.gpkg").to_crs("EPSG:3857")                  # any polygons with a code, an age and a lithology
units, table = G.build_units(g, "code", "code", "age", "lithology")
src = G.Source("my-map", "Europe", units, table, faults=None, px_range=(50, 50))
x0, y0, x1, y1 = g.total_bounds
image, instances, unit_ids, faults, meta = G.tile_from_window(src, x0, y1, px=50, rng=np.random.default_rng(0))
```

`image` is a 512 × 512 scan and `instances` its ground truth; another seed gives another edition. Allow a few seconds
per tile and per core. Compare your own tiles with real scans using `dataset/verify_realism.py`. Method, measurements
and limits: [`docs/SYNTHETIC_GENERATOR.md`](docs/SYNTHETIC_GENERATOR.md) (in French).

## Repository layout

| folder | content |
|---|---|
| `georas2vec/` | the pipeline: network, mutex watershed, vectorisation, OCR and naming, propagation, GeoPackage export |
| `scripts/vectorize.py` | command-line tool |
| `tests/` | PyQGIS check of a produced GeoPackage |
| `dataset/` | builds the training tiles (real scans and synthetic rendering, see [`docs/SYNTHETIC_GENERATOR.md`](docs/SYNTHETIC_GENERATOR.md)) |
| `training/` | network training (`train.py`) and every evaluation used for the numbers above (`eval/`) |
| `docs/img/` | figures |

## Limitations

- **Names**: a unit whose code is never printed (or never readable) on the map stays unnamed.
- **Large background units**: on sea and ice areas the map prints many texts that are not the unit's code (seamount
  labels, ages of the oceanic crust). GeoRas2Vec does not guess there: the right code is usually the first
  `suggestion` (e.g. `Q (50 %)` for the sea floor), to be confirmed by the user.
- **Real printed legends**: matching a printed legend swatch to its polygons on the scan by colour is unreliable
  when the legend has hundreds of similar entries; pattern-aware matching is work in progress.
- **Similar colours**: sibling units with almost the same colour are hard to separate without text, for example
  `lK` and `K`, or the pale yellows of Quaternary and Tertiary. Most propagation errors come from such pairs.
- **Slivers**: very small polygons (&lt; ~40 px) and thin slivers along boundaries.
- **Block edges**: on large maps, unnamed areas can show straight cuts at the 2048 px block edges. Overlapping
  blocks are planned.
- **Coverage**: evaluated mostly on North-American real scans. Other map series may need a legend CSV with
  swatch boxes.
- **Detailed maps with a topographic background** (e.g. BRGM 1:50 000): v0.8 handles the background, but small
  units are often merged (45.8 % recovered on the French test sheet, 63.4 % with v0.7), and on real sheets the
  separator still labels many roads as faults (the segmentation network is not misled). Every training run and
  diagnostic, including the failed ones, is in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Citation

```bibtex
@misc{tony2026georas2vec,
  title  = {GeoRas2Vec: from scanned geological maps to vector units, faults and names},
  author = {Winter Tony},
  year   = {2026},
  url    = {https://github.com/PerfectWin7777/georas2vec}
}
```

## Licence

Code: [Apache-2.0](LICENSE). Model weights and dataset (Hugging Face): CC BY-SA 4.0, because the training data include
CC BY-SA sources.

## Author

**Winter Tony**
