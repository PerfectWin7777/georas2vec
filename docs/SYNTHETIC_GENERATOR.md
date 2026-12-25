# Générateur de cartes scannées synthétiques

![vrai scan, nouveau générateur, ancien générateur](img/synthetic_vs_real.jpg)

*Calvados (014), 1/50 000 : à gauche le vrai scan BRGM, au centre et à droite la carte synthétique produite à partir du seul vecteur
BD Charm-50 de la même fenêtre. Les couleurs diffèrent volontairement : chaque tuile est une autre « édition ». Scans : © BRGM.*

## Principe

La carte n'est plus dessinée en aplats puis retouchée : elle est **imprimée encre par encre, puis numérisée**.

| fichier (`dataset/`) | rôle |
|---|---|
| `map_renderer.py` | l'édition : couleurs, figurés, contacts, failles, notations, pendages, habillage ; assemble les plaques |
| `print_model.py` | encres translucides, séparation CMJ, trame, repérage, papier, optique et bruit du scanner, palette 8 bits, JPEG |
| `topo_base.py` | fond topographique : IGN BD TOPO (France), relief mondial AWS, ou relief fractal hors ligne |
| `lettering.py`, `fonts/` | lettres de cartes (polices libres OFL), indices, grec |
| `palettes_real.json` | couleurs relevées sur 201 vraies feuilles du **split train** (`build_palette_bank.py`) |
| `verify_realism.py` | banc de mesure réel / synthétique |

Transmittances des encres, profil des traits, bruit, spectre et décimation du serveur d'images ont été mesurés sur de vrais scans du
Finistère (029) et de Haute-Savoie (074).

Vérité terrain : la plaque noire (contacts, failles) n'est jamais décalée ; image et masques viennent du même tableau d'unités. Une
limite sans trait n'est admise que si les deux couleurs se distinguent (ΔE > 9), sinon le trait est imprimé. Les tests
(`tests/test_map_renderer.py`) vérifient l'alignement, la visibilité des limites et le déterminisme par graine.

## Résultat

Réglage sur 029 et 074, puis mesure sur 64 tuiles (16 fenêtres tirées au hasard sur le vecteur) du Calvados. Une première série de
16 autres fenêtres du Calvados avait révélé trois défauts, corrigés avant cette mesure (décimation, figurés trop lourds, « Commune de »).

| | réel contre réel | nouveau | ancien |
|---|---|---|---|
| KID (ResNet-18, 0 = même distribution) | 0,36 | **2,8** | 115,8 |
| écart moyen de 19 statistiques physiques (en IQR réel) | – | **0,38** | 3,26 |
| C2ST, statistiques physiques (0,50 = indiscernable) | 0,46 | **0,85** | 1,00 |
| C2ST, activations profondes (0,50 = indiscernable) | 0,50 | 0,98 | 1,00 |

**Limite connue** : un classifieur entraîné pour cela reconnaît encore les tuiles synthétiques. L'écart subsiste après flou et passage en
gris : il tient au contenu du fond (l'IGN actuel n'a pas la rédaction des cartes de 1970-1990), pas à la texture d'impression. Les
styles régional et atlas ont été contrôlés à l'œil face à GMNA, pas mesurés.

## Usage

```bash
python dataset/verify_realism.py --real DOSSIER_REEL --syn nouveau=DOSSIER_SYN --out rapport.json
```

Compter quelques secondes par tuile et par cœur, plus le premier téléchargement du fond, gardé dans `GEORAS_TOPO_CACHE` (défaut
`~/.cache/georas2vec/topo`). Sans réseau, le fond fractal prend le relais ; `topo="offline"` l'impose.
