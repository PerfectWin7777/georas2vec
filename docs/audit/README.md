# Audit Technique Complet — GeoRas2Vec (v0.8)

Ce dossier regroupe l'audit technique complet du dépôt `PerfectWin7777/georas2vec`, l'évaluation du dataset et de l'architecture, les simulations de scénarios, ainsi que la feuille de route et le plan d'entraînement vers une v2.0 autonome.

## Sommaire des rapports

1. [**01_dictionnaire_technique_complet.md**](01_dictionnaire_technique_complet.md) — Dictionnaire technique exhaustif (tous les modules, classes, fonctions, constantes, variables d'environnement, 7 modèles embarqués et dépendances).
2. [**02_audit_complet_capacites_et_limitations.md**](02_audit_complet_capacites_et_limitations.md) — Rapport d'audit complet (implémenté vs partiel vs absent), inventaire des 16 bugs vérifiés et cartographie des capacités sur 8 domaines.
3. [**03_simulations_scenarios_et_audit_dataset.md**](03_simulations_scenarios_et_audit_dataset.md) — Simulations sur 6 familles de scénarios + audit approfondi du dataset (biais, fuites de données, bugs du générateur) et stratégie Dataset v2.
4. [**04_evaluation_architecture_et_cible_v2.md**](04_evaluation_architecture_et_cible_v2.md) — Évaluation des algorithmes (améliorations sans réentraînement vs avec réentraînement) et schéma de l'architecture cible v2.0.
5. [**05_plan_entrainement_ressources_et_feuille_de_route.md**](05_plan_entrainement_ressources_et_feuille_de_route.md) — Plan d'entraînement en 5 étapes, inventaire des ressources/GPU/API/budgets et feuille de route vers l'autonomie (M0 → M4).

> **Note** : Les bugs critiques et majeurs identifiés lors de cet audit ont commencé à être corrigés dans le même commit (voir `tests/test_bugfixes.py`).
