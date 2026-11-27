# BrainScanAI : détection de tumeurs cérébrales en semi-supervisé

Projet 10 du parcours OpenClassrooms *Analysez des images médicales avec des méthodes semi-supervisées*.

Il s'agit de classer des IRM cérébrales (**normal / cancer**) à partir de seulement 100 images labellisées et de 1 406 images sans label. Le projet se déroule en quatre temps : extraction de features avec un CNN pré-entraîné, clustering pour poser des labels « faibles », entraînement semi-supervisé d'un CNN, puis comparaison avec l'approche supervisée.

## Contenu

| Fichier | Rôle |
|---|---|
| `01_exploration_donnees.ipynb` | Étape 1 : exploration, contrôle qualité, détection des doublons, inventaire |
| `02_features.ipynb` | Étape 2 : split train/test du jeu fort, prétraitement, extraction des embeddings ResNet50 et ResNet18 (3 couches), évaluation des modèles et des couches |
| `03_clustering.ipynb` | Étape 3 : ACP, t-SNE, K-Means, mélange gaussien et DBSCAN, ARI, contrôle du biais de luminosité, labels faibles (deux versions : IRM brutes et IRM égalisées) |
| `04_semi_supervise.ipynb` | Étape 4 : CNN ResNet18 (dernier bloc dégelé) entraîné sur les labels faibles puis sur le jeu fort, comparé au supervisé seul sur le même test, 5 graines, contrôle de luminosité, variante avec les labels faibles égalisés |
| `enonce.md` | Énoncé de la mission et des étapes |
| `fiche-metriques-classification.md` | Fiche mémo sur les métriques (rappel, F2, matrice de confusion, ARI) |
| `CLAUDE.md` | Contexte du projet pour Claude Code |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Données

Le dataset n'est pas versionné. Il faut extraire l'archive `mri_dataset_brain_cancer_oc.zip` fournie par OpenClassrooms à la racine du projet, pour obtenir :

```
mri_dataset_brain_cancer_oc/mri_dataset_brain_cancer_oc/
├── avec_labels/{cancer,normal}/
└── sans_label/
```

Exécutez ensuite les notebooks dans l'ordre. Le dossier `outputs/` (inventaire, figures, embeddings) est régénéré automatiquement.
