# Classification de tumeurs cérébrales par IRM (CNN et transfer learning)

Projet de deep learning – Master 2 Data & Intelligence Artificielle (iTech University).

---

## 1. Objectif

Classer des images IRM cérébrales en **4 classes** :

| Classe | Description |
|---|---|
| `glioma` | Gliome |
| `meningioma` | Méningiome |
| `pituitary` | Tumeur de l'hypophyse |
| `notumor` | Pas de tumeur |

**Métrique prioritaire : le rappel.** En contexte médical, l'erreur la plus grave est le faux négatif (une tumeur classée « notumor »).

## 2. Données

- Source : [Brain Tumor MRI Dataset (Kaggle, masoudnickparvar)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- `Training` : 5 600 images (1 400 par classe), séparées en **4 760 images d'entraînement** et **840 de validation** (`validation_split = 0.15`, `seed = 42`)
- `Testing` : 1 600 images (400 par classe), utilisées uniquement pour l'évaluation finale

Le jeu de données n'est **pas inclus** dans ce dépôt : il faut le télécharger depuis Kaggle.

## 3. Démarche : 7 versions

| Version | Modèle | Idée |
|---|---|---|
| V1 | CNN from scratch | Modèle de base (128×128, niveaux de gris) |
| V2 | CNN from scratch | Amélioration de l'architecture + EarlyStopping |
| V3 | CNN from scratch | Blocs Conv → BatchNorm → MaxPool → Dropout 25 %, Dropout 50 % avant la sortie |
| V4 | MobileNetV2 (transfer learning) | Base gelée + nouvelle tête (GAP → Dropout 0,3 → Dense 4) |
| V5 | MobileNetV2 (fine-tuning) | Dégel partiel de la base, lr = 1e-5 |
| V6 | MobileNetV2 (fine-tuning) | Dégel plus profond |
| V7 | MobileNetV2 (fine-tuning) | Dégel le plus profond : **meilleur modèle** |

**Protocole commun**
- Optimiseur Adam (lr = 1e-3 pour V1–V4, 1e-5 en fine-tuning)
- Perte : `sparse_categorical_crossentropy`
- Batch de 32 images (149 lots par époque)
- `EarlyStopping` (sur `val_accuracy`) + `ReduceLROnPlateau` (lr ÷ 2 si la `val_loss` stagne)
- Prétraitement : redimensionnement + normalisation (couche `Rescaling` intégrée au modèle)
- Pas de retournement (flip) des images, pour conserver l'orientation anatomique de l'IRM

**Règle suivie :** si les performances du CNN sont insuffisantes, on passe au transfer learning.

## 4. Résultats

Accuracy (%) sur les 3 jeux de données :

| Version | Train | Validation | Test |
|---|---|---|---|
| V1 | 99,8 | 89,0 | 83,8 |
| V2 | 100 | 95,7 | 91,3 |
| V3 | 97,3 | 97,0 | 91,8 |
| V4 | 93,1 | 93,9 | 87,0 |
| V5 | 98,9 | 96,3 | 91,6 |
| V6 | 99,9 | 97,5 | 92,2 |
| **V7** | 99,9 | 97,7 | **93,6** |

### Meilleur modèle : V7

- Accuracy test : **93,6 %**
- AUC macro (One-vs-Rest) : **0,982**
- F1 macro : **0,935**
- **19 faux négatifs** (16 gliomes et 3 méningiomes classés « notumor ») : 98,4 % des tumeurs détectées
- **0 fausse alerte** : aucune image sans tumeur n'est classée comme tumeur

Rappel par classe :

| Classe | Rappel |
|---|---|
| glioma | 0,782 |
| meningioma | 0,970 |
| notumor | 1,000 |
| pituitary | 0,993 |

### Comparaison V3 (meilleur CNN) et V7 (meilleur modèle)

| Indicateur | V3 | V7 |
|---|---|---|
| Tumeurs classées « notumor » | 50 | **19** |
| Accuracy test (%) | 91,8 | **93,6** |
| F1 macro | 0,916 | **0,935** |
| AUC macro | 0,9795 | **0,9819** |

## 5. Limites

- Rappel du `glioma` ≈ 78 % : souvent confondu avec `meningioma`.
- Une seule base de données : les performances restent à vérifier sur d'autres hôpitaux et d'autres appareils IRM.
- Outil expérimental : un usage médical demanderait une validation clinique.

## 6. Perspectives

- Augmentation de données adaptée à l'IRM (sans flip)
- Autres architectures pré-entraînées (EfficientNet, ResNet…)
- Validation sur des jeux de données externes

## 7. Exécution

**Environnement :** Kaggle ou Google Colab (GPU recommandé), Python 3, **TensorFlow 2.21.0**.

1. Télécharger le dataset Kaggle `masoudnickparvar/brain-tumor-mri-dataset`.
2. Ouvrir `projet_CNN_brain_tumor_mri.ipynb`.
3. Adapter le chemin du dataset dans la première cellule de chargement des données.
4. Exécuter les cellules dans l'ordre (V1 → V7, puis l'évaluation).

Les résultats peuvent varier de 1 à 2 points d'une exécution à l'autre (initialisation aléatoire, GPU).

## 8. Contenu du dépôt

```
├── projet_CNN_brain_tumor_mri.ipynb   # notebook complet (V1–V7 + évaluation)
└── README.md
```

Une application de démonstration (React + FastAPI) a aussi été développée ; elle n'est pas incluse dans ce dépôt.
