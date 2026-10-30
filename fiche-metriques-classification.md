# Fiche mémo : métriques de classification

> Projet BrainScanAI : détection de tumeurs cérébrales (normal / cancéreux).
> Toutes les métriques se déduisent de la **matrice de confusion**.

---

## 1. Vocabulaire de base

La question posée au modèle : *« Cette image contient-elle une tumeur ? »*

- **Positif** = le modèle prédit « cancéreux » (classe 1)
- **Négatif** = le modèle prédit « normal » (classe 0)

Comment lire les noms : **Vrai/Faux** = le modèle a-t-il eu raison ? **Positif/Négatif** = qu'a-t-il prédit ?

| Nom | Sigle (FR / EN) | Signification |
|---|---|---|
| Vrai positif | VP / TP | Tumeur réelle, prédit « tumeur » ✅ |
| Vrai négatif | VN / TN | Patient sain, prédit « normal » ✅ |
| **Faux positif** | FP / FP | Patient sain, prédit « tumeur » ❌ : **fausse alerte** |
| **Faux négatif** | FN / FN | Tumeur réelle, prédit « normal » ❌ : **tumeur ratée** |

**Coût des erreurs dans ce projet :**

- **Faux positif** : examen complémentaire inutile, avec du stress et un coût. C'est rattrapable.
- **Faux négatif** : le patient malade repart sans diagnostic, et le traitement prend du retard. **C'est l'erreur la plus grave.**

---

## 2. La matrice de confusion

Exemple : **100 patients, dont 10 avec une tumeur**.

|  | **Prédit : tumeur** | **Prédit : normal** |
|---|---|---|
| **Réalité : tumeur (10)** | VP = 8 | FN = 2 |
| **Réalité : normal (90)** | FP = 10 | VN = 80 |

---

## 3. Les métriques

### Accuracy (exactitude)

> *Quelle part de réponses justes, toutes classes confondues ?*

```
Accuracy = (VP + VN) / Total = (8 + 80) / 100 = 88 %
```

⚠️ **Piège** : un modèle qui répond « normal » à tout le monde obtient 90 % d'accuracy, alors qu'il rate **100 % des tumeurs**. Dès que les classes sont déséquilibrées, l'accuracy trompe.

### Précision

> *Quand le modèle dit « tumeur », a-t-il raison ?* La fiabilité des alertes.

```
Précision = VP / (VP + FP) = 8 / (8 + 10) = 44 %
```

Précision faible = beaucoup de **fausses alertes**.

### Rappel (recall, ou sensibilité)

> *Parmi les vraies tumeurs, combien en a-t-on trouvé ?* Ce qu'on a manqué.

```
Rappel = VP / (VP + FN) = 8 / (8 + 2) = 80 %
```

Rappel faible = beaucoup de **tumeurs ratées**. **C'est la métrique prioritaire du projet.**

> 💡 **Moyen mnémotechnique**
> - **Précision** : on lit la **colonne** « Prédit : tumeur ». *Mes alertes sont-elles bonnes ?*
> - **Rappel** : on lit la **ligne** « Réalité : tumeur ». *Ai-je tout attrapé ?*

### Spécificité

> *Parmi les patients sains, combien sont reconnus comme sains ?* Le « rappel des négatifs ».

```
Spécificité = VN / (VN + FP) = 80 / 90 = 89 %
```

En médecine, on la présente souvent en duo avec la sensibilité.

### F1-score

> *Le compromis entre précision et rappel.*

```
F1 = 2 × (Précision × Rappel) / (Précision + Rappel)
   = 2 × (0,44 × 0,80) / (0,44 + 0,80) ≈ 57 %
```

C'est une **moyenne harmonique** : elle s'effondre dès que l'une des deux valeurs est mauvaise. Le modèle « tout normal » a un rappel de 0, donc un **F1 de 0**. Contrairement à l'accuracy, le F1 ne se fait pas piéger par le déséquilibre des classes.

### F-bêta (Fβ)

> *Un F1 qui donne plus de poids à l'une des deux métriques.*

```
Fβ = (1 + β²) × (Précision × Rappel) / (β² × Précision + Rappel)
```

- β = 1 : F1, précision et rappel ont le même poids
- **β = 2 : F2, le rappel compte davantage.** Adapté au dépistage médical.
- β = 0,5 : F0.5, la précision compte davantage

Sur l'exemple : **F2 ≈ 69 %**, contre un F1 de 57 %, parce que le bon rappel (80 %) est valorisé.

---

## 4. Le compromis précision / rappel (le seuil)

Le classifieur sort une **probabilité** (ex. 0,35 de chance que ce soit une tumeur), puis la compare à un **seuil**, 0,5 par défaut.

| Action sur le seuil | Effet | Rappel | Précision |
|---|---|---|---|
| **Baisser** (ex. 0,2) | Le modèle alerte plus souvent | ⬆️ | ⬇️ |
| **Monter** (ex. 0,8) | Le modèle alerte moins souvent | ⬇️ | ⬆️ |

👉 Pour la *definition of done*, on peut fixer un objectif comme : **rappel ≥ 95 % avec une précision acceptable**, puis ajuster le seuil pour l'atteindre.

---

## 5. En Python (scikit-learn)

```python
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             accuracy_score, precision_score, recall_score,
                             f1_score, fbeta_score, classification_report)

# y_true = vrais labels, y_pred = prédictions (1 = tumeur, 0 = normal)
print(confusion_matrix(y_true, y_pred))
print(classification_report(y_true, y_pred))      # précision, rappel, F1 par classe
print(fbeta_score(y_true, y_pred, beta=2))        # F2, qui favorise le rappel
ConfusionMatrixDisplay.from_predictions(y_true, y_pred)  # affichage graphique

# Ajuster le seuil à partir des probabilités
y_proba = model.predict_proba(X_test)[:, 1]       # proba de la classe "tumeur"
y_pred_seuil = (y_proba >= 0.2).astype(int)       # seuil abaissé pour gagner du rappel
```

⚠️ **Attention à l'ordre** : `confusion_matrix` de scikit-learn trie lignes et colonnes par ordre de label (0 puis 1). La disposition devient donc :

```
              Prédit 0   Prédit 1
Réalité 0  [[   VN         FP   ]
Réalité 1   [   FN         VP   ]]
```

Le **VP se trouve en bas à droite**, et non en haut à gauche comme dans le tableau de la section 2.

---

## 6. Récap pour le projet

| Métrique | Question | Importance ici |
|---|---|---|
| Accuracy | Quelle part de réponses justes ? | Faible, trompeuse si les classes sont déséquilibrées |
| Précision | Mes alertes sont-elles fiables ? | Moyenne |
| **Rappel** | **Ai-je trouvé toutes les tumeurs ?** | **Prioritaire** |
| Spécificité | Les sains sont-ils bien reconnus ? | Complément utile |
| F1 / **F2** | Quel compromis global ? | Métrique de synthèse (**F2** de préférence) |

**À retenir pour la présentation à Clara** : le choix de la métrique se justifie par le **coût d'un faux négatif** (une tumeur ratée). C'est pour ça qu'on privilégie le **rappel** et le **F2** plutôt que l'accuracy.

---

## 7. À ne pas confondre : l'ARI (étape 3)

L'**ARI** (*Adjusted Rand Index*) n'est **pas** une métrique de classification. Il mesure l'accord entre des **clusters** et les vrais labels :

- **1** = clusters parfaitement alignés avec les labels
- **≈ 0** = pas mieux que le hasard
- < 0 = pire que le hasard

On s'en sert pour vérifier que le clustering de l'étape 3 donne des « labels faibles » qui ont du sens. Il ne dépend pas des numéros donnés aux clusters : que le cluster 0 corresponde à « tumeur » ou à « normal », le score est le même.

```python
from sklearn.metrics import adjusted_rand_score
adjusted_rand_score(y_true_forts, clusters_predits)
```
