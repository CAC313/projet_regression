# Régression linéaire par descente de gradient

![tests](https://github.com/CAC313/projet_regression/actions/workflows/tests.yml/badge.svg)

Projet du cours « Algorithmie et utilisation de Python en analyse de données ».
Jeu de données : **Body Fat Prediction** (252 hommes, 13 mesures corporelles ;
cible : pourcentage de masse grasse `BodyFat`).

## Contenu

- `gd_regression/` : package Python avec la classe `GradientDescent`
  (descente de gradient, normalisation intégrée, régularisation Ridge).
- `notebooks/projet_regression.ipynb` : exploration des données, validation
  contre scikit-learn, valeurs aberrantes, choix de lambda, graphe des poids.
- `tests/` : tests automatiques (comparaison avec la solution exacte).
- `data/bodyfat.csv` : données.

## Installation

```bash
conda create -n regression python=3.11
conda activate regression
conda install numpy pandas matplotlib scikit-learn jupyter sphinx pytest
pip install -e .
```

## Utilisation

```python
from gd_regression import GradientDescent

modele = GradientDescent(regularize=True, lmbda=1.0, alpha=0.1,
                         epsilon=1e-12, random_state=0)
modele.fit(X_train, y_train)
print(modele.score(X_test, y_test))   # R2
modele.plot()                         # convergence de la fonction coût
```

Paramètres principaux : `regularize` (Ridge si True), `lmbda` (force de la
pénalité), `alpha` (pas), `normalize` (standardisation des variables, True par
défaut), `epsilon` (critère d'arrêt), `max_iter`, `random_state`.

## Tests

```bash
pytest -q
```

## Résultats principaux

- La classe donne les mêmes coefficients et le même R2 que scikit-learn.
- R2 de test moyen sur 20 découpages : environ 0,70 (écart-type 0,07).
- 6 lignes suspectes détectées (relation de Siri violée, taille de 29,5 pouces) :
  leur retrait ne change pas significativement le R2.
- Ridge (lambda = 1) donne un R2 de test équivalent au modèle simple ;
  au-delà de lambda = 10, le R2 baisse.

## Jalons

- 23/11/2026 : point de suivi
- 04/12/2026 : rendu et oral
