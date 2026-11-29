Théorie
=======

Modèle
------

Pour *n* observations et *k* variables, le modèle linéaire prédit

.. math::

   \hat{y} = X w + b

où :math:`w` regroupe les coefficients et :math:`b` est le biais.

Fonction coût
-------------

.. math::

   J(w, b) = \frac{1}{2n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2

Descente de gradient
--------------------

À chaque itération, on se déplace dans la direction opposée au gradient, avec
un pas :math:`\alpha` :

.. math::

   \theta \leftarrow \theta - \alpha \, \nabla J(\theta),
   \qquad \nabla J = \frac{1}{n} X^T (\hat{y} - y)

La descente s'arrête quand la variation relative du coût devient inférieure à
``epsilon``, ou après ``max_iter`` itérations.

Régularisation Ridge
--------------------

On ajoute une pénalité sur la taille des coefficients (le biais n'est pas
pénalisé) :

.. math::

   J_{\text{Ridge}} = J + \frac{\lambda}{2n}\sum_{j=1}^{k} w_j^2

Cela stabilise les coefficients lorsque les variables sont très corrélées.
Le paramètre :math:`\lambda` correspond à ``alpha`` dans
``sklearn.linear_model.Ridge``.

Normalisation
-------------

Chaque variable est standardisée (moyenne nulle, écart-type 1) avec les
statistiques de l'ensemble d'entraînement, ce qui évite toute fuite
d'information vers l'ensemble de test et rend la pénalité Ridge équitable
entre variables d'unités différentes.

Lasso et Elastic Net
--------------------

Le **Lasso** remplace la pénalité quadratique par une pénalité en valeur
absolue, et l'**Elastic Net** combine les deux (avec une part
:math:`\rho` pour la partie L1) :

.. math::

   J = \frac{1}{2n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2
       + \frac{\lambda}{n}\left[\rho \sum_{j=1}^{k} |w_j|
       + \frac{1-\rho}{2}\sum_{j=1}^{k} w_j^2\right]

Avec :math:`\rho = 0` on retrouve Ridge, avec :math:`\rho = 1` le Lasso.

La valeur absolue n'est pas dérivable en 0 : on utilise la méthode du
**gradient proximal**. Après chaque pas de descente, on applique un
*seuillage doux* à chaque coefficient :

.. math::

   w_j \leftarrow \operatorname{signe}(w_j)\,
   \max\left(|w_j| - \frac{\alpha\lambda\rho}{n},\, 0\right)

Les petits coefficients sont ainsi ramenés à **exactement 0** : le Lasso
effectue une sélection de variables, ce que ne fait pas Ridge. Au-delà d'une
valeur :math:`\lambda_{\max} = \max_j \left|X_j^T (y - \bar{y})\right|`
(variables standardisées), tous les coefficients sont nuls et le modèle ne
prédit plus que la moyenne.
