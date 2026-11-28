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
