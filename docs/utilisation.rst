Utilisation
===========

.. code-block:: python

   from gd_regression import GradientDescent

   modele = GradientDescent(regularize=True, lmbda=1.0, alpha=0.1,
                            epsilon=1e-12, random_state=0)
   modele.fit(X_train, y_train)

   print(modele.score(X_test, y_test))   # coefficient R2
   modele.plot()                         # convergence de la fonction coût

Les coefficients appris sont dans ``modele.parameters_`` (le biais est la
dernière ligne) ; ils sont exprimés en variables standardisées, donc
comparables entre eux.
