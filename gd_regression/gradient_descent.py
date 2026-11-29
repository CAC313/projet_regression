#!/usr/bin/env python3
#-*- coding: utf-8 -*-
"""Descente de gradient pour la régression linéaire, avec régularisation Ridge."""

import numpy as np
import matplotlib.pyplot as plt


class GradientDescent():
    r"""Régression linéaire par descente de gradient (Ridge, Lasso, Elastic Net).

    Le modèle prédit :math:`\hat{y} = Xw + b`. Les paramètres sont obtenus en
    minimisant la fonction coût

    .. math::

        J = \frac{1}{2n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2
            + \frac{\lambda}{n}\left[\rho \sum_{j=1}^{k} |w_j|
            + \frac{1-\rho}{2}\sum_{j=1}^{k} w_j^2\right]

    où le terme de pénalité n'est présent que si ``regularize=True`` et ne
    porte jamais sur le biais :math:`b`. Le paramètre :math:`\rho` vaut 0 pour
    Ridge (``penalty='l2'``), 1 pour Lasso (``penalty='l1'``) et ``l1_ratio``
    pour Elastic Net (``penalty='elasticnet'``).

    À chaque itération, les paramètres font un pas de descente de gradient
    :math:`\theta \leftarrow \theta - \alpha \nabla J`. La partie L1 n'étant pas
    dérivable en 0, elle est traitée par un *seuillage doux* après chaque pas
    (méthode du gradient proximal), ce qui permet d'obtenir des coefficients
    exactement nuls.

    Parameters
    ----------
    regularize : bool, default=False
        Si True, ajoute une pénalité au coût (voir ``penalty``).
    bias : bool, default=True
        Si True, une colonne de 1 est ajoutée aux variables pour estimer le
        biais.
    alpha : float, default=0.1
        Pas d'apprentissage (strictement positif).
    lmbda : float, default=1.0
        Force de la pénalité (positive ou nulle), utilisée seulement si
        ``regularize=True``. Pour ``penalty='l2'``, elle correspond au paramètre
        ``alpha`` de ``sklearn.linear_model.Ridge`` ; pour Lasso et Elastic Net,
        le ``alpha`` de scikit-learn vaut ``lmbda / n``.
    penalty : {'l2', 'l1', 'elasticnet'}, default='l2'
        Type de pénalité utilisé si ``regularize=True`` : Ridge, Lasso ou
        Elastic Net.
    l1_ratio : float, default=0.5
        Part de la pénalité L1 dans Elastic Net, entre 0 (Ridge) et 1 (Lasso).
        Utilisé seulement si ``penalty='elasticnet'``.
    normalize : bool, default=True
        Si True, les variables sont standardisées (moyenne nulle, écart-type 1)
        avec les statistiques apprises dans ``fit``, puis les mêmes
        statistiques sont appliquées dans ``predict`` et ``score``.
    epsilon : float, optional
        Seuil relatif du critère d'arrêt : la descente s'arrête quand le coût
        varie de moins de ``epsilon`` fois sa valeur précédente. Par défaut
        ``1e-10``.
    max_iter : int, default=100000
        Nombre maximal d'itérations.
    random_state : int, optional
        Graine de l'initialisation aléatoire des paramètres.

    Attributes
    ----------
    parameters_ : numpy.ndarray of shape (k + 1, 1)
        Paramètres estimés ; le biais est la dernière ligne. Si
        ``normalize=True``, les coefficients sont exprimés en variables
        standardisées. Disponible après l'appel à ``fit``.
    cost_history_ : list of float
        Valeur du coût à chaque itération.
    mean_ : numpy.ndarray or None
        Moyenne des variables apprise par ``fit`` (si ``normalize=True``).
    scale_ : numpy.ndarray or None
        Écart-type des variables appris par ``fit`` (si ``normalize=True``).

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(100, 2))
    >>> y = X @ np.array([2.0, -1.0]) + 3.0
    >>> modele = GradientDescent(epsilon=1e-12, random_state=0).fit(X, y)  # doctest: +ELLIPSIS
    <BLANKLINE>
    Finish: ... steps, cost function = ...
    >>> print(round(float(modele.score(X, y)), 3))
    1.0
    """

    def __init__(self, regularize=False, bias=True, alpha=0.1,
                 lmbda=1.0, penalty='l2', l1_ratio=0.5, normalize=True,
                 epsilon=None, max_iter=100000, random_state=None):
        self.regularize = regularize
        self.bias = bias
        if alpha <= 0:
            raise ValueError('Alpha parameter must be > 0. Here {}.'.format(alpha))
        self.alpha = alpha
        if lmbda < 0:
            raise ValueError('lmbda must be >= 0. Here {}.'.format(lmbda))
        self.lmbda = lmbda
        if penalty not in ('l2', 'l1', 'elasticnet'):
            raise ValueError("penalty must be 'l2', 'l1' or 'elasticnet'. Here {}.".format(penalty))
        if not 0 <= l1_ratio <= 1:
            raise ValueError('l1_ratio must be in [0, 1]. Here {}.'.format(l1_ratio))
        self.penalty = penalty
        self.l1_ratio = l1_ratio
        if epsilon is None:
            epsilon = 1e-10
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.normalize = normalize
        self.mean_ = None
        self.scale_ = None
        self.random_state = random_state
        self.cost_history_ = []

    def _scale(self, features):
        """Standardise les variables avec la moyenne et l'écart-type appris."""
        if not self.normalize:
            return features
        return (features - self.mean_) / self.scale_

    def _add_bias(self, features):
        """Ajoute une colonne de 1 (biais) à droite des variables."""
        intercept = np.ones(features.shape[0])
        features = np.column_stack([features, intercept])
        return features

    def _penalized(self, theta):
        """Retourne ``theta`` avec le biais mis à zéro (le biais n'est pas pénalisé)."""
        theta = theta.copy()
        if self.bias:
            theta[-1] = 0.0
        return theta

    def _l1_weight(self):
        """Part L1 de la pénalité : 0 (Ridge), 1 (Lasso) ou ``l1_ratio`` (Elastic Net)."""
        if self.penalty == 'l1':
            return 1.0
        if self.penalty == 'elasticnet':
            return self.l1_ratio
        return 0.0

    def _soft_threshold(self, theta, n):
        """Étape proximale de la pénalité L1 (seuillage doux, biais exclu).

        Parameters
        ----------
        theta : numpy.ndarray of shape (k, 1)
            Paramètres après le pas de gradient.
        n : int
            Nombre d'observations.

        Returns
        -------
        numpy.ndarray of shape (k, 1)
            Paramètres dont les petits coefficients ont été ramenés à 0.
        """
        rho = self._l1_weight()
        if rho == 0.0:
            return theta
        seuil = self.alpha * self.lmbda * rho / n
        res = np.sign(theta) * np.maximum(np.abs(theta) - seuil, 0.0)
        if self.bias:
            res[-1] = theta[-1]
        return res

    def hypothesis(self, x, theta):
        """Calcule les prédictions du modèle linéaire.

        Parameters
        ----------
        x : numpy.ndarray of shape (n, k)
            Variables d'entrée (avec la colonne de biais si ``bias=True``).
        theta : numpy.ndarray of shape (k, 1)
            Paramètres du modèle.

        Returns
        -------
        numpy.ndarray of shape (n, 1)
            Prédictions ``x @ theta``.
        """
        return np.dot(x, theta)

    def costFunction(self, yhat, y):
        """Calcule le coût quadratique moyen (divisé par 2).

        Parameters
        ----------
        yhat : numpy.ndarray of shape (n, 1)
            Valeurs prédites.
        y : numpy.ndarray of shape (n, 1)
            Valeurs observées.

        Returns
        -------
        float
            :math:`\\frac{1}{2n}\\sum (\\hat{y} - y)^2`.
        """
        return np.square(yhat - y).sum() / (2 * y.shape[0])

    def regCostFunction(self, yhat, y, lmb, theta):
        r"""Calcule le coût avec la pénalité choisie (le biais n'est pas pénalisé).

        Parameters
        ----------
        yhat : numpy.ndarray of shape (n, 1)
            Valeurs prédites.
        y : numpy.ndarray of shape (n, 1)
            Valeurs observées.
        lmb : float
            Force de la pénalité.
        theta : numpy.ndarray of shape (k, 1)
            Paramètres du modèle.

        Returns
        -------
        float
            Coût quadratique plus
            :math:`\frac{\lambda}{n}[\rho\sum|w_j| + \frac{1-\rho}{2}\sum w_j^2]`.
        """
        rho = self._l1_weight()
        w = self._penalized(theta)
        penalite = rho * np.abs(w).sum() + (1 - rho) / 2 * np.square(w).sum()
        return self.costFunction(yhat, y) + lmb / y.shape[0] * penalite

    def gradients(self, yhat, y, x):
        """Calcule le gradient du coût par rapport aux paramètres.

        Parameters
        ----------
        yhat : numpy.ndarray of shape (n, 1)
            Valeurs prédites.
        y : numpy.ndarray of shape (n, 1)
            Valeurs observées.
        x : numpy.ndarray of shape (n, k)
            Variables d'entrée (avec la colonne de biais si ``bias=True``).

        Returns
        -------
        numpy.ndarray of shape (k, 1)
            Gradient :math:`\\frac{1}{n} X^T (\\hat{y} - y)`.
        """
        return (((yhat - y) * x).sum(axis=0) / x.shape[0]).reshape(x.shape[1], 1)

    def regGradients(self, yhat, y, x, lmb, theta):
        """Calcule le gradient de la partie dérivable du coût pénalisé.

        La partie L1 n'est pas dérivable en 0 : elle est traitée séparément par
        ``_soft_threshold``. Ici, seule la partie L2 de la pénalité s'ajoute au
        gradient de l'erreur quadratique.

        Parameters
        ----------
        yhat : numpy.ndarray of shape (n, 1)
            Valeurs prédites.
        y : numpy.ndarray of shape (n, 1)
            Valeurs observées.
        x : numpy.ndarray of shape (n, k)
            Variables d'entrée (avec la colonne de biais si ``bias=True``).
        lmb : float
            Force de la pénalité.
        theta : numpy.ndarray of shape (k, 1)
            Paramètres du modèle.

        Returns
        -------
        numpy.ndarray of shape (k, 1)
            Gradient de l'erreur quadratique plus la partie L2 de la pénalité (le
            biais n'est pas pénalisé).
        """
        rho = self._l1_weight()
        return ((((yhat - y) * x).sum(axis=0) / x.shape[0]).reshape(x.shape[1], 1)
                + lmb / x.shape[0] * (1 - rho) * self._penalized(theta))

    def updateParameters(self, parameters, grads, alpha):
        """Fait un pas de descente de gradient.

        Parameters
        ----------
        parameters : numpy.ndarray of shape (k, 1)
            Paramètres actuels.
        grads : numpy.ndarray of shape (k, 1)
            Gradient du coût.
        alpha : float
            Pas d'apprentissage.

        Returns
        -------
        numpy.ndarray of shape (k, 1)
            Paramètres mis à jour ``parameters - alpha * grads``.
        """
        return parameters - alpha * grads

    def testCostFct(self, yhat, y, prevCostFct, epsilon):
        """Teste s'il faut continuer la descente (coût sans pénalité).

        Parameters
        ----------
        yhat : numpy.ndarray of shape (n, 1)
            Valeurs prédites.
        y : numpy.ndarray of shape (n, 1)
            Valeurs observées.
        prevCostFct : float
            Coût de l'itération précédente.
        epsilon : float
            Seuil relatif d'arrêt.

        Returns
        -------
        bool
            True si le coût a varié d'au moins ``epsilon * prevCostFct``.
        """
        return np.abs(self.costFunction(yhat, y) - prevCostFct) >= epsilon * prevCostFct

    def testRegCostFct(self, yhat, y, lmb, theta, prevCostFct, epsilon):
        """Teste s'il faut continuer la descente (coût avec pénalité Ridge).

        Parameters
        ----------
        yhat : numpy.ndarray of shape (n, 1)
            Valeurs prédites.
        y : numpy.ndarray of shape (n, 1)
            Valeurs observées.
        lmb : float
            Force de la pénalité.
        theta : numpy.ndarray of shape (k, 1)
            Paramètres du modèle.
        prevCostFct : float
            Coût de l'itération précédente.
        epsilon : float
            Seuil relatif d'arrêt.

        Returns
        -------
        bool
            True si le coût a varié d'au moins ``epsilon * prevCostFct``.
        """
        return np.abs(self.regCostFunction(yhat, y, lmb, theta) - prevCostFct) >= epsilon * prevCostFct

    def _classic_fit(self, features, target, parameters, predictions):
        """Descente de gradient sans régularisation."""
        costFct = 0
        count = 0
        while self.testCostFct(predictions, target, costFct, self.epsilon) and count < self.max_iter:
            count += 1
            costFct = self.costFunction(predictions, target)
            self.cost_history_.append(costFct)
            grads = self.gradients(predictions, target, features)
            parameters = self.updateParameters(parameters, grads, self.alpha)
            predictions = self.hypothesis(features, parameters)
            if count % 1000 == 0:
                print('%3i : cost function = {}'.format(costFct) % count)
        print("\nFinish: {} steps, cost function = {}".format(count, costFct))
        return parameters

    def _regularize_fit(self, features, target, parameters, predictions):
        """Descente de gradient avec pénalité (Ridge, Lasso ou Elastic Net)."""
        lmb = self.lmbda
        costFct = 0
        count = 0
        while self.testRegCostFct(predictions, target, lmb, parameters, costFct, self.epsilon) and count < self.max_iter:
            count += 1
            costFct = self.regCostFunction(predictions, target, lmb, parameters)
            self.cost_history_.append(costFct)
            grads = self.regGradients(predictions, target, features, lmb, parameters)
            parameters = self.updateParameters(parameters, grads, self.alpha)
            parameters = self._soft_threshold(parameters, features.shape[0])
            predictions = self.hypothesis(features, parameters)
            if count % 10 == 0:
                print('%3i : cost function = {}'.format(costFct) % count)
        print("\nFinish: {} steps, cost function = {}".format(count, costFct))
        return parameters

    def fit(self, features, label, parameters=None):
        """Entraîne le modèle par descente de gradient.

        Parameters
        ----------
        features : array-like of shape (n, k)
            Variables d'entrée.
        label : array-like of shape (n,) or (n, 1)
            Valeurs à prédire.
        parameters : numpy.ndarray of shape (k + 1, 1), optional
            Paramètres initiaux. Par défaut, tirés au hasard (voir
            ``random_state``).

        Returns
        -------
        self : GradientDescent
            Le modèle entraîné, ce qui permet d'enchaîner les appels.
        """
        features = np.asarray(features, dtype=float)
        target = np.asarray(label, dtype=float).reshape(-1, 1)
        if self.normalize:
            self.mean_ = features.mean(axis=0)
            self.scale_ = features.std(axis=0)
            self.scale_[self.scale_ == 0] = 1.0
        features = self._scale(features)
        if self.bias:
            features = self._add_bias(features)
        if parameters is None:
            n = features.shape[1]
            rng = np.random.default_rng(self.random_state)
            parameters = rng.random((n, 1))
        self.cost_history_ = []
        predictions = self.hypothesis(features, parameters)
        if self.regularize:
            self.parameters_ = self._regularize_fit(features, target, parameters, predictions)
        else:
            self.parameters_ = self._classic_fit(features, target, parameters, predictions)
        return self

    def predict(self, new_features):
        """Prédit les valeurs cibles pour de nouvelles observations.

        Parameters
        ----------
        new_features : array-like of shape (m, k)
            Variables d'entrée, dans les mêmes unités que celles données à
            ``fit`` (la standardisation est appliquée automatiquement).

        Returns
        -------
        numpy.ndarray of shape (m, 1)
            Valeurs prédites.
        """
        new_features = self._scale(np.asarray(new_features, dtype=float))
        if self.bias:
            new_features = self._add_bias(new_features)
        return self.hypothesis(new_features, self.parameters_)

    def score(self, features, label):
        r"""Calcule le coefficient de détermination :math:`R^2`.

        Parameters
        ----------
        features : array-like of shape (m, k)
            Variables d'entrée.
        label : array-like of shape (m,) or (m, 1)
            Valeurs observées.

        Returns
        -------
        float
            :math:`R^2 = 1 - SS_{res} / SS_{tot}`. Vaut 1 pour une prédiction
            parfaite et 0 pour un modèle qui prédit toujours la moyenne.
        """
        target = np.asarray(label, dtype=float).reshape(-1, 1)
        predictions = self.predict(np.asarray(features, dtype=float))
        ss_res = np.square(target - predictions).sum()
        ss_tot = np.square(target - target.mean()).sum()
        return 1 - ss_res / ss_tot

    def plot(self):
        """Affiche la convergence de la fonction coût en fonction des itérations."""
        plt.figure()
        plt.plot(self.cost_history_)
        plt.xlabel("Itération")
        plt.ylabel("Fonction coût")
        plt.title("Convergence de la descente de gradient")
        plt.show()
