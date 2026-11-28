#!/usr/bin/env python3
#-*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt


class GradientDescent():
    """Descente de gradient avec régularisation optionnelle.

    Parameters
    ----------
    regularize : bool
        Si True, la régularisation L2 est utilisée.
    bias : bool
        Si True, une colonne de biais (constante 1) est ajoutée aux features.
    alpha : float > 0
        Pas d'apprentissage utilisé lors de la mise à jour des paramètres.

    Attributes
    ----------
    parameters_ : 2d sequence of float
        Paramètres estimés par fit (une colonne). Disponible uniquement après
        l'appel à fit.
    """

    def __init__(self, regularize=False, bias=True, alpha=0.1,
                 lmbda=1.0,normalize=True, epsilon=None, max_iter=100000, random_state=None):
        self.regularize = regularize
        self.bias = bias
        if alpha <= 0:
            raise ValueError('Alpha parameter must be > 0. Here {}.'.format(alpha))
        self.alpha = alpha
        if lmbda < 0:
            raise ValueError('lmbda must be >= 0. Here {}.'.format(lmbda))
        self.lmbda = lmbda
        if epsilon is None:
            epsilon = 1e-10 if self.regularize else 1e-5
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.normalize = normalize
        self.mean_ = None
        self.scale_ = None
        self.random_state = random_state
        self.cost_history_ = []
    def _scale(self, features):
        """Standardise les variables avec la moyenne et l'écart-type appris dans fit."""
        if not self.normalize:
            return features
        return (features - self.mean_) / self.scale_    

    def _add_bias(self, features):
        intercept = np.ones(features.shape[0])
        features = np.column_stack([features, intercept])
        return features

    def hypothesis(self, x, theta):
        return np.dot(x, theta)

    def costFunction(self, yhat, y):
        return np.square(yhat - y).sum() / (2 * y.shape[0])

    def regCostFunction(self, yhat, y, lmb, theta):
        return self.costFunction(yhat, y) + lmb / (2 * y.shape[0]) * np.square(self._penalized(theta)).sum()
    def _penalized(self, theta):
        """Retourne theta sans le biais (le biais n'est pas pénalisé)."""
        theta = theta.copy()
        if self.bias:
            theta[-1] = 0.0
        return theta    

    def gradients(self, yhat, y, x):
        return (((yhat - y) * x).sum(axis=0) / x.shape[0]).reshape(x.shape[1], 1)

    def regGradients(self, yhat, y, x, lmb, theta):
        return (((yhat - y) * x).sum(axis=0) / x.shape[0]).reshape(x.shape[1], 1) + lmb / x.shape[0] * self._penalized(theta)

    def updateParameters(self, parameters, grads, alpha):
        return parameters - alpha * grads

    def testCostFct(self, yhat, y, prevCostFct, epsilon):
        return np.abs(self.costFunction(yhat, y) - prevCostFct) >= epsilon * prevCostFct

    def testRegCostFct(self, yhat, y, lmb, theta, prevCostFct, epsilon):
        return np.abs(self.regCostFunction(yhat, y, lmb, theta) - prevCostFct) >= epsilon * prevCostFct
        

    def _classic_fit(self, features, target, parameters, predictions):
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
        m = features.shape[0]
        lmb = self.lmbda
        costFct = 0
        count = 0
        while self.testRegCostFct(predictions, target, lmb, parameters, costFct, self.epsilon) and count < self.max_iter:
            count += 1
            costFct = self.regCostFunction(predictions, target, lmb, parameters)
            self.cost_history_.append(costFct)
            grads = self.regGradients(predictions, target, features, lmb, parameters)
            parameters = self.updateParameters(parameters, grads, self.alpha)
            predictions = self.hypothesis(features, parameters)
            if count % 10 == 0:
                print('%3i : cost function = {}'.format(costFct) % count)
        print("\nFinish: {} steps, cost function = {}".format(count, costFct))
        return parameters

    def fit(self, features, label, parameters=None):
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
        if self.bias:
            new_features = self._scale(np.asarray(new_features, dtype=float))
            new_features = self._add_bias(new_features)
        return self.hypothesis(new_features, self.parameters_)

    def score(self, features, label):
        """Calcule le coefficient de détermination R2."""
        target = np.asarray(label, dtype=float).reshape(-1, 1)
        predictions = self.predict(np.asarray(features, dtype=float))
        ss_res = np.square(target - predictions).sum()
        ss_tot = np.square(target - target.mean()).sum()
        return 1 - ss_res / ss_tot

    def plot(self):
        """Affiche la convergence de la fonction coût."""
        plt.figure()
        plt.plot(self.cost_history_)
        plt.xlabel("Itération")
        plt.ylabel("Fonction coût")
        plt.title("Convergence de la descente de gradient")
        plt.show()
