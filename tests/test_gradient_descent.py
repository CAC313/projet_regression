import numpy as np
import pytest

from gd_regression import GradientDescent


@pytest.fixture
def donnees():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3)) * np.array([30.0, 3.0, 10.0]) + np.array([180.0, 23.0, 45.0])
    y = X @ np.array([0.3, -1.0, 0.5]) + 5.0 + rng.normal(scale=0.5, size=200)
    return X, y


def solution_exacte(X, y, lmbda=0.0):
    """Solution en forme fermée (moindres carrés ou Ridge) sur variables standardisées."""
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)
    n, k = Xs.shape
    A = np.column_stack([Xs, np.ones(n)])
    P = np.eye(k + 1)
    P[-1, -1] = 0.0                      # le biais n'est pas pénalisé
    return np.linalg.solve(A.T @ A + lmbda * P, A.T @ y)


def test_fit_renvoie_self(donnees):
    X, y = donnees
    modele = GradientDescent(max_iter=10, random_state=0)
    assert modele.fit(X, y) is modele


def test_moindres_carres_egal_solution_exacte(donnees):
    X, y = donnees
    modele = GradientDescent(alpha=0.1, epsilon=1e-12, random_state=0).fit(X, y)
    assert np.allclose(modele.parameters_.ravel(), solution_exacte(X, y), atol=1e-4)


def test_ridge_egal_solution_exacte(donnees):
    X, y = donnees
    modele = GradientDescent(regularize=True, lmbda=10.0, alpha=0.1,
                             epsilon=1e-12, random_state=0).fit(X, y)
    assert np.allclose(modele.parameters_.ravel(), solution_exacte(X, y, 10.0), atol=1e-4)


def test_ridge_reduit_les_coefficients(donnees):
    X, y = donnees
    simple = GradientDescent(alpha=0.1, epsilon=1e-12, random_state=0).fit(X, y)
    ridge = GradientDescent(regularize=True, lmbda=100.0, alpha=0.1,
                            epsilon=1e-12, random_state=0).fit(X, y)
    assert np.linalg.norm(ridge.parameters_[:-1]) < np.linalg.norm(simple.parameters_[:-1])


def test_predict_et_score(donnees):
    X, y = donnees
    modele = GradientDescent(alpha=0.1, epsilon=1e-12, random_state=0).fit(X, y)
    assert modele.predict(X).shape == (200, 1)
    assert modele.score(X, y) > 0.99


def test_historique_du_cout_decroit(donnees):
    X, y = donnees
    modele = GradientDescent(alpha=0.1, random_state=0).fit(X, y)
    assert modele.cost_history_[0] > modele.cost_history_[-1]


def test_max_iter_est_respecte(donnees):
    X, y = donnees
    modele = GradientDescent(epsilon=1e-30, max_iter=5, random_state=0).fit(X, y)
    assert len(modele.cost_history_) == 5


def test_random_state_reproductible(donnees):
    X, y = donnees
    a = GradientDescent(random_state=3).fit(X, y)
    b = GradientDescent(random_state=3).fit(X, y)
    assert np.allclose(a.parameters_, b.parameters_)


def test_alpha_negatif_interdit():
    with pytest.raises(ValueError):
        GradientDescent(alpha=-1.0)


# ---------------------------------------------------------------------------
# Lasso et Elastic Net
# ---------------------------------------------------------------------------

@pytest.fixture
def donnees_creuses():
    """13 variables corrélées dont seulement 3 sont réellement utiles."""
    rng = np.random.default_rng(2)
    n, k = 201, 13
    commun = rng.normal(size=(n, 1))
    X = 0.8 * commun + 0.6 * rng.normal(size=(n, k))
    beta = np.zeros(k)
    beta[[0, 3, 7]] = [3.0, -2.0, 1.5]
    y = X @ beta + 19 + rng.normal(scale=2.0, size=n)
    return X, y


def ajuster(X, y, **params):
    return GradientDescent(regularize=True, alpha=0.1, epsilon=1e-14,
                           random_state=0, max_iter=200000, **params).fit(X, y)


def test_lasso_egal_sklearn(donnees_creuses):
    lm = pytest.importorskip("sklearn.linear_model")
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    X, y = donnees_creuses
    n = len(y)
    modele = ajuster(X, y, penalty="l1", lmbda=10.0)
    Xs = preprocessing.StandardScaler().fit_transform(X)
    ref = lm.Lasso(alpha=10.0 / n, tol=1e-12, max_iter=200000).fit(Xs, y)
    attendu = np.append(ref.coef_, ref.intercept_)
    assert np.allclose(modele.parameters_.ravel(), attendu, atol=1e-4)


def test_elasticnet_egal_sklearn(donnees_creuses):
    lm = pytest.importorskip("sklearn.linear_model")
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    X, y = donnees_creuses
    n = len(y)
    modele = ajuster(X, y, penalty="elasticnet", l1_ratio=0.5, lmbda=10.0)
    Xs = preprocessing.StandardScaler().fit_transform(X)
    ref = lm.ElasticNet(alpha=10.0 / n, l1_ratio=0.5, tol=1e-12, max_iter=200000).fit(Xs, y)
    attendu = np.append(ref.coef_, ref.intercept_)
    assert np.allclose(modele.parameters_.ravel(), attendu, atol=1e-4)


def test_lasso_annule_des_coefficients_mais_pas_ridge(donnees_creuses):
    X, y = donnees_creuses
    lasso = ajuster(X, y, penalty="l1", lmbda=30.0)
    ridge = ajuster(X, y, penalty="l2", lmbda=30.0)
    assert (lasso.parameters_[:-1] == 0).sum() >= 1
    assert (ridge.parameters_[:-1] == 0).sum() == 0


def test_elasticnet_cas_limites(donnees_creuses):
    X, y = donnees_creuses
    assert np.allclose(ajuster(X, y, penalty="elasticnet", l1_ratio=0.0, lmbda=10.0).parameters_,
                       ajuster(X, y, penalty="l2", lmbda=10.0).parameters_)
    assert np.allclose(ajuster(X, y, penalty="elasticnet", l1_ratio=1.0, lmbda=10.0).parameters_,
                       ajuster(X, y, penalty="l1", lmbda=10.0).parameters_)


def test_lasso_tout_nul_au_dela_de_lmbda_max(donnees_creuses):
    X, y = donnees_creuses
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)
    lmbda_max = np.abs(Xs.T @ (y - y.mean())).max()
    modele = ajuster(X, y, penalty="l1", lmbda=1.05 * lmbda_max)
    assert np.all(modele.parameters_[:-1] == 0)
    assert modele.parameters_[-1, 0] == pytest.approx(y.mean(), abs=1e-6)   # le biais n'est pas pénalisé


def test_penalty_et_l1_ratio_invalides():
    with pytest.raises(ValueError):
        GradientDescent(penalty="l3")
    with pytest.raises(ValueError):
        GradientDescent(l1_ratio=1.5)
