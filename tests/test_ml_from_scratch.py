"""Testes da versão didática do ML (`src/risk/ml_from_scratch.py`).

Cada passo é conferido isoladamente e, no fim, o modelo feito do zero é
comparado com o pipeline real do motor (`MLScorer`) nos mesmos dados.
"""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.risk.evaluation import split_by_customer
from src.risk.ml_from_scratch import (
    ScratchLogisticRegression,
    Standardizer,
    average_precision,
    balanced_sample_weights,
    compare_with_sklearn,
    objective,
    sigmoid,
)
from src.risk.ml_score import ML_FEATURES, MLScorer, ml_feature_matrix

SEED = 42


@pytest.fixture(scope="module")
def data(risk_table):
    """Mesmas matrizes que o motor usa: split por cliente, seed 42."""
    split = split_by_customer(risk_table, seed=SEED)
    return {
        "split": split,
        "X_train": ml_feature_matrix(split.train),
        "X_test": ml_feature_matrix(split.test),
        "y_train": split.train["is_fraud"].astype(int),
        "y_test": split.test["is_fraud"].astype(int),
    }


@pytest.fixture(scope="module")
def scratch(data):
    return ScratchLogisticRegression().fit(data["X_train"], data["y_train"])


@pytest.fixture(scope="module")
def real_ml(data):
    return MLScorer(random_state=SEED).fit(data["split"].train)


# ---------------------------------------------------------------------------
# sigmoide
# ---------------------------------------------------------------------------


def test_sigmoid_of_zero_is_half():
    assert sigmoid(0.0) == 0.5


def test_sigmoid_is_symmetric_and_increasing():
    s = np.linspace(-10, 10, 201)
    p = sigmoid(s)
    assert np.allclose(p + sigmoid(-s), 1.0)
    assert np.all(np.diff(p) > 0)


def test_sigmoid_does_not_overflow():
    with np.errstate(over="raise", invalid="raise"):
        p = sigmoid(np.array([-1e6, -1000.0, 1000.0, 1e6]))
    assert np.isfinite(p).all()
    assert np.allclose(p, [0.0, 0.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# padronização e pesos de classe
# ---------------------------------------------------------------------------


def test_standardized_training_data_has_zero_mean_and_unit_deviation(data):
    X = data["X_train"].to_numpy()
    Z = Standardizer.fit(X).transform(X)
    assert np.allclose(Z.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(Z.std(axis=0), 1.0)


def test_standardizer_matches_the_sklearn_scaler(data):
    X = data["X_train"].to_numpy()
    ours, theirs = Standardizer.fit(X), StandardScaler().fit(X)
    assert np.allclose(ours.mean, theirs.mean_)
    assert np.allclose(ours.scale, theirs.scale_)


def test_standardizer_handles_a_constant_column():
    X = np.array([[1.0, 5.0], [3.0, 5.0]])
    Z = Standardizer.fit(X).transform(X)
    assert np.allclose(Z, [[-1.0, 0.0], [1.0, 0.0]])


def test_balanced_weights_follow_the_formula_and_sum_to_n():
    y = np.array([1] * 3 + [0] * 97)
    w = balanced_sample_weights(y)
    assert np.allclose(w[y == 1], 100 / (2 * 3))
    assert np.allclose(w[y == 0], 100 / (2 * 97))
    assert w.sum() == pytest.approx(100)
    assert np.allclose(w, compute_sample_weight("balanced", y))


# ---------------------------------------------------------------------------
# gradiente e descida do gradiente
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("C", [1.0, 0.1])
def test_analytic_gradient_matches_finite_differences(C):
    rng = np.random.default_rng(SEED)
    Z = rng.normal(size=(60, 4))
    y = (rng.random(60) < 0.2).astype(float)
    sw = balanced_sample_weights(y)
    theta = rng.normal(scale=0.5, size=5)

    _, grad = objective(theta, Z, y, sw, C)
    h = 1e-6
    numeric = np.array(
        [
            (objective(theta + h * e, Z, y, sw, C)[0] - objective(theta - h * e, Z, y, sw, C)[0]) / (2 * h)
            for e in np.eye(len(theta))
        ]
    )
    assert np.abs(grad - numeric).max() < 1e-5


def test_fit_lowers_the_loss_at_every_step_and_converges(data, scratch):
    history = np.array(scratch.loss_history_)
    # theta = 0 dá p = 0,5 para todos; como os pesos somam n, a perda é n·ln 2
    assert history[0] == pytest.approx(len(data["y_train"]) * np.log(2))
    assert np.all(np.diff(history) <= 0)
    assert len(history) - 1 < scratch.max_iter  # parou pela tolerância

    y = data["y_train"].to_numpy(dtype=float)
    Z = scratch.scaler_.transform(data["X_train"].to_numpy())
    theta = np.r_[scratch.coef_, scratch.intercept_]
    _, grad = objective(theta, Z, y, balanced_sample_weights(y))
    assert np.linalg.norm(grad) < scratch.tol


# ---------------------------------------------------------------------------
# PR-AUC
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "y, score",
    [
        ([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]),
        ([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]),  # ordenação perfeita
        ([0, 0, 0, 1], [0.9, 0.8, 0.2, 0.1]),  # a única fraude em último
        ([1, 0, 1, 0, 1], [0.5, 0.5, 0.5, 0.2, 0.1]),  # empate no topo
        ([0, 1, 1, 0], [0.7, 0.7, 0.7, 0.7]),  # tudo empatado
        ([1, 0, 0, 1, 0, 1], [3, 3, 2, 2, 1, 1]),  # empates em todos os níveis
    ],
)
def test_average_precision_matches_sklearn(y, score):
    assert average_precision(y, score) == pytest.approx(average_precision_score(y, score), abs=1e-9)


def test_average_precision_matches_sklearn_on_many_ties():
    rng = np.random.default_rng(SEED)
    for _ in range(50):
        y = (rng.random(80) < 0.15).astype(int)
        y[0] = 1  # ao menos uma fraude
        score = rng.integers(0, 6, size=80)
        assert average_precision(y, score) == pytest.approx(average_precision_score(y, score), abs=1e-9)


def test_average_precision_needs_a_positive_case():
    with pytest.raises(ValueError):
        average_precision([0, 0], [0.2, 0.1])


# ---------------------------------------------------------------------------
# equivalência com o ML do motor
# ---------------------------------------------------------------------------


def test_scratch_model_is_equivalent_to_the_engine_model(data, real_ml):
    out = compare_with_sklearn(
        data["X_train"], data["y_train"], data["X_test"], data["y_test"], real_ml.pipeline
    )
    assert out["max_dif_coeficientes"] <= 0.01
    assert out["dif_intercepto"] <= 0.01
    assert out["max_dif_probabilidade"] <= 0.01
    # PR-AUC igual até 3 casas
    assert out["pr_auc_do_zero"] == pytest.approx(out["pr_auc_sklearn"], abs=5e-4)
    assert 0 < out["iteracoes"] < ScratchLogisticRegression().max_iter


def test_scratch_probability_matches_the_engine_ml_score(data, scratch, real_ml):
    ours = scratch.predict_proba(data["X_test"]) * 100
    assert np.abs(ours - real_ml.score(data["split"].test)).max() <= 1.0  # pontos de 0 a 100


# ---------------------------------------------------------------------------
# a conta de uma transação
# ---------------------------------------------------------------------------


def test_explain_adds_up_to_the_model_output(data, scratch):
    X = data["X_test"]
    frauds = np.flatnonzero(data["y_test"].to_numpy() == 1)[:5]
    for i in [0, 1, 2, *frauds]:
        row = X.iloc[[i]]
        detail = scratch.explain(row.to_numpy()[0], ML_FEATURES)

        assert detail["features"] == ML_FEATURES
        assert np.allclose(detail["valor"], row.to_numpy()[0])
        assert np.allclose(detail["contribuicao"], detail["coef"] * detail["z"])
        total = detail["contribuicao"].sum() + detail["intercepto"]
        assert total == pytest.approx(detail["soma"], rel=1e-12)
        assert total == pytest.approx(scratch.decision_function(row)[0], rel=1e-12)
        assert detail["probabilidade"] == pytest.approx(scratch.predict_proba(row)[0], rel=1e-12)
