"""Regressão Logística e PR-AUC implementadas do zero (NumPy) — versão DIDÁTICA.

O motor do Sentinel usa `sklearn.linear_model.LogisticRegression`
(`src/risk/ml_score.py`). Este módulo reimplementa, passo a passo, o que
essa chamada faz por dentro, para podermos explicar e demonstrar cada
conta — e prova que o resultado é o mesmo (`compare_with_sklearn`). O motor
NÃO usa este módulo: ele existe para explicar e conferir, não para decidir.

A entrada `X` são as 11 características de `ml_score.ml_feature_matrix`
(a velocidade já em escala log) e `y` é 1 para fraude, 0 para legítima.

Passos:
    1. padronização:   z_j = (x_j - média_j) / desvio_j
                       (média e desvio calculados só no treino)
    2. soma ponderada: s = b + sum_j w_j * z_j
    3. probabilidade:  p = 1 / (1 + e^(-s))                  (sigmoide)
    4. perda:          L(w, b) = 1/2 ||w||^2  +  C * sum_i peso_i * logloss_i
                       logloss_i = -[ y_i ln p_i + (1 - y_i) ln(1 - p_i) ]
    5. gradiente:      dL/dw = w + sum_i peso_i (p_i - y_i) z_i
                       dL/db =     sum_i peso_i (p_i - y_i)
    6. descida do gradiente: theta <- theta - passo * gradiente
                       parte de theta = 0; o passo começa em 0,001 e é
                       reduzido à metade até a perda cair o suficiente
                       (regra de Armijo); para quando ||gradiente|| < tol
    7. pesos de classe (class_weight="balanced"): peso_c = n / (2 * n_c)
    8. PR-AUC (average precision): sum_k (recall_k - recall_{k-1}) * precisão_k

Esta é exatamente a função-objetivo do sklearn (penalidade L2, C = 1; o
intercepto `b` não é penalizado). O que muda é o caminho até o mínimo: o
sklearn usa o otimizador L-BFGS e para com outra tolerância, por isso os
coeficientes coincidem até a 2ª ou 3ª casa, e não em todos os dígitos.

Atenção (vale para o modelo do motor também): `p` fica inflada pelos pesos
de classe — ordena por risco, mas não é probabilidade calibrada de fraude. E
os rótulos sintéticos foram gerados com os mesmos sinais que o modelo lê
(circularidade): nada aqui mede desempenho em fraude real.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigmoid(s: np.ndarray) -> np.ndarray:
    """Transforma qualquer número real em probabilidade (0 a 1)."""
    return 1.0 / (1.0 + np.exp(-np.clip(s, -500, 500)))


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        scale = X.std(axis=0)
        scale = np.where(scale == 0, 1.0, scale)
        return cls(X.mean(axis=0), scale)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.scale


def balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    """peso_c = n / (2 * n_c): a classe rara (fraude) pesa mais."""
    n = len(y)
    n1 = int(y.sum())
    n0 = n - n1
    return np.where(y == 1, n / (2 * n1), n / (2 * n0))


def objective(theta: np.ndarray, Z: np.ndarray, y: np.ndarray, sw: np.ndarray, C: float = 1.0):
    """Perda total e seu gradiente. theta = [w_1..w_k, b]."""
    w, b = theta[:-1], theta[-1]
    p = sigmoid(Z @ w + b)
    eps = 1e-12
    logloss = -(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    loss = 0.5 * (w @ w) + C * np.sum(sw * logloss)
    resid = C * sw * (p - y)
    grad = np.r_[w + Z.T @ resid, resid.sum()]
    return loss, grad


@dataclass
class ScratchLogisticRegression:
    """Regressão Logística com padronização, pesos de classe e penalidade L2."""

    C: float = 1.0
    max_iter: int = 5000
    tol: float = 1e-4
    coef_: np.ndarray | None = None
    intercept_: float | None = None
    scaler_: Standardizer | None = None
    loss_history_: list | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ScratchLogisticRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.scaler_ = Standardizer.fit(X)
        Z = self.scaler_.transform(X)
        sw = balanced_sample_weights(y)
        theta = np.zeros(Z.shape[1] + 1)
        loss, grad = objective(theta, Z, y, sw, self.C)
        history = [loss]
        for _ in range(self.max_iter):
            if np.linalg.norm(grad) < self.tol:
                break
            # busca de passo (backtracking): reduz o passo até a perda cair
            step = 1e-3
            while step > 1e-12:
                candidate = theta - step * grad
                new_loss, new_grad = objective(candidate, Z, y, sw, self.C)
                if new_loss <= loss - 0.5 * step * (grad @ grad):
                    break
                step /= 2
            theta, loss, grad = candidate, new_loss, new_grad
            history.append(loss)
        self.coef_, self.intercept_ = theta[:-1], float(theta[-1])
        self.loss_history_ = history
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(np.asarray(X, dtype=float))
        return Z @ self.coef_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """P(fraude) de cada linha, num vetor 1-D (o sklearn devolve duas
        colunas; aqui só a da fraude).
        """
        return sigmoid(self.decision_function(X))

    def explain(self, x: np.ndarray, feature_names: list[str]) -> dict:
        """Abre a conta de UMA transação: cada característica contribui com coef * z."""
        z = self.scaler_.transform(np.asarray(x, dtype=float).reshape(1, -1))[0]
        contributions = self.coef_ * z
        s = self.intercept_ + contributions.sum()
        return {
            "features": list(feature_names),
            "valor": np.asarray(x, dtype=float).ravel(),
            "z": z,
            "coef": self.coef_,
            "contribuicao": contributions,
            "intercepto": self.intercept_,
            "soma": float(s),
            "probabilidade": float(sigmoid(s)),
        }


def average_precision(y_true: np.ndarray, score: np.ndarray) -> float:
    """PR-AUC (average precision), do zero.

    Ordena do maior ao menor score; a cada limiar calcula precisão e recall;
    soma  (recall_k - recall_{k-1}) * precisão_k  — área sob a curva
    precisão-revocação, como o sklearn calcula.
    """
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    if y_true.sum() == 0:
        raise ValueError("average_precision precisa de ao menos um caso positivo")
    order = np.argsort(-score, kind="mergesort")
    y_sorted, s_sorted = y_true[order], score[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    # só vale cortar onde o score muda (empates entram juntos)
    last_of_tie = np.r_[np.where(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tp, fp = tp[last_of_tie], fp[last_of_tie]
    precision = tp / (tp + fp)
    recall = tp / y_true.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def compare_with_sklearn(X_train, y_train, X_test, y_test, sklearn_pipeline) -> dict:
    """Treina a versão do zero e compara com o pipeline do sklearn (mesmos dados)."""
    from sklearn.metrics import average_precision_score

    scratch = ScratchLogisticRegression().fit(X_train, y_train)
    p_sk = sklearn_pipeline.predict_proba(X_test)[:, 1]
    p_me = scratch.predict_proba(X_test)
    model = sklearn_pipeline.named_steps["model"]
    return {
        "max_dif_coeficientes": float(np.abs(scratch.coef_ - model.coef_[0]).max()),
        "dif_intercepto": float(abs(scratch.intercept_ - model.intercept_[0])),
        "max_dif_probabilidade": float(np.abs(p_me - p_sk).max()),
        "pr_auc_do_zero": average_precision(y_test, p_me),
        "pr_auc_sklearn": float(average_precision_score(y_test, p_sk)),
        "iteracoes": len(scratch.loss_history_) - 1,
    }
