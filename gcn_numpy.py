import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

class GCNClassifier(BaseEstimator, ClassifierMixin):
    """Two-layer GCN (Kipf & Welling) on a distance graph of solutions, as described in GNNAEA (Wang et al., 2024):
    edges where the Euclidean distance is below the rc-quantile of all pairwise distances, hidden size = input size,
    AdamW (lr 0.005, weight decay 0.01), a random fraction rs of the training nodes forms the graph in each epoch.
    Classification head only (the paper's regression head is not used). Pure NumPy, manual back-propagation."""
    def __init__(self, epochs=20, lr=0.005, weight_decay=0.01, rc=0.5, rs=0.7, random_state=0):
        self.epochs, self.lr, self.weight_decay, self.rc, self.rs, self.random_state = epochs, lr, weight_decay, rc, rs, random_state

    @staticmethod
    def _sqdist(A):
        s = (A ** 2).sum(1); return np.maximum(s[:, None] + s[None, :] - 2 * A @ A.T, 0)

    def _ahat(self, d2):
        n = len(d2); iu = np.triu_indices(n, 1); thr = np.partition(d2[iu], int(self.rc * len(iu[0])))[int(self.rc * len(iu[0]))]
        A = (d2 <= thr).astype(float); np.fill_diagonal(A, 0); A += np.eye(n)          # A~ = A + I
        dinv = 1 / np.sqrt(A.sum(1)); return A * dinv[:, None] * dinv[None, :]          # D~^-1/2 A~ D~^-1/2

    def _forward(self, Ah, X):
        Z1 = Ah @ X @ self.W[0] + self.b[0]; H1 = np.maximum(Z1, 0)
        Z2 = Ah @ H1 @ self.W[1] + self.b[1]; H2 = np.maximum(Z2, 0)
        L = H2 @ self.W[2] + self.b[2]; L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
        return Z1, H1, Z2, H2, P

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state); X = np.asarray(X, float); y = np.asarray(y)
        self.classes_ = np.unique(y); Y = (y[:, None] == self.classes_[None, :]).astype(float)
        D, C = X.shape[1], len(self.classes_); glorot = lambda a, b: rng.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b))
        self.W = [glorot(D, D), glorot(D, D), glorot(D, C)]; self.b = [np.zeros(D), np.zeros(D), np.zeros(C)]
        params = self.W + self.b; m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        D2 = self._sqdist(X); n = len(X); k = max(2, int(self.rs * n)); t = 0
        for _ in range(self.epochs):
            idx = rng.choice(n, k, replace=False); Ah = self._ahat(D2[np.ix_(idx, idx)]); Xs, Ys = X[idx], Y[idx]
            Z1, H1, Z2, H2, P = self._forward(Ah, Xs)
            dL = (P - Ys) / k
            gW2, gb2 = H2.T @ dL, dL.sum(0); dZ2 = (dL @ self.W[2].T) * (Z2 > 0)
            gW1, gb1 = (Ah @ H1).T @ dZ2, dZ2.sum(0); dZ1 = (Ah @ dZ2 @ self.W[1].T) * (Z1 > 0)
            gW0, gb0 = (Ah @ Xs).T @ dZ1, dZ1.sum(0)
            grads = [gW0, gW1, gW2, gb0, gb1, gb2]; t += 1
            for p, g, m_, v_ in zip(params, grads, m, v):
                p *= 1 - self.lr * self.weight_decay                                   # decoupled weight decay (AdamW)
                m_[:] = 0.9 * m_ + 0.1 * g; v_[:] = 0.999 * v_ + 0.001 * g * g
                p -= self.lr * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float); return self._forward(self._ahat(self._sqdist(X)), X)[-1]   # graph built over the given nodes only
    def predict(self, X): return self.classes_[self.predict_proba(X).argmax(1)]
