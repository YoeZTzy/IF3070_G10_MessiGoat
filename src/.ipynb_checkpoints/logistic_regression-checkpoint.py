import numpy as np


class LogisticRegressionScratch:
    def __init__(
        self,
        learning_rate=0.1,
        epochs=100,
        random_state=42,
        regularization="none",
        reg_strength=0.0,
        l1_ratio=0.5,
    ):
        if regularization not in {"none", "l1", "l2", "elasticnet"}:
            raise ValueError("Pilih regularization: none, l1, l2, atau elasticnet.")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate harus positif dan berhingga.")
        if not isinstance(epochs, (int, np.integer)) or epochs < 1:
            raise ValueError("epochs harus bilangan bulat positif.")
        if not isinstance(random_state, (int, np.integer)) or random_state < 0:
            raise ValueError("random_state harus bilangan bulat nonnegatif.")
        if not np.isfinite(reg_strength) or reg_strength < 0:
            raise ValueError("reg_strength harus nonnegatif dan berhingga.")
        if not 0 <= l1_ratio <= 1:
            raise ValueError("l1_ratio harus berada di antara 0 dan 1.")

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_state = random_state
        self.regularization = regularization
        self.reg_strength = reg_strength
        self.l1_ratio = l1_ratio
        self.classes_ = np.array([0, 1])
        self.weights_ = None
        self.bias_ = 0.0
        self.loss_history_ = []

    @staticmethod
    def _sigmoid(scores):
        return np.exp(-np.logaddexp(0.0, -scores))

    @staticmethod
    def _validate_features(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError("X harus berupa matriks numerik berhingga dengan fitur.")
        return X

    def _penalty_strengths(self):
        strength = self.reg_strength
        if self.regularization == "l1":
            return strength, 0.0
        if self.regularization == "l2":
            return 0.0, strength
        if self.regularization == "elasticnet":
            return strength * self.l1_ratio, strength * (1 - self.l1_ratio)
        return 0.0, 0.0

    def fit(self, X, y):
        X = self._validate_features(X)
        y = np.asarray(y, dtype=float)
        if y.shape != (len(X),) or not np.array_equal(np.unique(y), self.classes_):
            raise ValueError("y harus berupa vektor yang cocok dengan X dan berisi kelas 0 dan 1.")

        rng = np.random.default_rng(self.random_state)
        weights = np.zeros(X.shape[1])
        bias = 0.0
        loss_history = []
        l1, l2 = self._penalty_strengths()

        for _ in range(self.epochs):
            for index in rng.permutation(len(y)):
                row = X[index]
                error = self._sigmoid(row @ weights + bias) - y[index]
                penalty_grad = l1 * np.sign(weights) + l2 * weights
                weights -= self.learning_rate * (error * row + penalty_grad)
                bias -= self.learning_rate * error

            scores = X @ weights + bias
            signed_scores = np.where(y == 1, -scores, scores)
            log_loss = np.logaddexp(0.0, signed_scores).mean()
            penalty = l1 * np.abs(weights).sum() + 0.5 * l2 * (weights @ weights)
            objective = log_loss + penalty
            if not np.isfinite(objective):
                raise ValueError("Loss tidak berhingga. Periksa scaling dan learning_rate.")
            loss_history.append(float(objective))

        self.weights_ = weights
        self.bias_ = float(bias)
        self.loss_history_ = loss_history
        return self

    def predict_proba(self, X):
        if self.weights_ is None:
            raise RuntimeError("Jalankan fit() atau load() sebelum memprediksi.")
        X = self._validate_features(X)
        if X.shape[1] != len(self.weights_):
            raise ValueError("Jumlah fitur harus sama dengan data saat training.")
        phishing = self._sigmoid(X @ self.weights_ + self.bias_)
        return np.column_stack((1.0 - phishing, phishing))

    def predict(self, X, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold harus berada di antara 0 dan 1.")
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def save(self, path):
        if self.weights_ is None:
            raise RuntimeError("Latih model sebelum menyimpannya.")
        with open(path, "wb") as model_file:
            np.savez(
                model_file,
                weights=self.weights_,
                bias=self.bias_,
                learning_rate=self.learning_rate,
                epochs=self.epochs,
                random_state=self.random_state,
                regularization=self.regularization,
                reg_strength=self.reg_strength,
                l1_ratio=self.l1_ratio,
                loss_history=self.loss_history_,
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            model = cls(
                learning_rate=data["learning_rate"].item(),
                epochs=data["epochs"].item(),
                random_state=data["random_state"].item(),
                regularization=data["regularization"].item(),
                reg_strength=data["reg_strength"].item(),
                l1_ratio=data["l1_ratio"].item(),
            )
            model.weights_ = data["weights"]
            model.bias_ = float(data["bias"].item())
            model.loss_history_ = data["loss_history"].tolist()
        return model