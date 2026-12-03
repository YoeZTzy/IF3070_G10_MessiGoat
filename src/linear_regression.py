import numpy as np


class LinearRegressionScratch:
    def __init__(
        self,
        learning_rate=0.01,
        epochs=1000,
        batch_size=None,
        regularization="none",
        reg_strength=0.0,
        random_state=42,
    ):
        if regularization not in {"none", "l1", "l2"}:
            raise ValueError("Pilih regularization: none, l1, atau l2.")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate harus positif dan berhingga.")
        if not isinstance(epochs, (int, np.integer)) or epochs < 1:
            raise ValueError("epochs harus bilangan bulat positif.")
        if batch_size is not None and (
            not isinstance(batch_size, (int, np.integer)) or batch_size < 1
        ):
            raise ValueError("batch_size harus None atau bilangan bulat positif.")
        if not np.isfinite(reg_strength) or reg_strength < 0:
            raise ValueError("reg_strength harus nonnegatif dan berhingga.")
        if not isinstance(random_state, (int, np.integer)) or random_state < 0:
            raise ValueError("random_state harus bilangan bulat nonnegatif.")

        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = None if batch_size is None else int(batch_size)
        self.regularization = regularization
        self.reg_strength = float(reg_strength)
        self.random_state = int(random_state)
        self.weights_ = None
        self.bias_ = 0.0
        self.loss_history_ = []

    @staticmethod
    def _validate_features(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError("X harus berupa matriks numerik 2D berhingga dan tidak kosong.")
        return X

    @staticmethod
    def _validate_target(y, n_samples):
        y = np.asarray(y, dtype=float)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.shape != (n_samples,) or not np.isfinite(y).all():
            raise ValueError("y harus berupa vektor 1D berhingga dengan panjang sama dengan X.")
        return y

    def compute_cost(self, X, y, weights, bias):
        error = (X @ weights + bias) - y
        mse_half = 0.5 * float(np.mean(error ** 2))
        if self.regularization == "l2":
            return mse_half + 0.5 * self.reg_strength * float(weights @ weights)
        if self.regularization == "l1":
            return mse_half + self.reg_strength * float(np.abs(weights).sum())
        return mse_half

    def compute_gradient(self, X, y, weights, bias):
        m = len(y)
        error = (X @ weights + bias) - y
        grad_w = (X.T @ error) / m
        if self.regularization == "l2":
            grad_w += self.reg_strength * weights
        elif self.regularization == "l1":
            grad_w += self.reg_strength * np.sign(weights)
        # Bias tidak ikut diregularisasi sesuai spesifikasi.
        grad_b = float(np.mean(error))
        return grad_w, grad_b

    def fit(self, X, y):
        X = self._validate_features(X)
        y = self._validate_target(y, len(X))

        n_samples, n_features = X.shape
        step = n_samples if self.batch_size is None else min(self.batch_size, n_samples)
        rng = np.random.default_rng(self.random_state)

        weights = np.zeros(n_features, dtype=float)
        bias = 0.0
        loss_history = []

        for _ in range(self.epochs):
            indices = rng.permutation(n_samples)
            for start in range(0, n_samples, step):
                batch_idx = indices[start : start + step]
                grad_w, grad_b = self.compute_gradient(
                    X[batch_idx], y[batch_idx], weights, bias
                )
                weights -= self.learning_rate * grad_w
                bias -= self.learning_rate * grad_b

            cost = self.compute_cost(X, y, weights, bias)
            if not np.isfinite(cost):
                raise ValueError("Cost tidak berhingga. Periksa scaling fitur dan learning_rate.")
            loss_history.append(cost)

        self.weights_ = weights
        self.bias_ = float(bias)
        self.loss_history_ = loss_history
        return self

    def fit_normal_equation(self, X, y):
        if self.regularization == "l1":
            raise ValueError("Normal equation tidak mendukung regularisasi L1.")

        X = self._validate_features(X)
        y = self._validate_target(y, len(X))

        n_samples, n_features = X.shape
        X_aug = np.column_stack((np.ones(n_samples, dtype=float), X))
        xtx = X_aug.T @ X_aug
        xty = X_aug.T @ y

        if self.regularization == "l2" and self.reg_strength > 0.0:
            reg_matrix = np.eye(n_features + 1, dtype=float)
            reg_matrix[0, 0] = 0.0
            system = xtx + (n_samples * self.reg_strength) * reg_matrix
            try:
                theta = np.linalg.solve(system, xty)
            except np.linalg.LinAlgError:
                theta = np.linalg.pinv(system) @ xty
        else:
            theta = np.linalg.pinv(xtx) @ xty

        self.bias_ = float(theta[0])
        self.weights_ = theta[1:]
        self.loss_history_ = [self.compute_cost(X, y, self.weights_, self.bias_)]
        return self

    def fit_coordinate_descent(self, X, y, tol=1e-6):
        # Cyclic Coordinate Descent (soft-thresholding, covariance/Gram updates, active set).
        # Ref: Friedman, Hastie, & Tibshirani (2010), JSS 33(1), 1-22 (doi:10.18637/jss.v033.i01);
        #      Tibshirani (1996), JRSS-B 58(1), 267-288.
        X = self._validate_features(X)
        y = self._validate_target(y, len(X))

        n_samples, n_features = X.shape
        x_mean = X.mean(axis=0)
        y_mean = float(y.mean())
        Xc = X - x_mean
        yc = y - y_mean

        # Precompute matriks Gram terpusat agar update koordinat O(p) per fitur (bias tidak diregularisasi).
        gram = (Xc.T @ Xc) / n_samples
        corr = (Xc.T @ yc) / n_samples
        diag = np.diag(gram).copy()

        weights = np.zeros(n_features, dtype=float)
        resid_corr = corr.copy()
        active = np.arange(n_features)
        alpha = self.reg_strength
        reg = self.regularization
        loss_history = []

        for step in range(self.epochs):
            max_diff = 0.0
            full_sweep = (step % 10 == 0)
            idx_set = np.arange(n_features) if full_sweep else active

            for j in idx_set:
                dj = diag[j]
                if dj <= 1e-12:
                    continue
                wj_old = weights[j]
                rho = resid_corr[j] + dj * wj_old
                if reg == "l1" and alpha > 0.0:
                    if rho > alpha:
                        wj_new = (rho - alpha) / dj
                    elif rho < -alpha:
                        wj_new = (rho + alpha) / dj
                    else:
                        wj_new = 0.0
                elif reg == "l2" and alpha > 0.0:
                    wj_new = rho / (dj + alpha)
                else:
                    wj_new = rho / dj

                diff = wj_new - wj_old
                if diff != 0.0:
                    weights[j] = wj_new
                    resid_corr -= gram[:, j] * diff
                    ad = abs(diff)
                    if ad > max_diff:
                        max_diff = ad

            if full_sweep:
                active = np.flatnonzero(weights)
                bias_now = y_mean - float(x_mean @ weights)
                loss_history.append(self.compute_cost(X, y, weights, bias_now))

            if max_diff < tol:
                if full_sweep:
                    break
                active = np.arange(n_features)

        self.weights_ = weights
        self.bias_ = float(y_mean - float(x_mean @ weights))
        if not loss_history:
            loss_history.append(self.compute_cost(X, y, self.weights_, self.bias_))
        self.loss_history_ = loss_history
        return self

    def predict(self, X):
        if self.weights_ is None:
            raise RuntimeError("Jalankan fit() atau load() sebelum memprediksi.")
        X = self._validate_features(X)
        if X.shape[1] != len(self.weights_):
            raise ValueError("Jumlah fitur harus sama dengan data saat training.")
        return X @ self.weights_ + self.bias_

    def save(self, path):
        if self.weights_ is None:
            raise RuntimeError("Latih model sebelum menyimpannya.")
        batch_size_value = -1 if self.batch_size is None else self.batch_size
        with open(path, "wb") as model_file:
            np.savez(
                model_file,
                weights=self.weights_,
                bias=self.bias_,
                learning_rate=self.learning_rate,
                epochs=self.epochs,
                batch_size=batch_size_value,
                regularization=self.regularization,
                reg_strength=self.reg_strength,
                random_state=self.random_state,
                loss_history=np.asarray(self.loss_history_, dtype=float),
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            raw_batch_size = int(data["batch_size"].item())
            model = cls(
                learning_rate=float(data["learning_rate"].item()),
                epochs=int(data["epochs"].item()),
                batch_size=None if raw_batch_size == -1 else raw_batch_size,
                regularization=str(data["regularization"].item()),
                reg_strength=float(data["reg_strength"].item()),
                random_state=int(data["random_state"].item()),
            )
            model.weights_ = np.asarray(data["weights"], dtype=float)
            model.bias_ = float(data["bias"].item())
            model.loss_history_ = data["loss_history"].tolist()
        return model
