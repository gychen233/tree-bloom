"""Fixed MLP scorer for the two-layer Learned Bloom benchmark."""

from collections.abc import Callable, Sequence

import numpy as np
from scipy.special import expit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


class MLPScorer:
    """One ReLU hidden layer with scaling folded into its input weights."""

    def __init__(
        self,
        feature_of: Callable[[str], tuple[float, ...]],
        training_keys: Sequence[str],
        labels: np.ndarray,
        seed: int,
        *,
        hidden_units: int = 16,
        early_stopping: bool = True,
    ) -> None:
        self.feature_of = feature_of
        self.feature_count = len(feature_of(training_keys[0]))
        scaler = StandardScaler()
        network = MLPClassifier(
            hidden_layer_sizes=(hidden_units,),
            batch_size=1024,
            early_stopping=early_stopping,
            max_iter=60,
            random_state=seed,
        )
        network.fit(scaler.fit_transform(self.feature_matrix(training_keys)), labels)

        self.input_weights = network.coefs_[0] / scaler.scale_[:, None]
        self.hidden_bias = network.intercepts_[0] - scaler.mean_ @ self.input_weights
        self.output_weights = network.coefs_[1][:, 0].copy()
        self.output_bias = network.intercepts_[1].copy()

    @property
    def size_bytes(self) -> int:
        return sum(
            array.nbytes
            for array in (self.input_weights, self.hidden_bias, self.output_weights, self.output_bias)
        )

    def __call__(self, keys: Sequence[str]) -> np.ndarray:
        return self.score_features(self.feature_matrix(keys))

    def score_features(self, features: np.ndarray) -> np.ndarray:
        # Use per-row contractions for the same scores in batch and single-key queries.
        hidden = np.maximum(0, np.einsum("ij,jk->ik", features, self.input_weights) + self.hidden_bias)
        return expit(np.einsum("ij,j->i", hidden, self.output_weights) + self.output_bias)

    def feature_matrix(self, keys: Sequence[str]) -> np.ndarray:
        return np.asarray([self.feature_of(key) for key in keys], dtype=np.float64).reshape(
            len(keys), self.feature_count
        )
