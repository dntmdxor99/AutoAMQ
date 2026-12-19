"""High-dimensional stable One-Hot Ridge surrogate quality predictor (`ridge_v1`)."""

from __future__ import annotations

import numpy as np

from autoamq.ir.plan import SurrogatePredictorData


class RidgeSurrogatePredictor:
    """Additive one-hot Ridge regression surrogate excluding locked/skipped constant groups.

    Avoids the thin-plate spline singular-matrix explosion (`cond ~ 1e20`) and arbitrary
    ordinal distances across heterogeneous quantization specs (`W4A16`, `W8A8_FP8`, `MXFP4`).
    Solves in dual space when `n_samples < n_features` for O(n^3) speed and numerical stability.
    """

    def __init__(
        self,
        spec_order: list[str],
        active_groups: list[str],
        ridge_alpha: float = 1.0,
    ) -> None:
        if ridge_alpha <= 0.0:
            raise ValueError(f"ridge_alpha must be positive, got {ridge_alpha}.")
        self.spec_order = list(spec_order)
        self.active_groups = list(active_groups)
        self.ridge_alpha = float(ridge_alpha)
        self._spec_to_idx: dict[str, int] = {sid: i for i, sid in enumerate(self.spec_order)}
        self._weights: np.ndarray = np.zeros(
            (len(self.active_groups), len(self.spec_order)), dtype=np.float64
        )
        self._bias: float = 0.0

    def encode_one_hot(self, assignments: dict[str, str]) -> np.ndarray:
        """Encode active group assignments into a flattened `(len(active_groups) * len(spec_order),)` vector."""
        n_groups = len(self.active_groups)
        n_specs = len(self.spec_order)
        vec = np.zeros((n_groups, n_specs), dtype=np.float64)
        for g_idx, group_id in enumerate(self.active_groups):
            spec_id = assignments.get(group_id)
            if spec_id is None:
                continue
            if spec_id not in self._spec_to_idx:
                raise KeyError(
                    f"Spec '{spec_id}' for group '{group_id}' is not in spec_order={self.spec_order}."
                )
            vec[g_idx, self._spec_to_idx[spec_id]] = 1.0
        return vec.reshape(-1)

    def fit(
        self,
        samples: list[dict[str, str]],
        targets: list[float],
        alpha: float | None = None,
    ) -> None:
        """Fit L2-regularized additive weights on exact-evaluated `(assignments, jsd)` pairs."""
        if len(samples) != len(targets):
            raise ValueError(
                f"Number of samples ({len(samples)}) must match number of targets ({len(targets)})."
            )

        reg = float(alpha) if alpha is not None else self.ridge_alpha
        n_samples = len(samples)
        n_groups = len(self.active_groups)
        n_specs = len(self.spec_order)
        n_features = n_groups * n_specs

        if n_samples == 0:
            self._weights = np.zeros((n_groups, n_specs), dtype=np.float64)
            self._bias = 0.0
            return

        y_vec = np.asarray(targets, dtype=np.float64)
        y_mean = float(np.mean(y_vec))

        if n_samples == 1 or n_features == 0:
            self._weights = np.zeros((n_groups, n_specs), dtype=np.float64)
            self._bias = y_mean
            return

        x_mat = np.stack([self.encode_one_hot(s) for s in samples], axis=0)
        x_mean = np.mean(x_mat, axis=0)
        xc = x_mat - x_mean[None, :]
        yc = y_vec - y_mean

        # Use dual ridge formulation when n_samples < n_features (typical LLM search regime).
        if n_samples < n_features:
            gram = xc @ xc.T + reg * np.eye(n_samples, dtype=np.float64)
            dual_coef = np.linalg.solve(gram, yc)
            w_flat = xc.T @ dual_coef
        else:
            lhs = xc.T @ xc + reg * np.eye(n_features, dtype=np.float64)
            rhs = xc.T @ yc
            w_flat = np.linalg.solve(lhs, rhs)

        self._weights = w_flat.reshape(n_groups, n_specs)
        self._bias = float(y_mean - np.dot(x_mean, w_flat))

    def predict(self, assignments: dict[str, str]) -> float:
        """Predict non-negative JSD quality loss for a single assignment dictionary."""
        if not self.active_groups or not self.spec_order:
            return max(0.0, float(self._bias))
        total = self._bias
        for g_idx, group_id in enumerate(self.active_groups):
            spec_id = assignments.get(group_id)
            if spec_id is None:
                continue
            s_idx = self._spec_to_idx.get(spec_id)
            if s_idx is None:
                raise KeyError(
                    f"Spec '{spec_id}' for group '{group_id}' is not in spec_order={self.spec_order}."
                )
            total += float(self._weights[g_idx, s_idx])
        return max(0.0, float(total))

    def predict_batch(self, batch: list[dict[str, str]]) -> list[float]:
        """Vectorized batch prediction."""
        if not batch:
            return []
        if not self.active_groups or not self.spec_order:
            val = max(0.0, float(self._bias))
            return [val] * len(batch)
        x_mat = np.stack([self.encode_one_hot(s) for s in batch], axis=0)
        preds = x_mat @ self._weights.reshape(-1) + self._bias
        return [max(0.0, float(v)) for v in preds]

    def to_ir(self) -> SurrogatePredictorData:
        """Serialize fitted parameters to Universal IR `SurrogatePredictorData` (`ridge_v1`)."""
        return SurrogatePredictorData(
            type="ridge_v1",
            active_groups=list(self.active_groups),
            spec_order=list(self.spec_order),
            weights=self._weights.tolist(),
            bias=float(self._bias),
            ridge_alpha=float(self.ridge_alpha),
        )

    @classmethod
    def from_ir(cls, data: SurrogatePredictorData) -> RidgeSurrogatePredictor:
        """Reconstruct predictor identically from `SurrogatePredictorData`."""
        predictor = cls(
            spec_order=data.spec_order,
            active_groups=data.active_groups,
            ridge_alpha=data.ridge_alpha,
        )
        n_groups = len(data.active_groups)
        n_specs = len(data.spec_order)
        predictor._weights = (
            np.asarray(data.weights, dtype=np.float64).reshape(n_groups, n_specs)
            if data.weights
            else np.zeros((n_groups, n_specs), dtype=np.float64)
        )
        predictor._bias = float(data.bias)
        return predictor
