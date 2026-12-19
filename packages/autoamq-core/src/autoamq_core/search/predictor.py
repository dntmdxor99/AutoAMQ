"""Thin-Plate Spline RBF surrogate quality predictor."""

from __future__ import annotations

import numpy as np

from autoamq_core.ir.plan import SurrogatePredictorData


def _tps_phi(r: np.ndarray) -> np.ndarray:
    """Canonical Thin-Plate Spline RBF kernel: phi(r) = r^2 * ln(r) for r > 1e-12 else 0."""
    safe_r = np.maximum(r, 1e-12)
    return np.where(r > 1e-12, (r * r) * np.log(safe_r), 0.0)


class RBFSurrogatePredictor:
    """Thin-Plate Spline RBF surrogate model matching `SurrogatePredictorData` IR."""

    def __init__(self, spec_order: list[str], group_order: list[str]) -> None:
        self.spec_order = list(spec_order)
        self.group_order = list(group_order)
        self._spec_to_idx: dict[str, int] = {sid: i for i, sid in enumerate(self.spec_order)}
        self._centers: np.ndarray = np.empty((0, len(self.group_order)), dtype=np.float64)
        self._weights: np.ndarray = np.empty((0,), dtype=np.float64)
        self._bias: float = 0.0
        self._linear_weights: np.ndarray = np.zeros(len(self.group_order), dtype=np.float64)

    def encode(self, assignments: dict[str, str]) -> np.ndarray:
        """Encode a group-level assignment dict into an integer-valued float64 vector."""
        vec = np.zeros(len(self.group_order), dtype=np.float64)
        for j, group_id in enumerate(self.group_order):
            spec_id = assignments.get(group_id)
            if spec_id is None:
                continue
            if spec_id not in self._spec_to_idx:
                raise KeyError(
                    f"Spec '{spec_id}' for group '{group_id}' is not in spec_order={self.spec_order}."
                )
            vec[j] = float(self._spec_to_idx[spec_id])
        return vec

    def fit(self, samples: list[dict[str, str]], targets: list[float], reg: float = 1e-4) -> None:
        """Fit TPS RBF weights, bias, and linear tail via regularized linear solve."""
        if len(samples) != len(targets):
            raise ValueError(
                f"Number of samples ({len(samples)}) must match number of targets ({len(targets)})."
            )

        n_samples = len(samples)
        dim = len(self.group_order)

        if n_samples == 0:
            self._centers = np.empty((0, dim), dtype=np.float64)
            self._weights = np.empty((0,), dtype=np.float64)
            self._bias = 0.0
            self._linear_weights = np.zeros(dim, dtype=np.float64)
            return

        x_mat = np.stack([self.encode(s) for s in samples], axis=0)
        y_vec = np.asarray(targets, dtype=np.float64)

        if n_samples == 1:
            self._centers = x_mat
            self._weights = np.zeros(1, dtype=np.float64)
            self._bias = float(y_vec[0])
            self._linear_weights = np.zeros(dim, dtype=np.float64)
            return

        diff = x_mat[:, None, :] - x_mat[None, :, :]
        phi = _tps_phi(np.linalg.norm(diff, axis=-1))

        p_mat = np.column_stack([np.ones(n_samples, dtype=np.float64), x_mat])
        total_dim = n_samples + dim + 1
        lhs = np.zeros((total_dim, total_dim), dtype=np.float64)
        lhs[:n_samples, :n_samples] = phi + reg * np.eye(n_samples, dtype=np.float64)
        lhs[:n_samples, n_samples:] = p_mat
        lhs[n_samples:, :n_samples] = p_mat.T
        if n_samples <= dim + 1:
            lhs[n_samples:, n_samples:] = -max(reg, 1e-4) * np.eye(dim + 1, dtype=np.float64)

        rhs = np.zeros(total_dim, dtype=np.float64)
        rhs[:n_samples] = y_vec

        try:
            sol = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            sol, _, _, _ = np.linalg.lstsq(lhs, rhs, rcond=None)

        self._centers = x_mat
        self._weights = sol[:n_samples]
        self._bias = float(sol[n_samples])
        self._linear_weights = sol[n_samples + 1 :]

    def predict(self, assignments: dict[str, str]) -> float:
        """Predict quality loss for a single group assignment."""
        if self._centers.shape[0] == 0:
            return float(self._bias)
        x = self.encode(assignments)
        r = np.linalg.norm(self._centers - x[None, :], axis=-1)
        return float(np.dot(self._weights, _tps_phi(r)) + self._bias + np.dot(self._linear_weights, x))

    def predict_batch(self, batch: list[dict[str, str]]) -> list[float]:
        """Vectorized batch prediction."""
        if not batch:
            return []
        if self._centers.shape[0] == 0:
            return [float(self._bias)] * len(batch)
        x_mat = np.stack([self.encode(s) for s in batch], axis=0)
        r = np.linalg.norm(x_mat[:, None, :] - self._centers[None, :, :], axis=-1)
        preds = _tps_phi(r) @ self._weights + self._bias + x_mat @ self._linear_weights
        return [float(v) for v in preds]

    def to_ir(self) -> SurrogatePredictorData:
        """Serialize fitted parameters to Universal IR `SurrogatePredictorData`."""
        return SurrogatePredictorData(
            type="rbf_v1",
            spec_order=list(self.spec_order),
            group_order=list(self.group_order),
            centers=self._centers.tolist(),
            weights=self._weights.tolist(),
            bias=float(self._bias),
            linear_weights=self._linear_weights.tolist(),
            kernel="thin_plate_spline",
        )

    @classmethod
    def from_ir(cls, data: SurrogatePredictorData) -> RBFSurrogatePredictor:
        """Reconstruct predictor identically from `SurrogatePredictorData`."""
        predictor = cls(spec_order=data.spec_order, group_order=data.group_order)
        dim = len(data.group_order)
        predictor._centers = (
            np.asarray(data.centers, dtype=np.float64)
            if data.centers
            else np.empty((0, dim), dtype=np.float64)
        )
        predictor._weights = (
            np.asarray(data.weights, dtype=np.float64)
            if data.weights
            else np.empty((0,), dtype=np.float64)
        )
        predictor._bias = float(data.bias)
        predictor._linear_weights = (
            np.asarray(data.linear_weights, dtype=np.float64)
            if data.linear_weights
            else np.zeros(dim, dtype=np.float64)
        )
        return predictor
