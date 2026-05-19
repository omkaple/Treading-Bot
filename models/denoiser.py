"""
Feature Denoiser — Marchenko-Pastur Spectral Filtering
========================================================
Removes noise from the feature correlation matrix using
Random Matrix Theory (RMT).

The Marchenko-Pastur law defines the theoretical distribution
of eigenvalues for a random matrix. Eigenvalues BELOW this
threshold are "noise" and should be filtered out.

This is critical for financial ML because:
    - 90% of market data is noise
    - Models memorize noise patterns -> overfitting
    - Denoising forces the model to learn REAL signal only
"""

import numpy as np
from sklearn.preprocessing import StandardScaler


def marchenko_pastur_threshold(n_samples: int, n_features: int) -> float:
    """
    Calculate the Marchenko-Pastur upper bound.

    Eigenvalues above this threshold contain real signal.
    Eigenvalues below are indistinguishable from random noise.

    Parameters
    ----------
    n_samples : int
        Number of data points (rows).
    n_features : int
        Number of features (columns).

    Returns
    -------
    float
        Upper bound eigenvalue threshold.
    """
    q = n_samples / n_features
    lambda_plus = (1 + 1 / np.sqrt(q)) ** 2
    return lambda_plus


def denoise_correlation_matrix(X: np.ndarray, method: str = "constant_residual") -> np.ndarray:
    """
    Denoise a feature matrix using spectral filtering.

    Steps:
        1. Compute correlation matrix
        2. Eigendecompose
        3. Identify noise eigenvalues (below MP threshold)
        4. Replace noise eigenvalues with average noise eigenvalue
        5. Reconstruct the denoised correlation matrix
        6. Transform features using denoised structure

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Scaled feature matrix.
    method : str
        "constant_residual" or "targeted_shrinkage"

    Returns
    -------
    np.ndarray
        Denoised feature matrix, same shape as input.
    """
    n_samples, n_features = X.shape

    if n_features < 2 or n_samples < n_features:
        return X  # Can't denoise with too few samples

    # Compute correlation matrix
    corr = np.corrcoef(X.T)

    # Handle NaN/Inf in correlation matrix
    corr = np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0)
    np.fill_diagonal(corr, 1.0)

    # Eigendecompose
    eigenvalues, eigenvectors = np.linalg.eigh(corr)

    # Sort descending
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Marchenko-Pastur threshold
    mp_threshold = marchenko_pastur_threshold(n_samples, n_features)

    # Identify signal vs noise eigenvalues
    n_signal = np.sum(eigenvalues > mp_threshold)
    n_noise = n_features - n_signal

    if n_noise == 0 or n_signal == 0:
        return X  # All signal or all noise, can't denoise

    if method == "constant_residual":
        # Replace noise eigenvalues with their average
        noise_eigenvalues = eigenvalues[n_signal:]
        avg_noise = np.mean(noise_eigenvalues)
        eigenvalues_denoised = eigenvalues.copy()
        eigenvalues_denoised[n_signal:] = avg_noise
    else:
        # Targeted shrinkage: shrink noise toward identity
        alpha = 0.5
        eigenvalues_denoised = eigenvalues.copy()
        for i in range(n_signal, n_features):
            eigenvalues_denoised[i] = alpha * eigenvalues[i] + (1 - alpha) * 1.0

    # Reconstruct denoised correlation matrix
    corr_denoised = eigenvectors @ np.diag(eigenvalues_denoised) @ eigenvectors.T

    # Normalize diagonal to 1.0
    d = np.sqrt(np.diag(corr_denoised))
    d = np.where(d > 0, d, 1e-10)
    corr_denoised = corr_denoised / np.outer(d, d)
    np.fill_diagonal(corr_denoised, 1.0)

    # Project features through denoised structure
    # Use PCA-like projection: keep signal eigenvectors, attenuate noise
    signal_vectors = eigenvectors[:, :n_signal]
    signal_values = eigenvalues_denoised[:n_signal]

    # Project X onto signal subspace and back
    X_projected = X @ signal_vectors  # Project to signal space
    X_denoised = X_projected @ signal_vectors.T  # Back to original space

    # Add small noise-level residual to maintain feature count
    noise_level = np.mean(eigenvalues[n_signal:]) if n_noise > 0 else 0.01
    residual = X - X_denoised
    X_final = X_denoised + residual * np.sqrt(noise_level / max(np.var(residual, axis=0).mean(), 1e-10))

    print(f"  Denoising: {n_signal} signal / {n_noise} noise eigenvalues "
          f"(MP threshold: {mp_threshold:.2f})")

    return X_final


class FeatureDenoiser:
    """
    Sklearn-compatible denoiser that fits on training data
    and transforms train/val/test consistently.
    """

    def __init__(self, method: str = "constant_residual"):
        self.method = method
        self.scaler = StandardScaler()
        self.n_signal = None
        self.eigenvectors_signal = None
        self.noise_level = None
        self.fitted = False

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit the denoiser on training data and return denoised features."""
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

        n_samples, n_features = X_scaled.shape
        if n_features < 2 or n_samples < n_features:
            self.fitted = False
            return X_scaled

        # Correlation matrix
        corr = np.corrcoef(X_scaled.T)
        corr = np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0)
        np.fill_diagonal(corr, 1.0)

        # Eigendecompose
        eigenvalues, eigenvectors = np.linalg.eigh(corr)
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # MP threshold
        mp_threshold = marchenko_pastur_threshold(n_samples, n_features)
        self.n_signal = max(int(np.sum(eigenvalues > mp_threshold)), 1)
        n_noise = n_features - self.n_signal

        # Store signal eigenvectors for transform
        self.eigenvectors_signal = eigenvectors[:, :self.n_signal]

        # Compute noise level
        if n_noise > 0:
            self.noise_level = np.mean(eigenvalues[self.n_signal:])
        else:
            self.noise_level = 0.01

        self.fitted = True

        print(f"  Denoiser fitted: {self.n_signal} signal / {n_noise} noise "
              f"(MP threshold: {mp_threshold:.2f})")

        return self._transform_internal(X_scaled)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform new data using fitted denoiser."""
        X_scaled = self.scaler.transform(X)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

        if not self.fitted:
            return X_scaled

        return self._transform_internal(X_scaled)

    def _transform_internal(self, X_scaled: np.ndarray) -> np.ndarray:
        """Internal transform using stored signal eigenvectors."""
        X_proj = X_scaled @ self.eigenvectors_signal
        X_denoised = X_proj @ self.eigenvectors_signal.T

        residual = X_scaled - X_denoised
        res_var = np.var(residual, axis=0).mean()
        if res_var > 0:
            scale = np.sqrt(self.noise_level / res_var)
        else:
            scale = 0.0
        X_final = X_denoised + residual * min(scale, 1.0)

        return X_final
