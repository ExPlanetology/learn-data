# SPDX-FileCopyrightText: 2024 Dan J. Bower <dbower@eaps.ethz.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Core functions"""

import numpy as np
import numpy.typing as npt

NpFloat = npt.NDArray[np.float64]

rng = np.random.default_rng(seed=42)  # Create a new generator with a seed


def generate_linear_data(
    m: float,
    c: float,
    n_points: int,
    x_range: tuple[float, float],
    x_noise_std: float = 0.0,
    y_noise_std: float = 0.0,
) -> tuple[NpFloat, NpFloat]:
    """Generates linear data points with optional Gaussian noise.

    Args:
        m: Slope of the linear function
        c: Intercept of the linear function
        n_points: Number of data points to generate
        x_range: Range (min, max) for true x values
        x_noise_std: Standard deviation of Gaussian noise added to x. Defaults to 0 for OLS.
        y_noise_std: Standard deviation of Gaussian noise added to y. Defaults to 0.

    Returns:
        Tuple of numpy arrays (x, y) representing the generated data points
    """
    x_true: NpFloat = np.linspace(x_range[0], x_range[1], n_points)
    x_obs: NpFloat = x_true + rng.normal(0, x_noise_std, size=n_points)

    y_true: NpFloat = m * x_true + c
    y_obs: NpFloat = y_true + rng.normal(0, y_noise_std, size=n_points)

    return x_obs, y_obs
