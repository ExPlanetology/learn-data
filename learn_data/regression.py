# SPDX-FileCopyrightText: 2026 Dan J. Bower <dbower@eaps.ethz.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regression utilities for generating synthetic data, plotting, and parameter estimation."""

from dataclasses import dataclass

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import seaborn as sns
from numpy.random import Generator
from scipy.signal import savgol_filter
from scipy.stats import gaussian_kde
from sklearn.preprocessing import StandardScaler

NpFloat = npt.NDArray[np.float64]

SEED: int = 2
"""Random seed for reproducibility"""

rng: Generator = np.random.default_rng(SEED)
"""Random number generator instance initialized with a fixed seed for reproducibility"""


def generate_linear_data(
    m: float,
    c: float,
    num: int,
    x_range: tuple[float, float],
    x_noise_std: float | NpFloat = 0.0,
    y_noise_std: float | NpFloat = 0.0,
) -> tuple[NpFloat, NpFloat, NpFloat, NpFloat]:
    """Generates linear data points with optional Gaussian noise.

    Args:
        m: Slope of the linear function
        c: Intercept of the linear function
        num: Number of data points to generate
        x_range: Range (min, max) for true x values
        x_noise_std: Standard deviation of Gaussian noise added to x. Defaults to 0 for OLS/WLS.
        y_noise_std: Standard deviation of Gaussian noise added to y. Defaults to 0.

    Returns:
        Tuple of numpy arrays (x_true, x_obs, y_true, y_obs) representing the generated data points
    """
    x_true: NpFloat = np.linspace(*x_range, num=num)
    x_obs: NpFloat = x_true + rng.normal(0, x_noise_std, size=num)

    y_true: NpFloat = m * x_true + c
    y_obs: NpFloat = y_true + rng.normal(0, y_noise_std, size=num)

    return x_true, x_obs, y_true, y_obs


def plot_true_relationship_and_noisy_data(
    x_true, y_true, y_obs, y_noise_std, suffix=None, x_obs=None, x_noise_std=None
) -> tuple:
    """Plots the true relationship and the noisy data with error bars.

    Args:
        x_true: The true x values (without noise)
        y_true: The true y values (without noise)
        y_obs: The observed y values (with noise)
        y_noise_std: The standard deviation of the noise in the y values
        suffix: An optional suffix to add to the plot title
        x_obs: The observed x values (with noise), optional
        x_noise_std: The standard deviation of the noise in the x values, optional

    Returns:
        A tuple containing the figure and axes objects of the plot
    """
    fig, ax = plt.subplots()
    # Plot the true relationship
    ax.plot(x_true, y_true, "k--", label="True relationship (unknown with real data)")

    # Plot the noisy data with error bars
    if x_obs is not None and x_noise_std is not None:
        ax.errorbar(
            x_obs,
            y_obs,
            xerr=x_noise_std,
            yerr=y_noise_std,
            fmt="o",
            label="Noisy data",
            capsize=3,
            alpha=0.5,
        )
    else:
        ax.errorbar(
            x_true, y_obs, yerr=y_noise_std, fmt="o", label="Noisy data", capsize=3, alpha=0.5
        )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title = f"True relationship and Noisy Data {suffix}" if suffix else ""
    ax.set_title(title)
    ax.legend()

    return fig, ax


def plot_hdi_band(ax, x, y_samples, prob: float = 0.94, smooth: bool = True, **fill_kwargs):
    """Shades the highest density interval (HDI) of y as a band against x.

    This replaces ``az.plot_hdi``, which was removed in ArviZ 1.0. As with the old function,
    by default the HDI bounds are interpolated onto a regular grid of x values and smoothed
    with a Savitzky-Golay filter.

    Args:
        ax: Matplotlib axes to draw on
        x: The x values, shape (n,)
        y_samples: Samples of y at each x, with the last axis of length n and all leading axes
            treated as samples, e.g. (chain, draw, n) or (samples, n)
        prob: Probability mass contained in the HDI. Defaults to 0.94.
        smooth: Whether to interpolate and smooth the HDI bounds. Defaults to True.
        **fill_kwargs: Keyword arguments passed to ``ax.fill_between``, e.g. color, alpha, label

    Returns:
        The PolyCollection created by ``ax.fill_between``
    """
    x = np.asarray(x)
    y_samples = np.asarray(y_samples).reshape(-1, x.size)

    # az.hdi reduces over the last axis, so put the samples last: result has shape (n, 2)
    hdi = np.asarray(az.hdi(y_samples.T, prob=prob))

    order = np.argsort(x)
    x_band, lower, upper = x[order], hdi[order, 0], hdi[order, 1]

    if smooth:
        x_grid = np.linspace(x_band.min(), x_band.max(), 200)
        lower = savgol_filter(np.interp(x_grid, x_band, lower), 55, 2, mode="nearest")
        upper = savgol_filter(np.interp(x_grid, x_band, upper), 55, 2, mode="nearest")
        x_band = x_grid

    return ax.fill_between(x_band, lower, upper, **fill_kwargs)


def plot_corner(m_samples, c_samples) -> sns.PairGrid:
    """Plots a corner plot (pairplot) of the slope and intercept samples.

    Args:
        m_samples: Posterior samples for the slope parameter
        c_samples: Posterior samples for the intercept parameter

    Returns:
        A seaborn PairGrid object containing the corner plot
    """
    # Create a DataFrame for seaborn
    df_mc = pd.DataFrame({"Slope (m)": m_samples, "Intercept (c)": c_samples})

    # Corner plot (pairplot with kind='kde' for joint distribution)
    g = sns.pairplot(df_mc, kind="kde", diag_kind="kde", plot_kws={"fill": True}, corner=True)
    g.figure.suptitle("Corner Plot of Slope (m) vs Intercept (c)", y=1.02)

    return g


def joint_map_estimate(m_samples, c_samples) -> tuple[float, float]:
    """Estimates the mode of the joint distribution of slope and intercept from samples.

    This function estimates the most probable combination of slope and intercept (i.e., the mode
    of their joint distribution) given samples from that distribution. When the samples come from
    a Bayesian posterior (e.g. from MCMC), the mode is the maximum a posteriori (MAP) estimate. The
    function can also be applied to other samples, such as bootstrap samples, in which case the
    result is simply the mode of the bootstrap distribution. It uses a 2D Gaussian kernel density
    estimator (KDE) to approximate the joint probability density of the samples, then finds the
    grid point with the highest estimated density (the mode).

    Args:
        m_samples: Samples of the slope parameter
        c_samples: Samples of the intercept parameter

    Returns:
        A tuple (map_m, map_c) where:
            map_m: The mode (the MAP estimate, for posterior samples) of the slope parameter
            map_c: The mode (the MAP estimate, for posterior samples) of the intercept parameter
    """
    # Set number of grid points as a function of the number of samples
    n_grid = max(100, min(1000, len(m_samples) // 2))

    # Stack the slope and intercept samples into a 2D array for joint analysis
    # Each column is a sample: [ [m1, m2, ...], [c1, c2, ...] ]
    samples = np.vstack([m_samples, c_samples])

    kde = gaussian_kde(samples)

    # Create a grid of possible slope and intercept values covering the range of the samples
    m_grid = np.linspace(m_samples.min(), m_samples.max(), n_grid)
    c_grid = np.linspace(c_samples.min(), c_samples.max(), n_grid)
    M, C = np.meshgrid(m_grid, c_grid)
    positions = np.vstack([M.ravel(), C.ravel()])

    # Evaluate the estimated density at each point on the grid
    # This gives us a smooth estimate of how likely each (slope, intercept) pair is
    # The result is reshaped to match the grid shape
    density = kde(positions).reshape(M.shape)

    # Find the grid point with the highest estimated density (the mode of the joint distribution)
    max_idx = np.unravel_index(np.argmax(density), density.shape)
    map_m = M[max_idx]  # MAP estimate for slope
    map_c = C[max_idx]  # MAP estimate for intercept

    return map_m, map_c


@dataclass
class DataScaler:
    """Class to handle scaling of data and parameters for linear regression"""

    x_scaler: StandardScaler
    y_scaler: StandardScaler

    def __init__(self, x, y) -> None:
        self.x_scaler = StandardScaler()
        self.x_scaler.fit(x.reshape(-1, 1))
        self.y_scaler = StandardScaler()
        self.y_scaler.fit(y.reshape(-1, 1))

    def transform_x(self, x, x_noise_std=None):
        """Transforms the x data using the fitted scaler."""
        x_scaled = self.x_scaler.transform(x.reshape(-1, 1)).flatten()
        if x_noise_std is not None:
            x_noise_std_scaled = x_noise_std / self.x_scaler.scale_
            return x_scaled, x_noise_std_scaled
        else:
            return x_scaled

    def transform_y(self, y, y_noise_std=None):
        """Transforms the y data using the fitted scaler."""
        y_scaled = self.y_scaler.transform(y.reshape(-1, 1)).flatten()
        if y_noise_std is not None:
            y_noise_std_scaled = y_noise_std / self.y_scaler.scale_
            return y_scaled, y_noise_std_scaled
        else:
            return y_scaled

    def inverse_transform_y(self, y_scaled):
        """Transforms the y data back to original units."""
        y_original = self.y_scaler.inverse_transform(y_scaled)
        return y_original

    def scaled_parameters_to_original(self, slope, intercept):
        """Scales the slope and intercept from scaled units back to original units.

        Args:
            slope: The slope in scaled units
            intercept: The intercept in scaled units

        Returns:
            A tuple containing the slope and intercept in original units
        """
        slope_orig = slope * (self.y_scaler.scale_ / self.x_scaler.scale_)  # type: ignore
        intercept_orig = (
            self.y_scaler.mean_
            - slope_orig * self.x_scaler.mean_
            + intercept * self.y_scaler.scale_
        )
        return slope_orig, intercept_orig

    def original_parameters_to_scaled(
        self,
        slope,
        intercept,
    ) -> tuple:
        """Scales the slope and intercept from original units to scaled units.

        Args:
            slope: The slope in original units
            intercept: The intercept in original units

        Returns:
            A tuple containing the slope and intercept in scaled units
        """
        slope_scaled = slope / (self.y_scaler.scale_ / self.x_scaler.scale_)  # type: ignore
        intercept_scaled = (
            intercept - self.y_scaler.mean_ + slope * self.x_scaler.mean_
        ) / self.y_scaler.scale_

        return slope_scaled, intercept_scaled


def scaled_parameters_to_original(slope, intercept, standard_scaler) -> tuple:
    """Scales the slope and intercept from scaled units back to original units.

    Args:
        slope: The slope in scaled units
        intercept: The intercept in scaled units
        standard_scaler: The StandardScaler instance used for scaling the data

    Returns:
        A tuple containing the slope and intercept in original units
    """
    slope_orig = slope * (standard_scaler.scale_[1] / standard_scaler.scale_[0])
    intercept_orig = (
        standard_scaler.mean_[1]
        - slope_orig * standard_scaler.mean_[0]
        + intercept * standard_scaler.scale_[1]
    )
    return slope_orig, intercept_orig


def original_parameters_to_scaled(slope, intercept, standard_scaler) -> tuple:
    """Scales the slope and intercept from original units to scaled units.

    Args:
        slope: The slope in original units
        intercept: The intercept in original units
        standard_scaler: The StandardScaler instance used for scaling the data

    Returns:
        A tuple containing the slope and intercept in scaled units
    """
    slope_scaled = slope / (standard_scaler.scale_[1] / standard_scaler.scale_[0])
    intercept_scaled = (
        intercept - standard_scaler.mean_[1] + slope * standard_scaler.mean_[0]
    ) / standard_scaler.scale_[1]

    return slope_scaled, intercept_scaled
