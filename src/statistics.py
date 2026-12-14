"""Shared statistical helpers for repeated-measures analyses."""

import warnings

import numpy as np
import statsmodels.formula.api as smf
from scipy import stats


def fit_mixed(formula, frame, group="participant_id", reml=False):
    """Fit a random-intercept model and keep the best converged optimiser solution."""
    best = None
    for method in ("lbfgs", "bfgs", "powell", "cg"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                result = smf.mixedlm(formula, frame, groups=frame[group]).fit(
                    reml=reml, method=method, maxiter=2000)
            except np.linalg.LinAlgError:
                continue
        if result.converged and np.isfinite(result.llf):
            if best is None or result.llf > best.llf:
                best = result
    if best is None:
        raise RuntimeError(f"No converged fit for: {formula}")
    return best


def explained_variance(result):
    """Marginal and conditional R² of a random-intercept model."""
    exog = np.asarray(result.model.exog, dtype=float)
    beta = np.asarray(result.fe_params, dtype=float)
    # silences spurious matmul warnings seen with some NumPy builds
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        fixed = float(np.var(exog @ beta))
    between, residual = float(result.cov_re.iloc[0, 0]), float(result.scale)
    total = fixed + between + residual
    return fixed / total, (fixed + between) / total


def marginal_r2(result):
    """Variance explained by the fixed effects."""
    return explained_variance(result)[0]


def likelihood_ratio(small, large):
    """Likelihood-ratio test for nested maximum-likelihood models."""
    chi2 = max(2 * (large.llf - small.llf), 0)
    df = len(large.fe_params) - len(small.fe_params)
    return chi2, df, stats.chi2.sf(chi2, df)
