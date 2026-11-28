"""Model zoo.

Every model is wrapped in a TransformedTargetRegressor so the same estimator
can be trained on raw salary or on log(salary) by flipping one argument.

`svr_unscaled` is kept on purpose: it's what the original version of this
repo effectively did (SVR() straight on grade/salary). With salaries in the
millions and the default epsilon=0.1, C=1.0, the epsilon-tube is useless and
C is tiny relative to the target scale, so the fit collapses to a near-flat
line around the median. It's the baseline for "what goes wrong".
"""

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

MODEL_NAMES = ["linear", "svr_unscaled", "svr", "dt", "rf"]
TARGETS = ["raw", "log"]


def _base(name, seed):
    if name == "linear":
        # on the log target this is the log-linear (constant growth rate) model
        return LinearRegression()
    if name == "svr_unscaled":
        return SVR()
    if name == "svr":
        return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.05))
    if name == "dt":
        return DecisionTreeRegressor(random_state=seed)
    if name == "rf":
        return RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1)
    raise KeyError(f"unknown model {name!r}, pick one of {MODEL_NAMES}")


def build_model(name, target="log", seed=0):
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    base = _base(name, seed)

    if name == "svr_unscaled":
        # no transform at all, that's the point of this one
        return base
    if target == "log":
        return TransformedTargetRegressor(base, func=np.log, inverse_func=np.exp, check_inverse=False)
    if name == "svr":
        # SVR needs a standardised target too, otherwise C/epsilon are meaningless
        return TransformedTargetRegressor(base, transformer=StandardScaler())
    return base


# Grids for nested LOO tuning. Kept small on purpose: with 11 training points
# per outer fold a big grid just overfits the inner CV.
PARAM_GRIDS = {
    "svr": {
        "C": [1, 10, 100, 1000],
        "gamma": [0.01, 0.1, 0.5, 1.0],
        "epsilon": [0.01, 0.05, 0.1],
    },
    "dt": {"max_depth": [2, 3, 4, None], "min_samples_leaf": [1, 2]},
    "rf": {"max_depth": [3, None], "min_samples_leaf": [1, 2]},
}


def grid_for(name, target):
    """Translate the short grid above into the nested param names sklearn wants."""
    grid = PARAM_GRIDS.get(name)
    if grid is None:
        return None
    if name == "svr":
        prefix = "regressor__svr__"
    elif target == "log":
        prefix = "regressor__"
    else:
        prefix = ""
    return {prefix + k: v for k, v in grid.items()}
