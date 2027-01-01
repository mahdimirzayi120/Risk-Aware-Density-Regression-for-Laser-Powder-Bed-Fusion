"""Input representations. Everything learned here is fitted on training rows only."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

CAT = ["material", "density_method", "atmosphere", "printed_geom"]
LOGS = ["P", "v", "hatch", "layer", "spot", "d50"]
RAW13 = ["P", "v", "hatch", "layer", "spot", "d50", "geom_factor", "ved", "line_energy",
         "areal_energy", "hatch_ratio", "layer_ratio", "spot_d50"]


def frame(d):
    X = d[["P", "v", "hatch", "layer", "spot", "d50", "geom_factor", "ved"] + CAT].copy()
    X["line_energy"] = d.P / d.v
    X["areal_energy"] = d.P / (d.v * d.hatch)
    X["hatch_ratio"] = d.hatch / d.spot
    X["layer_ratio"] = d.layer / d.spot
    X["spot_d50"] = 1000 * d.spot / d.d50
    return X


def transformer(kind):
    """raw : 13 raw/engineered numeric columns, standardised (Phase 2 draft representation)
    log : standardised log10 process variables + geometric factor (kernel / KNN / trees)
    rsm : log representation expanded to a full second-order response surface"""
    ohe = ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)
    if kind == "raw":
        return ColumnTransformer([("num", StandardScaler(), RAW13), ohe])
    log = make_pipeline(FunctionTransformer(np.log10), StandardScaler())
    base = ColumnTransformer([("log", log, LOGS), ("g", StandardScaler(), ["geom_factor"])])
    if kind == "log":
        return ColumnTransformer([("num", base, LOGS + ["geom_factor"]), ohe])
    if kind == "rsm":
        quad = make_pipeline(base, PolynomialFeatures(2, include_bias=False), StandardScaler())
        return ColumnTransformer([("num", quad, LOGS + ["geom_factor"]), ohe])
    raise ValueError(kind)
