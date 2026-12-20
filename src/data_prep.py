"""
data_prep.py
============
Data loading and feature-engineering utilities for the WSDream QoS
SVD-LightGBM regressor chain pipeline (paper Sections 3 and 4.1).

This module has no hidden global state besides the constants below, so
the same functions can be reused by the standalone experiment and by
the PE-FGL-aligned comparison adapter (pefgl_adapter.py).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from haversine import haversine_vector, Unit
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import category_encoders as ce

# Service IDs with incomplete/malformed metadata, excluded per the
# paper's preprocessing description (Section 4.1).
BAD_SERVICE_IDS = [4700, 4701, 4702]

# Country centroids used as a fallback when a service's *country* has no
# recorded coordinates at all to take a median from.
COUNTRY_CENTROID_LAT = {"Slovakia": 48.6690, "Cyprus": 35.1264}
COUNTRY_CENTROID_LON = {"Slovakia": 19.6990, "Cyprus": 33.4299}

# Categorical columns fed to BOTH the ordinal encoder and the target
# encoder. This duplication (ordinal + target encoding of the very same
# columns) matches your original notebook exactly -- it's left as-is
# rather than "fixed", since it's part of the configuration the paper's
# numbers were produced with. See README.md if you want to revisit it.
CAT_COLS = [
    "user_id", "service_id", "Service Provider",
    "Latitude_was_missing", "Longitude_was_missing",
    "AS_user", "AS_service",
]

NUM_FEATURES = [
    "Latitude_user", "Longitude_user",
    "Latitude_service", "Longitude_service",
    "distance_km",
]
CAT_FEATURES = [
    "user_id", "service_id", "Service Provider", "WSDL Address",
    "Latitude_was_missing", "Longitude_was_missing",
    "AS_user", "AS_service",
]
FEATURE_COLS = CAT_FEATURES + NUM_FEATURES
CAT_INDICES = list(range(len(CAT_COLS)))  # ordinal-encoded cats come first in the transformed matrix


def load_interactions(path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the raw interactions CSV and apply the paper's exclusion rules.

    Returns
    -------
    X_all : DataFrame with columns ['user_id', 'service_id']
    y_all : DataFrame with columns ['response time', 'throughput']
    """
    df = pd.read_csv(path).dropna().reset_index(drop=True)
    df = df.rename(columns={"User ID": "user_id", "Service ID": "service_id"})
    df = df[~df["service_id"].isin(BAD_SERVICE_IDS)].reset_index(drop=True)

    X_all = df[["user_id", "service_id"]].copy()
    y_all = df[["response time", "throughput"]].copy()
    return X_all, y_all


def load_users(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns={"User ID": "user_id"})
    df["user_id"] = df["user_id"].astype("int32")
    df["Latitude"] = df["Latitude"].astype("float32")
    df["Longitude"] = df["Longitude"].astype("float32")
    return df


def load_services(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns={"Service ID": "service_id"}).drop_duplicates()
    df["service_id"] = df["service_id"].astype("int32")
    df["Country"] = df["Country"].astype("category")

    coord_cols = ["Latitude", "Longitude"]
    for col in coord_cols:
        df[f"{col}_was_missing"] = df[col].isna().astype("int8")

    df[coord_cols] = (
        df.groupby("Country")[coord_cols]
          .transform(lambda x: x.fillna(x.median()))
    ).astype("float32")

    df["Latitude"] = df["Latitude"].fillna(df["Country"].map(COUNTRY_CENTROID_LAT)).astype("float32")
    df["Longitude"] = df["Longitude"].fillna(df["Country"].map(COUNTRY_CENTROID_LON)).astype("float32")
    return df

def load_wsdream_raw(dataset_dir: str = "dataset") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw WSDream Dataset #1 txt files (userlist.txt, wslist.txt,
    rtMatrix.txt, tpMatrix.txt) directly into X_all, y_all, users_df, services_df.
    """
    import os
    if not os.path.exists(dataset_dir):
        alt_dir = os.path.join("..", dataset_dir)
        if os.path.exists(alt_dir):
            dataset_dir = alt_dir

    userlist_path = os.path.join(dataset_dir, "userlist.txt")
    wslist_path = os.path.join(dataset_dir, "wslist.txt")
    rt_path = os.path.join(dataset_dir, "rtMatrix.txt")
    tp_path = os.path.join(dataset_dir, "tpMatrix.txt")

    users = pd.read_csv(userlist_path, sep="\t", skiprows=2, header=None, encoding="latin1")
    users.columns = ["user_id", "IP", "Country", "IP_No", "AS_user", "Latitude", "Longitude"]
    users["user_id"] = users["user_id"].astype("int32")
    users["Latitude"] = users["Latitude"].astype("float32")
    users["Longitude"] = users["Longitude"].astype("float32")

    services = pd.read_csv(wslist_path, sep="\t", skiprows=2, header=None, encoding="latin1")
    services.columns = ["service_id", "WSDL Address", "Service Provider", "IP", "Country", "IP_No", "AS_service", "Latitude", "Longitude"]
    services["service_id"] = services["service_id"].astype("int32")
    services["Country"] = services["Country"].astype("category")

    coord_cols = ["Latitude", "Longitude"]
    for col in coord_cols:
        services[f"{col}_was_missing"] = services[col].isna().astype("int8")

    services[coord_cols] = (
        services.groupby("Country", observed=False)[coord_cols]
          .transform(lambda x: x.fillna(x.median()))
    ).astype("float32")

    services["Latitude"] = services["Latitude"].fillna(services["Country"].map(COUNTRY_CENTROID_LAT)).astype("float32")
    services["Longitude"] = services["Longitude"].fillna(services["Country"].map(COUNTRY_CENTROID_LON)).astype("float32")

    services = services[~services["service_id"].isin(BAD_SERVICE_IDS)].reset_index(drop=True)

    rt = np.loadtxt(rt_path)
    tp = np.loadtxt(tp_path)

    user_idx, service_idx = np.where((rt != -1.0) & (tp != -1.0))
    X_all = pd.DataFrame({"user_id": user_idx.astype("int32"), "service_id": service_idx.astype("int32")})
    
    valid_mask = ~X_all["service_id"].isin(BAD_SERVICE_IDS)
    X_all = X_all[valid_mask].reset_index(drop=True)

    y_rt = rt[user_idx, service_idx][valid_mask]
    y_tp = tp[user_idx, service_idx][valid_mask]
    y_all = pd.DataFrame({"response time": y_rt.astype("float32"), "throughput": y_tp.astype("float32")})

    return X_all, y_all, users, services


def split_train_valid(X: pd.DataFrame, y, valid_frac: float = 0.05, seed: int = 0):
    """Train/validation split that stays well-defined even for tiny X.

    NOTE -- discrepancy to resolve: the paper text (Section 4.3) states a
    5% validation hold-out, but the original experiment notebook used
    valid_frac=0.2 (20%). This function defaults to 0.05 to match the
    paper text; pass valid_frac=0.2 explicitly if you want to reproduce
    the original notebook's numbers exactly instead. See README.md.
    """
    n = len(X)
    valid_size = int(round(valid_frac * n))
    valid_size = max(1, min(valid_size, n - 1))  # keep at least 1 sample on each side
    return train_test_split(X, y, test_size=valid_size, random_state=seed)


def prepare_interaction_data(X_ids: pd.DataFrame, y_rt: pd.Series,
                              users_df: pd.DataFrame, services_df: pd.DataFrame) -> pd.DataFrame:
    """Merge user/service metadata onto an (user_id, service_id) frame and
    add the haversine distance_km feature."""
    df = X_ids.copy()
    df["response_time"] = np.asarray(y_rt.values, dtype="float32")
    df["user_id"] = df["user_id"].astype("int32")
    df["service_id"] = df["service_id"].astype("int32")

    df = df.merge(users_df, on="user_id", how="left")
    df = df.merge(services_df, on="service_id", how="left", suffixes=("_user", "_service"))

    user_coords = df[["Latitude_user", "Longitude_user"]].to_numpy()
    service_coords = df[["Latitude_service", "Longitude_service"]].to_numpy()
    df["distance_km"] = haversine_vector(user_coords, service_coords, Unit.KILOMETERS).astype("float32")
    df["distance_km"] = df["distance_km"].fillna(df["distance_km"].median())

    float64_cols = df.select_dtypes(include="float64").columns
    if len(float64_cols) > 0:
        df[float64_cols] = df[float64_cols].astype("float32")
    return df


def build_feature_frame(X_ids: pd.DataFrame, y_rt: pd.Series,
                         users_df: pd.DataFrame, services_df: pd.DataFrame) -> pd.DataFrame:
    """prepare_interaction_data() + select just the modelling columns."""
    merged = prepare_interaction_data(X_ids, y_rt, users_df, services_df)
    feat = merged[FEATURE_COLS].copy()
    feat["WSDL Address"] = feat["WSDL Address"].fillna("")
    return feat


def build_preprocessor(te_smoothing: float, num_cols: List[str]) -> ColumnTransformer:
    """The shared ColumnTransformer: ordinal + target encoding for the
    categorical columns, TF-IDF on WSDL Address, passthrough for the
    numeric/latent columns."""
    return ColumnTransformer(
        transformers=[
            ("native_enc", ce.OrdinalEncoder(), CAT_COLS),
            ("target_enc", ce.TargetEncoder(smoothing=te_smoothing), CAT_COLS),
            ("tfidf", TfidfVectorizer(max_features=41, analyzer="word"), "WSDL Address"),
            ("passthrough", "passthrough", num_cols),
        ],
        remainder="drop",
        sparse_threshold=0,
    )
