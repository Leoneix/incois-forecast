from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from src.features import load_feature_schema

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("infer")

QUANTILE_KEYS: tuple[str, ...] = ("q10", "q50", "q90")
# Physical sanity bounds for log10(CHL in mg m-3): 1e-6 to 1e4 mg m-3
MIN_VALID_LOG10_CHL = -6.0
MAX_VALID_LOG10_CHL = 4.0


def _resolve_model_paths(models_root: Path, region: str, reg_cfg: dict[str, Any]) -> dict[str, Path]:
    """Resolve q10, q50, q90 model pickle paths for a region."""
    reg_model_dir = models_root / region
    model_cfg = reg_cfg.get("models", {})

    resolved: dict[str, Path] = {}
    for q in QUANTILE_KEYS:
        if q in model_cfg:
            candidate = reg_model_dir / str(model_cfg[q])
        else:
            matches = sorted(reg_model_dir.glob(f"lgbm_{q}*.pkl"))
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Expected exactly 1 '{q}' model in {reg_model_dir}, found {len(matches)}: {matches}"
                )
            candidate = matches[0]

        if not candidate.is_file():
            raise FileNotFoundError(f"Model file not found for {region} {q}: {candidate}")
        resolved[q] = candidate
    return resolved


def _validate_model_against_schema(
    model: Any,
    expected_features: list[str],
    region: str,
    quantile: str,
) -> bool:
    """Validate model feature count and names; return True if model expects named DataFrame columns."""
    n_expected = len(expected_features)
    n_model = getattr(model, "n_features_in_", None)
    if n_model is not None and int(n_model) != n_expected:
        raise ValueError(
            f"{region} {quantile} model expects {n_model} features, "
            f"but feature_schema.json defines {n_expected}."
        )

    booster = getattr(model, "booster_", None)
    model_names: list[str] | None = None
    if booster is not None:
        model_names = list(booster.feature_name())
    elif hasattr(model, "feature_name_"):
        model_names = list(model.feature_name_)

    if model_names:
        is_generic = all(name.startswith("Column_") for name in model_names)
        if not is_generic and model_names != expected_features:
            raise ValueError(
                f"Feature mismatch for {region} {quantile} model!\n"
                f"  Model : {model_names}\n"
                f"  Schema: {expected_features}"
            )
        return not is_generic
    return False


def _save_netcdf_atomic(ds: xr.Dataset, out_path: Path) -> None:
    """Write a NetCDF4 forecast file atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.nc")
    encoding = {
        var: {
            "zlib": True,
            "complevel": 3,
            "shuffle": True,
            "dtype": "float32",
        }
        for var in ds.data_vars
    }
    ds.to_netcdf(tmp_path, mode="w", format="NETCDF4", engine="netcdf4", encoding=encoding)
    tmp_path.replace(out_path)


def infer_region(
    target_date: str,
    region: str,
    cfg: dict[str, Any],
    features_root: Path,
    forecasts_root: Path,
    models_root: Path,
) -> Path:
    """Validate feature schema, run q10/q50/q90 inference, sort quantiles, and export NetCDF."""
    if region not in cfg["regions"]:
        raise KeyError(
            f"Region '{region}' not found in config.yaml. "
            f"Available: {list(cfg['regions'].keys())}"
        )

    reg_cfg = cfg["regions"][region]
    schema = load_feature_schema(models_root, region)
    expected_features: list[str] = schema["features"]
    expected_dtype = np.dtype(schema.get("dtype", "float32"))

    d_compact = datetime.strptime(target_date, "%Y-%m-%d").strftime("%Y%m%d")
    feat_path = features_root / region / f"features_{region}_{d_compact}.nc"
    if not feat_path.is_file():
        raise FileNotFoundError(f"Feature NetCDF not found: {feat_path}")

    log.info("Running quantile inference for %s (%s)...", region, feat_path.name)
    with xr.open_dataset(feat_path) as ds_raw:
        ds_feat = ds_raw.load()

    # Validate feature schema names, order, and float32 dtype
    missing_cols = [col for col in expected_features if col not in ds_feat.data_vars]
    if missing_cols:
        raise KeyError(f"Feature cube {feat_path.name} is missing features: {missing_cols}")

    if "feature_order" in ds_feat.attrs:
        cube_order = json.loads(ds_feat.attrs["feature_order"])
        if cube_order != expected_features:
            raise ValueError(
                f"Feature order mismatch in {feat_path.name}: {cube_order} != {expected_features}"
            )

    for col in expected_features:
        if ds_feat[col].dtype != expected_dtype:
            raise TypeError(
                f"Feature '{col}' dtype is {ds_feat[col].dtype}, expected {expected_dtype}."
            )

    valid_mask = ds_feat["valid_mask"].values.astype(bool)
    n_valid = int(valid_mask.sum())
    if n_valid == 0:
        raise ValueError(f"No valid ocean cells to predict in {feat_path.name}")

    # Build contiguous (n_valid, n_features) float32 matrix in exact schema column order
    X_valid = np.column_stack(
        [ds_feat[col].values[valid_mask].astype(expected_dtype, copy=False) for col in expected_features]
    ).astype(expected_dtype, copy=False)

    if not np.isfinite(X_valid).all():
        raise ValueError(f"Non-finite values found inside masked valid ocean cells for {region}.")

    model_paths = _resolve_model_paths(models_root, region, reg_cfg)
    raw_preds: list[np.ndarray] = []

    for q in QUANTILE_KEYS:
        model = joblib.load(model_paths[q])
        use_named_df = _validate_model_against_schema(model, expected_features, region, q)
        X_input: pd.DataFrame | np.ndarray = (
            pd.DataFrame(X_valid, columns=expected_features) if use_named_df else X_valid
        )
        pred_q = np.asarray(model.predict(X_input), dtype=np.float32).reshape(-1)
        if pred_q.shape != (n_valid,):
            raise ValueError(
                f"Unexpected prediction shape for {region} {q}: {pred_q.shape} vs ({n_valid},)"
            )
        raw_preds.append(pred_q)
        del model

    # Stack (n_valid, 3) and enforce q10 <= q50 <= q90 via np.sort(..., axis=-1)
    stacked = np.stack(raw_preds, axis=-1)
    n_crossings = int(
        ((stacked[:, 0] > stacked[:, 1]) | (stacked[:, 1] > stacked[:, 2])).sum()
    )
    if n_crossings > 0:
        log.info(
            "Resolved %d quantile crossings (%.2f%% of %d cells) via np.sort.",
            n_crossings,
            100.0 * n_crossings / n_valid,
            n_valid,
        )
    sorted_preds = np.sort(stacked, axis=-1).astype(np.float32, copy=False)

    # Physical sanity checks on non-land predictions
    if not np.isfinite(sorted_preds).all():
        raise ValueError(f"Inference produced NaN/Inf in valid ocean cells for {region}.")
    if not (
        np.all(sorted_preds[:, 0] <= sorted_preds[:, 1])
        and np.all(sorted_preds[:, 1] <= sorted_preds[:, 2])
    ):
        raise AssertionError(f"Quantile ordering invariant q10 <= q50 <= q90 failed for {region}.")

    min_pred = float(sorted_preds.min())
    max_pred = float(sorted_preds.max())
    if min_pred < MIN_VALID_LOG10_CHL or max_pred > MAX_VALID_LOG10_CHL:
        raise ValueError(
            f"Predictions for {region} out of physical bounds [{MIN_VALID_LOG10_CHL}, {MAX_VALID_LOG10_CHL}]: "
            f"min={min_pred:.3f}, max={max_pred:.3f}"
        )

    grid_shape = valid_mask.shape  # (lead_time, latitude, longitude)
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for idx, q in enumerate(QUANTILE_KEYS):
        grid = np.full(grid_shape, np.nan, dtype=np.float32)
        grid[valid_mask] = sorted_preds[:, idx]
        data_vars[q] = (("lead_time", "latitude", "longitude"), grid)
        log.info(
            "  %s %s log10(CHL): min=%.4f, median=%.4f, max=%.4f",
            region,
            q,
            float(sorted_preds[:, idx].min()),
            float(np.median(sorted_preds[:, idx])),
            float(sorted_preds[:, idx].max()),
        )

    ds_forecast = xr.Dataset(
        data_vars,
        coords={
            "lead_time": ds_feat["lead_time"].values,
            "forecast_date": ("lead_time", ds_feat["forecast_date"].values),
            "latitude": ds_feat["latitude"].values,
            "longitude": ds_feat["longitude"].values,
        },
        attrs={
            "region": region,
            "init_date": target_date,
            "target": str(schema.get("target", "CHL")),
            "target_units": str(schema.get("target_units", "log10(mg m-3)")),
            "feature_order": json.dumps(expected_features),
            "valid_cells": n_valid,
            "quantile_crossings_sorted": n_crossings,
        },
    )

    out_path = forecasts_root / region / f"forecast_{region}_{d_compact}.nc"
    _save_netcdf_atomic(ds_forecast, out_path)
    log.info("Saved forecast NetCDF: %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LightGBM q10/q50/q90 inference and export forecast NetCDF for one region."
    )
    parser.add_argument("--date", required=True, help="Initialization date in YYYY-MM-DD format")
    parser.add_argument("--region", required=True, help="Region key matching config.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    config_path = root / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.yaml at {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    infer_region(
        target_date=args.date,
        region=args.region,
        cfg=cfg,
        features_root=root / "data" / "features",
        forecasts_root=root / "data" / "forecasts",
        models_root=root / "models",
    )


if __name__ == "__main__":
    main()
