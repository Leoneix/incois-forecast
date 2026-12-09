from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from src.preprocess import DEFAULT_LAG_DAYS, compute_derived_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("features")


def load_feature_schema(models_root: Path, region: str) -> dict[str, Any]:
    """Load and validate models/<region>/feature_schema.json."""
    schema_path = models_root / region / "feature_schema.json"
    if not schema_path.is_file():
        raise FileNotFoundError(f"Missing feature_schema.json: {schema_path}")

    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    features = schema.get("features")
    if not isinstance(features, list) or not features or not all(isinstance(x, str) for x in features):
        raise ValueError(f"Invalid 'features' list in {schema_path}")
    return schema


def _save_netcdf_atomic(ds: xr.Dataset, out_path: Path) -> None:
    """Write a NetCDF4 file atomically with zlib compression."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.nc")
    encoding = {}
    for var in ds.data_vars:
        dtype = str(ds[var].dtype)
        encoding[var] = {
            "zlib": True,
            "complevel": 3,
            "shuffle": True,
            "dtype": dtype,
        }
    ds.to_netcdf(tmp_path, mode="w", format="NETCDF4", engine="netcdf4", encoding=encoding)
    tmp_path.replace(out_path)


def build_features_region(
    target_date: str,
    region: str,
    cfg: dict[str, Any],
    preprocessed_root: Path,
    features_root: Path,
    models_root: Path,
    lead_days: int = 3,
) -> Path:
    """Slice [T+1..T+lead_days], enforce feature_schema.json order/dtype, and save feature cube."""
    if region not in cfg["regions"]:
        raise KeyError(
            f"Region '{region}' not found in config.yaml. "
            f"Available: {list(cfg['regions'].keys())}"
        )

    reg_cfg = cfg["regions"][region]
    schema = load_feature_schema(models_root, region)
    expected_features: list[str] = schema["features"]
    target_dtype = np.dtype(schema.get("dtype", "float32"))

    d_compact = datetime.strptime(target_date, "%Y-%m-%d").strftime("%Y%m%d")
    preproc_path = preprocessed_root / region / f"preprocessed_{region}_{d_compact}.nc"
    if not preproc_path.is_file():
        raise FileNotFoundError(f"Preprocessed NetCDF not found: {preproc_path}")

    log.info("Building inference features for %s (%s)...", region, preproc_path.name)
    with xr.open_dataset(preproc_path) as ds_raw:
        ds = ds_raw.load()

    # Fallback: compute derived features only if preprocess.py skipped them
    if not int(ds.attrs.get("derived_features", 0)):
        lag_cfg = reg_cfg.get("lag_days", list(DEFAULT_LAG_DAYS))
        lag_days = tuple(int(x) for x in lag_cfg)
        ds = compute_derived_features(ds, region=region, reg_cfg=reg_cfg, lag_days=lag_days)

    target_ts = pd.Timestamp(target_date).normalize()
    forecast_times = pd.DatetimeIndex(
        [target_ts + pd.Timedelta(days=lead) for lead in range(1, lead_days + 1)]
    )
    available_times = pd.DatetimeIndex(ds["time"].values)
    missing_times = [t.strftime("%Y-%m-%d") for t in forecast_times if t not in available_times]
    if missing_times:
        raise ValueError(
            f"Preprocessed dataset for {region} is missing forecast dates {missing_times}. "
            f"Available: {list(available_times.strftime('%Y-%m-%d'))}"
        )

    ds_fcst = ds.sel(time=forecast_times)

    missing_vars = [col for col in expected_features if col not in ds_fcst.data_vars]
    if missing_vars:
        raise KeyError(
            f"Preprocessed dataset for {region} is missing schema features: {missing_vars}"
        )

    # Broadcast 2D spatial features (e.g. lat_scaled, lon_scaled) onto (time, latitude, longitude)
    template = xr.DataArray(
        np.ones(
            (ds_fcst.sizes["time"], ds_fcst.sizes["latitude"], ds_fcst.sizes["longitude"]),
            dtype=target_dtype,
        ),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": ds_fcst["time"],
            "latitude": ds_fcst["latitude"],
            "longitude": ds_fcst["longitude"],
        },
    )
    ordered_vars: dict[str, xr.DataArray] = {}
    valid_mask: xr.DataArray | None = None

    for col in expected_features:
        da = ds_fcst[col].astype(target_dtype)
        if "time" not in da.dims:
            da = da.broadcast_like(template).astype(target_dtype)
        da = da.transpose("time", "latitude", "longitude")
        ordered_vars[col] = da

        col_finite = np.isfinite(da)
        valid_mask = col_finite if valid_mask is None else (valid_mask & col_finite)

    assert valid_mask is not None
    lead_coords = np.arange(1, lead_days + 1, dtype=np.int32)
    ds_out = xr.Dataset(
        {
            **{
                col: (("lead_time", "latitude", "longitude"), da.values.astype(target_dtype, copy=False))
                for col, da in ordered_vars.items()
            },
            "valid_mask": (("lead_time", "latitude", "longitude"), valid_mask.values.astype(np.uint8)),
        },
        coords={
            "lead_time": lead_coords,
            "forecast_date": ("lead_time", forecast_times.strftime("%Y-%m-%d").to_numpy()),
            "latitude": ds_fcst["latitude"].values,
            "longitude": ds_fcst["longitude"].values,
        },
        attrs={
            "region": region,
            "init_date": target_date,
            "feature_order": json.dumps(expected_features),
            "feature_dtype": target_dtype.name,
        },
    )

    n_valid = int(ds_out["valid_mask"].sum())
    n_total = int(ds_out["valid_mask"].size)
    if n_valid == 0:
        raise ValueError(
            f"Zero valid finite ocean feature cells for {region} on {target_date}. "
            "Check that state/<region>/ contains historical lag snapshots [T-7..T-1]."
        )

    per_lead = [int(ds_out["valid_mask"].isel(lead_time=i).sum()) for i in range(lead_days)]
    log.info(
        "Valid feature cells for %s: %d / %d total (per lead T+1..T+%d: %s)",
        region,
        n_valid,
        n_total,
        lead_days,
        per_lead,
    )

    out_path = features_root / region / f"features_{region}_{d_compact}.nc"
    _save_netcdf_atomic(ds_out, out_path)
    log.info("Saved feature cube: %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare schema-aligned [T+1..T+3] feature cube for one region."
    )
    parser.add_argument("--date", required=True, help="Initialization date in YYYY-MM-DD format")
    parser.add_argument("--region", required=True, help="Region key matching config.yaml")
    parser.add_argument("--lead-days", type=int, default=3, help="Forecast horizon in days")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    config_path = root / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.yaml at {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    build_features_region(
        target_date=args.date,
        region=args.region,
        cfg=cfg,
        preprocessed_root=root / "data" / "preprocessed",
        features_root=root / "data" / "features",
        models_root=root / "models",
        lead_days=args.lead_days,
    )


if __name__ == "__main__":
    main()
