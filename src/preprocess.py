from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("preprocess")

PHYSICAL_VARS: tuple[str, ...] = ("uo", "vo", "mlotst", "thetao", "so")
DEFAULT_LAG_DAYS: tuple[int, ...] = (3, 7)

# Coordinate scaling bounds from training scripts (prep.py / predict_*_q50.py)
DEFAULT_FEATURE_SCALING: dict[str, dict[str, float]] = {
    "EAS": {"lat_min": 5.0, "lat_max": 25.0, "lon_min": 65.0, "lon_max": 78.0},
    "BoB": {"lat_min": 5.0, "lat_max": 23.0, "lon_min": 78.0, "lon_max": 100.0},
    "WAS": {"lat_min": 5.0, "lat_max": 26.0, "lon_min": 45.0, "lon_max": 65.0},
}

DEFAULT_LOG10_MLOTST_LAGS: dict[str, bool] = {
    "EAS": True,
    "BoB": True,
    "WAS": True,
}


def _normalize_raw_dataset(ds: xr.Dataset, surface_only: bool = False) -> xr.Dataset:
    """Standardize coordinate names, time axis, and surface depth handling."""
    rename_map: dict[str, str] = {}
    if "lat" in ds.coords or "lat" in ds.dims:
        rename_map["lat"] = "latitude"
    if "lon" in ds.coords or "lon" in ds.dims:
        rename_map["lon"] = "longitude"
    if rename_map:
        ds = ds.rename(rename_map)

    ds = ds.drop_vars(["number", "depth_bnds", "time_bnds"], errors="ignore")

    if "depth" in ds.dims:
        if ds.sizes["depth"] == 1:
            ds = ds.squeeze("depth", drop=True)
        elif surface_only:
            log.info("Selecting surface depth level (depth=%s).", float(ds["depth"].values[0]))
            ds = ds.isel(depth=0, drop=True)
    elif "depth" in ds.coords:
        ds = ds.drop_vars("depth", errors="ignore")

    normalized_times = pd.DatetimeIndex(ds["time"].values).normalize()
    ds = ds.assign_coords(time=normalized_times)
    _, unique_idx = np.unique(ds["time"].values, return_index=True)
    ds = ds.isel(time=unique_idx).sortby("time")
    return ds


def _build_target_grid(
    bbox: dict[str, Any],
    grid_step: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Build regular 0.25-degree target latitude and longitude coordinates."""
    lat_min = float(bbox["lat_min"])
    lat_max = float(bbox["lat_max"])
    lon_min = float(bbox["lon_min"])
    lon_max = float(bbox["lon_max"])

    n_lat = int(np.floor((lat_max - lat_min) / grid_step + 1e-6)) + 1
    n_lon = int(np.floor((lon_max - lon_min) / grid_step + 1e-6)) + 1
    target_lats = np.round(lat_min + np.arange(n_lat) * grid_step, 6)
    target_lons = np.round(lon_min + np.arange(n_lon) * grid_step, 6)
    return target_lats, target_lons


def _regrid_to_quarter_degree(
    ds: xr.Dataset,
    bbox: dict[str, Any],
    grid_step: float = 0.25,
    method: str = "linear",
) -> xr.Dataset:
    """Regrid 0.083-degree fields onto a regular 0.25-degree grid and mask land."""
    keep_vars = [v for v in PHYSICAL_VARS if v in ds.data_vars]
    if not keep_vars:
        raise ValueError(
            f"None of expected variables {PHYSICAL_VARS} found in dataset: {list(ds.data_vars)}"
        )

    ds_sub = ds[keep_vars].sortby(["latitude", "longitude"])
    target_lats, target_lons = _build_target_grid(bbox, grid_step=grid_step)

    src_lat_min = float(ds_sub["latitude"].min())
    src_lat_max = float(ds_sub["latitude"].max())
    src_lon_min = float(ds_sub["longitude"].min())
    src_lon_max = float(ds_sub["longitude"].max())

    # Clamp slightly if Copernicus subset bounds lie strictly inside nominal bbox edges
    in_lat = target_lats[(target_lats >= src_lat_min - 1e-6) & (target_lats <= src_lat_max + 1e-6)]
    in_lon = target_lons[(target_lons >= src_lon_min - 1e-6) & (target_lons <= src_lon_max + 1e-6)]
    if len(in_lat) == 0 or len(in_lon) == 0:
        raise ValueError(
            "Target 0.25-degree grid has no points inside downloaded source bounds "
            f"lat=[{src_lat_min}, {src_lat_max}], lon=[{src_lon_min}, {src_lon_max}]."
        )

    ds_regrid = ds_sub.interp(
        latitude=in_lat,
        longitude=in_lon,
        method=method,  # type: ignore[arg-type]
    )

    # Consistent static ocean mask matching training preprocessing (uo non-null)
    mask_var = "uo" if "uo" in ds_regrid.data_vars else keep_vars[0]
    ocean_mask = ds_regrid[mask_var].isel(time=0).notnull()
    ds_regrid = ds_regrid.where(ocean_mask)
    return ds_regrid.astype(np.float32)


def _save_netcdf_atomic(ds: xr.Dataset, out_path: Path) -> None:
    """Write a NetCDF4 file atomically with float32 zlib compression."""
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


def save_state_snapshot(
    ds_regrid: xr.Dataset,
    target_date: str,
    region: str,
    state_root: Path,
) -> Path:
    """Extract analysis/nowcast day T (lead=0) and store in state/<region>/."""
    target_ts = pd.Timestamp(target_date).normalize()
    available_times = pd.DatetimeIndex(ds_regrid["time"].values)
    if target_ts not in available_times:
        raise ValueError(
            f"Analysis date {target_date} not found in regridded dataset times: "
            f"{list(available_times.strftime('%Y-%m-%d'))}"
        )

    ds_t0 = ds_regrid.sel(time=[target_ts])
    ds_t0.attrs["region"] = region
    ds_t0.attrs["state_date"] = target_date

    d_compact = target_ts.strftime("%Y%m%d")
    state_path = state_root / region / f"state_{d_compact}.nc"
    _save_netcdf_atomic(ds_t0, state_path)
    log.info("Saved daily state snapshot (T=%s): %s", target_date, state_path)
    return state_path


def compute_lagged_dataset(
    ds_current: xr.Dataset,
    target_date: str,
    region: str,
    state_root: Path,
    lag_days: tuple[int, ...] = DEFAULT_LAG_DAYS,
    log10_mlotst_lags: bool = True,
) -> xr.Dataset:
    """Load historical states, transform mlotst, and compute lagged variables."""
    target_ts = pd.Timestamp(target_date).normalize()
    max_lag = max(lag_days) if lag_days else 0

    history_datasets: list[xr.Dataset] = []
    reg_state_dir = state_root / region
    for offset in range(max_lag, 0, -1):
        hist_ts = target_ts - pd.Timedelta(days=offset)
        hist_path = reg_state_dir / f"state_{hist_ts.strftime('%Y%m%d')}.nc"
        if hist_path.is_file():
            with xr.open_dataset(hist_path) as ds_hist:
                history_datasets.append(ds_hist.load())
        else:
            log.warning(
                "Missing historical state file for %s (%s); lag features requiring this date will be NaN.",
                hist_ts.strftime("%Y-%m-%d"),
                hist_path.name,
            )

    current_times = pd.DatetimeIndex(ds_current["time"].values)
    min_window_ts = target_ts - pd.Timedelta(days=max_lag)
    max_window_ts = current_times.max()

    if history_datasets:
        # Align historical state grids onto the current regridded coordinates if needed
        aligned_hist = [
            ds_h.reindex_like(ds_current.isel(time=0, drop=True), method=None)
            for ds_h in history_datasets
        ]
        ds_combined = xr.concat(aligned_hist + [ds_current], dim="time")
    else:
        ds_combined = ds_current

    # Deduplicate (keep latest / current run if target_date existed in state) and sort
    _, rev_idx = np.unique(ds_combined["time"].values[::-1], return_index=True)
    keep_idx = (len(ds_combined["time"]) - 1) - rev_idx
    ds_combined = ds_combined.isel(time=np.sort(keep_idx)).sortby("time")

    # Reindex to a contiguous daily calendar so missing state days never shift wrong dates
    full_daily_index = pd.date_range(start=min_window_ts, end=max_window_ts, freq="1D")
    ds_daily = ds_combined.reindex(time=full_daily_index)

    if log10_mlotst_lags and "mlotst" in ds_daily.data_vars:
        ds_daily["mlotst"] = np.log10(ds_daily["mlotst"].clip(min=1e-4))

    for var in PHYSICAL_VARS:
        if var in ds_daily.data_vars:
            for lag in lag_days:
                ds_daily[f"{var}_lag{lag}"] = ds_daily[var].shift(time=lag)

    # Slice back to the current forecast window [T .. T+lead]
    ds_out = ds_daily.sel(time=current_times)

    mask_var = "uo" if "uo" in ds_out.data_vars else list(ds_out.data_vars)[0]
    ocean_mask = ds_out[mask_var].isel(time=0).notnull()
    ds_out = ds_out.where(ocean_mask).astype(np.float32)
    return ds_out


def _resolve_scaling_bounds(region: str, reg_cfg: dict[str, Any]) -> dict[str, float]:
    """Return coordinate scaling bounds matching training feature creation."""
    if "feature_scaling" in reg_cfg:
        fs = reg_cfg["feature_scaling"]
        return {
            "lat_min": float(fs["lat_min"]),
            "lat_max": float(fs["lat_max"]),
            "lon_min": float(fs["lon_min"]),
            "lon_max": float(fs["lon_max"]),
        }
    if region in DEFAULT_FEATURE_SCALING:
        return DEFAULT_FEATURE_SCALING[region]
    bbox = reg_cfg["bbox"]
    return {
        "lat_min": float(bbox["lat_min"]),
        "lat_max": float(bbox["lat_max"]),
        "lon_min": float(bbox["lon_min"]),
        "lon_max": float(bbox["lon_max"]),
    }


def compute_derived_features(
    ds: xr.Dataset,
    region: str,
    reg_cfg: dict[str, Any],
    lag_days: tuple[int, ...] = DEFAULT_LAG_DAYS,
    mlotst_prelogged: bool = False,
) -> xr.Dataset:
    """Compute log10(mlotst), ocean dynamics derivatives, cyclic dates, and scaled coords."""
    ds_out = ds.copy()

    if not mlotst_prelogged:
        if "mlotst" in ds_out.data_vars:
            ds_out["mlotst"] = np.log10(ds_out["mlotst"].clip(min=1e-4))

        log10_mlotst_lags = bool(
            reg_cfg.get("log10_mlotst_lags", DEFAULT_LOG10_MLOTST_LAGS.get(region, True))
        )
        if log10_mlotst_lags:
            for lag in lag_days:
                col = f"mlotst_lag{lag}"
                if col in ds_out.data_vars:
                    ds_out[col] = np.log10(ds_out[col].clip(min=1e-4))

    # 2. Velocity derivatives & ocean dynamics (matching glorys_features.py)
    if "uo" in ds_out.data_vars and "vo" in ds_out.data_vars:
        deg_to_m = 111320.0
        cos_lat = np.cos(np.deg2rad(ds_out["latitude"]))
        dx_per_degree = deg_to_m * cos_lat
        dy_per_degree = deg_to_m

        du_dx = ds_out["uo"].differentiate("longitude") / dx_per_degree
        du_dy = ds_out["uo"].differentiate("latitude") / dy_per_degree
        dv_dx = ds_out["vo"].differentiate("longitude") / dx_per_degree
        dv_dy = ds_out["vo"].differentiate("latitude") / dy_per_degree

        vorticity = dv_dx - du_dy
        normal_strain = du_dx - dv_dy
        shear_strain = dv_dx + du_dy

        ds_out["vorticity"] = vorticity
        ds_out["okubo_weiss"] = (normal_strain**2) + (shear_strain**2) - (vorticity**2)

    # 3. Cyclic calendar features
    ds_out["month_sin"] = np.sin(2.0 * np.pi * ds_out["time"].dt.month / 12.0)
    ds_out["month_cos"] = np.cos(2.0 * np.pi * ds_out["time"].dt.month / 12.0)
    ds_out["day_sin"] = np.sin(2.0 * np.pi * ds_out["time"].dt.dayofyear / 365.25)
    ds_out["day_cos"] = np.cos(2.0 * np.pi * ds_out["time"].dt.dayofyear / 365.25)

    # 4. Scaled spatial coordinates in [-1, 1]
    bounds = _resolve_scaling_bounds(region, reg_cfg)
    ds_out["lat_scaled"] = (
        2.0
        * ((ds_out["latitude"] - bounds["lat_min"]) / (bounds["lat_max"] - bounds["lat_min"]))
        - 1.0
    )
    ds_out["lon_scaled"] = (
        2.0
        * ((ds_out["longitude"] - bounds["lon_min"]) / (bounds["lon_max"] - bounds["lon_min"]))
        - 1.0
    )

    # 5. Consistent 2D ocean mask & float32 downcast
    mask_var = "uo" if "uo" in ds_out.data_vars else list(ds_out.data_vars)[0]
    ocean_mask = ds_out[mask_var].isel(time=0).notnull()
    ds_out = ds_out.where(ocean_mask).astype(np.float32)
    return ds_out


def preprocess_region(
    target_date: str,
    region: str,
    cfg: dict[str, Any],
    raw_root: Path,
    state_root: Path,
    preprocessed_root: Path,
    add_lags: bool = True,
    add_derived: bool = True,
) -> tuple[Path, Path]:
    """Regrid raw_<region>_YYYYMMDD.nc to 0.25 deg, save T state, and emit lagged preprocessed NetCDF."""
    if region not in cfg["regions"]:
        raise KeyError(
            f"Region '{region}' not found in config.yaml. "
            f"Available: {list(cfg['regions'].keys())}"
        )

    reg_cfg = cfg["regions"][region]
    bbox = reg_cfg["bbox"]
    grid_step = float(reg_cfg.get("grid_step", 0.25))
    regrid_method = str(reg_cfg.get("regrid_method", "linear"))

    lag_cfg = reg_cfg.get("lag_days", list(DEFAULT_LAG_DAYS))
    lag_days = tuple(int(x) for x in lag_cfg)
    log10_mlotst_lags = bool(
        reg_cfg.get("log10_mlotst_lags", DEFAULT_LOG10_MLOTST_LAGS.get(region, True))
    )
    max_lag_days = int(reg_cfg.get("max_lag_days", max(lag_days, default=7)))
    if lag_days and max_lag_days < max(lag_days):
        max_lag_days = max(lag_days)
        log.warning(
            "max_lag_days for %s adjusted to %d to cover lag_days=%s.",
            region,
            max_lag_days,
            lag_days,
        )

    depth_max = float(reg_cfg.get("depth_max", 0.49))
    surface_only = bool(reg_cfg.get("surface_only", depth_max <= 1.0))

    d_compact = datetime.strptime(target_date, "%Y-%m-%d").strftime("%Y%m%d")
    raw_path = raw_root / region / f"raw_{region}_{d_compact}.nc"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw NetCDF not found: {raw_path}")

    log.info("Preprocessing %s for %s...", raw_path.name, region)
    with xr.open_dataset(raw_path) as ds_raw:
        ds_norm = _normalize_raw_dataset(ds_raw.load(), surface_only=surface_only)

    if "depth" in ds_norm.dims and ds_norm.sizes["depth"] > 1:
        log.warning(
            "Dataset for %s retains %d depth levels (depth_max=%.2f). "
            "Check whether surface_only should be enabled for 2D models.",
            region,
            ds_norm.sizes["depth"],
            depth_max,
        )

    ds_regrid = _regrid_to_quarter_degree(
        ds_norm,
        bbox=bbox,
        grid_step=grid_step,
        method=regrid_method,
    )

    state_path = save_state_snapshot(
        ds_regrid=ds_regrid,
        target_date=target_date,
        region=region,
        state_root=state_root,
    )

    if add_lags:
        ds_preprocessed = compute_lagged_dataset(
            ds_current=ds_regrid,
            target_date=target_date,
            region=region,
            state_root=state_root,
            lag_days=lag_days,
            log10_mlotst_lags=log10_mlotst_lags,
        )
    else:
        ds_preprocessed = ds_regrid

    if add_derived:
        ds_preprocessed = compute_derived_features(
            ds=ds_preprocessed,
            region=region,
            reg_cfg=reg_cfg,
            lag_days=lag_days if add_lags else (),
            mlotst_prelogged=add_lags and log10_mlotst_lags,
        )

    ds_preprocessed.attrs["region"] = region
    ds_preprocessed.attrs["init_date"] = target_date
    ds_preprocessed.attrs["grid_step_deg"] = grid_step
    ds_preprocessed.attrs["lag_days"] = list(lag_days) if add_lags else []
    ds_preprocessed.attrs["derived_features"] = int(add_derived)

    preproc_path = preprocessed_root / region / f"preprocessed_{region}_{d_compact}.nc"
    _save_netcdf_atomic(ds_preprocessed, preproc_path)
    log.info("Saved preprocessed NetCDF: %s", preproc_path)
    return state_path, preproc_path


def prune_state_files(
    state_root: Path,
    region: str,
    reference_date: str,
    keep_days: int,
) -> None:
    """Remove state snapshots older than *keep_days* (e.g. max_lag_days + 3)."""
    reg_state_dir = state_root / region
    if not reg_state_dir.exists():
        return

    cutoff = datetime.strptime(reference_date, "%Y-%m-%d") - timedelta(days=keep_days)
    for item in reg_state_dir.iterdir():
        if not (item.is_file() and item.name.startswith("state_") and item.name.endswith(".nc")):
            continue
        date_str = item.name[len("state_") : -3]
        if len(date_str) != 8 or not date_str.isdigit():
            continue
        try:
            item_dt = datetime.strptime(date_str, "%Y%m%d")
        except ValueError:
            continue
        if item_dt < cutoff:
            item.unlink(missing_ok=True)
            log.info("Pruned old state snapshot: %s", item)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regrid Copernicus raw NetCDF to 0.25 deg, save T state, and compute 3d/7d lags."
    )
    parser.add_argument(
        "--date", required=True, help="Initialization date in YYYY-MM-DD format"
    )
    parser.add_argument(
        "--region", required=True, help="Region key matching config.yaml"
    )
    parser.add_argument(
        "--no-lags",
        action="store_true",
        help="Skip lag computation (useful during historical state bootstrap)",
    )
    parser.add_argument(
        "--no-derived",
        action="store_true",
        help="Skip derived features (log10 mlotst, vorticity, okubo_weiss, cyclic dates, scaled coords)",
    )
    parser.add_argument(
        "--prune-state",
        action="store_true",
        help="Prune state snapshots older than max_lag_days + 3",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    config_path = root / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.yaml at {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    preprocess_region(
        target_date=args.date,
        region=args.region,
        cfg=cfg,
        raw_root=root / "data" / "raw",
        state_root=root / "data" / "state",
        preprocessed_root=root / "data" / "preprocessed",
        add_lags=not args.no_lags,
        add_derived=not args.no_derived,
    )

    if args.prune_state:
        max_lag = int(cfg["regions"][args.region].get("max_lag_days", 7))
        prune_state_files(root / "data" / "state", args.region, args.date, max_lag + 3)


if __name__ == "__main__":
    main()
