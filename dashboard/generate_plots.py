from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LogNorm


ROOT = Path(__file__).resolve().parents[1]
FORECAST_ROOT = ROOT / "data" / "forecasts"
OUTPUT_ROOT = ROOT / "npm" / "apps" / "web" / "public" / "forecasts"
REGIONS = {
    "EAS": "Eastern Arabian Sea",
    "BoB": "Bay of Bengal",
    "WAS": "Western Arabian Sea",
}
QUANTILES = ("q10", "q50", "q90")
DISPLAY_UNITS = "mg m-3"


def _forecast_path(region: str, compact_date: str | None) -> Path:
    region_root = FORECAST_ROOT / region
    pattern = f"forecast_{region}_*.nc" if compact_date is None else f"forecast_{region}_{compact_date}.nc"
    matches = sorted(region_root.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No forecast NetCDF found for {region} in {region_root} (pattern: {pattern})")
    return matches[-1]


def _concentration(values: np.ndarray) -> np.ndarray:
    return np.power(10.0, values, dtype=np.float64)


def _summarize(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("Forecast contains no finite concentration values.")
    return {
        "min": float(np.min(finite)),
        "median": float(np.median(finite)),
        "max": float(np.max(finite)),
    }


def _render_map(
    values: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    region_name: str,
    lead_day: int,
    forecast_date: str,
    quantile: str,
    scale: tuple[float, float],
    output_path: Path,
) -> None:
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    figure = plt.figure(figsize=(11, 6.4), facecolor="#f8fafc")
    axis = figure.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    axis.set_facecolor("#e8f2f5")
    axis.set_extent(
        [
            float(longitude.min()) - 0.2,
            float(longitude.max()) + 0.2,
            float(latitude.min()) - 0.2,
            float(latitude.max()) + 0.2,
        ],
        crs=ccrs.PlateCarree(),
    )
    axis.add_feature(cfeature.LAND, facecolor="#e8e4dc", edgecolor="none", zorder=2)
    axis.coastlines(resolution="110m", color="#64748b", linewidth=0.75, zorder=3)
    gridlines = axis.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.5,
        color="#94a3b8",
        alpha=0.55,
        linestyle=":",
        x_inline=False,
        y_inline=False,
    )
    gridlines.top_labels = False
    gridlines.right_labels = False
    gridlines.xlabel_style = {"size": 8, "color": "#475569"}
    gridlines.ylabel_style = {"size": 8, "color": "#475569"}

    mesh = axis.pcolormesh(
        lon_grid,
        lat_grid,
        values,
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap="viridis",
        norm=LogNorm(vmin=scale[0], vmax=scale[1]),
        zorder=1,
    )
    colorbar = figure.colorbar(mesh, ax=axis, orientation="vertical", pad=0.035, shrink=0.82)
    colorbar.set_label(f"Chlorophyll-a concentration ({DISPLAY_UNITS})", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    axis.set_title(
        f"{region_name}  |  DAY {lead_day} · {quantile.upper()}  |  {forecast_date}",
        loc="left",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
        pad=12,
    )
    figure.text(
        0.12,
        0.035,
        "LightGBM quantile forecast · Plate Carrée projection · Shared logarithmic color scale",
        fontsize=8,
        color="#64748b",
    )
    figure.subplots_adjust(left=0.08, right=0.89, top=0.91, bottom=0.13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)


def _build_forecasts(
    regions: list[str], compact_date: str | None
) -> dict[str, Any]:
    manifest_regions: dict[str, Any] = {}
    scale_values: list[np.ndarray] = []
    loaded: list[tuple[str, Path, xr.Dataset]] = []

    for region in regions:
        path = _forecast_path(region, compact_date)
        with xr.open_dataset(path) as source:
            dataset = source.load()
        missing = [name for name in QUANTILES if name not in dataset.data_vars]
        if missing:
            raise KeyError(f"{path} is missing forecast quantiles: {missing}")
        if "lead_time" not in dataset.dims or not {"latitude", "longitude"}.issubset(dataset.coords):
            raise ValueError(f"{path} does not contain lead_time, latitude, and longitude coordinates.")
        if dataset.sizes["lead_time"] == 0:
            raise ValueError(f"{path} contains no forecast leads.")
        for quantile in QUANTILES:
            values = _concentration(dataset[quantile].values)
            finite = values[np.isfinite(values)]
            if finite.size:
                scale_values.append(finite)
        loaded.append((region, path, dataset))

    if not scale_values:
        raise ValueError("No finite forecast values were found in the selected NetCDF files.")
    scale_min = float(min(values.min() for values in scale_values))
    scale_max = float(max(values.max() for values in scale_values))
    if scale_min <= 0 or not np.isfinite([scale_min, scale_max]).all():
        raise ValueError(f"Invalid global logarithmic color scale: {scale_min}–{scale_max}")
    if scale_min == scale_max:
        scale_min /= 1.1
        scale_max *= 1.1

    for region, path, dataset in loaded:
        forecast_dates = [str(value) for value in dataset["forecast_date"].values]
        leads: dict[str, Any] = {}
        latitude = dataset["latitude"].values
        longitude = dataset["longitude"].values
        for index, lead_value in enumerate(dataset["lead_time"].values):
            lead_day = int(lead_value)
            lead_summary: dict[str, Any] = {
                "date": forecast_dates[index],
                "valid_cells": int(np.isfinite(dataset["q50"].isel(lead_time=index).values).sum()),
                "quantiles": {},
            }
            for quantile in QUANTILES:
                concentration = _concentration(dataset[quantile].isel(lead_time=index).values)
                lead_summary["quantiles"][quantile] = _summarize(concentration)
                filename = f"{region}_day{lead_day}_{quantile}.png"
                _render_map(
                    concentration,
                    latitude,
                    longitude,
                    REGIONS[region],
                    lead_day,
                    forecast_dates[index],
                    quantile,
                    (scale_min, scale_max),
                    OUTPUT_ROOT / filename,
                )
                lead_summary["quantiles"][quantile]["image"] = f"/forecasts/{filename}"

            p10 = _concentration(dataset["q10"].isel(lead_time=index).values)
            p90 = _concentration(dataset["q90"].isel(lead_time=index).values)
            spread = p90 - p10
            lead_summary["p10_p90_spread"] = _summarize(spread)
            leads[str(lead_day)] = lead_summary

        manifest_regions[region] = {
            "name": REGIONS[region],
            "init_date": str(dataset.attrs.get("init_date", path.stem.rsplit("_", 1)[-1])),
            "target": str(dataset.attrs.get("target", "CHL")),
            "source_units": str(dataset.attrs.get("target_units", "log10(mg m-3)")),
            "latitude_range": [float(latitude.min()), float(latitude.max())],
            "longitude_range": [float(longitude.min()), float(longitude.max())],
            "quantile_crossings_sorted": int(dataset.attrs.get("quantile_crossings_sorted", 0)),
            "leads": leads,
            "source_file": path.name,
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "display_units": DISPLAY_UNITS,
        "projection": "Plate Carrée (geographic longitude/latitude)",
        "color_scale": {
            "type": "logarithmic",
            "min": scale_min,
            "max": scale_max,
            "scope": "Shared across all generated regions, leads, and quantiles.",
        },
        "regions": manifest_regions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Cartopy maps and a manifest from forecast NetCDF files."
    )
    parser.add_argument(
        "--date",
        help="Forecast initialization date (YYYY-MM-DD or YYYYMMDD); defaults to each region's latest file.",
    )
    parser.add_argument(
        "--regions",
        nargs="+",
        choices=sorted(REGIONS),
        default=list(REGIONS),
        help="Regions to plot (default: all regions).",
    )
    args = parser.parse_args()
    compact_date = None
    if args.date:
        date_value = args.date.replace("-", "")
        compact_date = datetime.strptime(date_value, "%Y%m%d").strftime("%Y%m%d")

    manifest = _build_forecasts(args.regions, compact_date)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_ROOT / "manifest.json"
    temporary_path = manifest_path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, allow_nan=False)
    temporary_path.replace(manifest_path)
    print(f"Generated {sum(len(region['leads']) * len(QUANTILES) for region in manifest['regions'].values())} Cartopy maps.")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
