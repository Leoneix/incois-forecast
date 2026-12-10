from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, time as wall_time, timedelta, timezone
from pathlib import Path
from typing import Any

import copernicusmarine
import xarray as xr
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("ingest")

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
RELEASE_TIME_IST = wall_time(hour=17, minute=30)


def _ensure_release_time(now: datetime | None = None) -> None:
    """Prevent Copernicus downloads before the daily 17:30 IST release."""
    current_time = datetime.now(IST) if now is None else now.astimezone(IST)
    if current_time.time() < RELEASE_TIME_IST:
        raise RuntimeError(
            "Copernicus downloads are unavailable before 17:30 IST each day "
            f"(current time: {current_time:%Y-%m-%d %H:%M:%S %Z})."
        )


def _validate_netcdf(path: Path) -> bool:
    """Return True if *path* exists, opens cleanly as NetCDF, and has >0 time steps."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with xr.open_dataset(path) as ds_check:
            return ds_check.sizes.get("time", 0) > 0
    except Exception:
        return False


def subset_with_retry(
    kwargs: dict[str, Any],
    retries: int = 4,
    wait_sec: int = 300,
) -> None:
    """Download a Copernicus Marine subset with retry backoff and file validation."""
    out_file = Path(kwargs["output_directory"]) / kwargs["output_filename"]

    for attempt in range(1, retries + 1):
        _ensure_release_time()
        try:
            copernicusmarine.subset(**kwargs)
            if not _validate_netcdf(out_file):
                raise ValueError(
                    f"Downloaded file {out_file.name} is missing, empty, or has 0 time steps."
                )
            return
        except Exception as exc:
            if out_file.exists():
                out_file.unlink(missing_ok=True)
            if attempt == retries:
                log.error(
                    "Failed after %d attempts for %s: %s",
                    retries,
                    out_file.name,
                    exc,
                )
                raise
            log.warning(
                "[Attempt %d/%d] %s failed (%s). Retrying in %ds...",
                attempt,
                retries,
                out_file.name,
                exc,
                wait_sec,
            )
            time.sleep(wait_sec)


def ingest_region(
    target_date: str,
    lead_days: int,
    region: str,
    cfg: dict[str, Any],
    raw_root: Path,
    retries: int = 4,
    wait_sec: int = 300,
) -> Path:
    """Download all configured sub-datasets for a region and merge into one raw NetCDF."""
    if region not in cfg["regions"]:
        raise KeyError(
            f"Region '{region}' not found in config.yaml. "
            f"Available: {list(cfg['regions'].keys())}"
        )

    reg_cfg = cfg["regions"][region]
    bbox = reg_cfg["bbox"]

    dt_start = datetime.strptime(target_date, "%Y-%m-%d")
    dt_end = dt_start + timedelta(days=lead_days)
    d_compact = dt_start.strftime("%Y%m%d")

    reg_raw_dir = raw_root / region
    parts_dir = reg_raw_dir / f"parts_{d_compact}"
    parts_dir.mkdir(parents=True, exist_ok=True)

    merged_path = reg_raw_dir / f"raw_{region}_{d_compact}.nc"
    if _validate_netcdf(merged_path):
        log.info("Merged raw file already exists, skipping download: %s", merged_path)
        return merged_path
    if merged_path.exists():
        log.warning("Existing merged raw file is invalid; re-building: %s", merged_path)
        merged_path.unlink(missing_ok=True)

    part_files: list[Path] = []
    for key, spec in cfg["copernicus"]["datasets"].items():
        part_path = parts_dir / f"{key}_{region}_{d_compact}.nc"

        if _validate_netcdf(part_path):
            log.info("Part already downloaded, resuming: %s", part_path.name)
        else:
            if part_path.exists():
                log.warning("Removing corrupt partial file: %s", part_path.name)
                part_path.unlink(missing_ok=True)

            log.info(
                "Downloading %s (%s) for %s [%s to %s]...",
                key,
                ",".join(spec["variables"]),
                region,
                dt_start.strftime("%Y-%m-%d"),
                dt_end.strftime("%Y-%m-%d"),
            )
            subset_kwargs: dict[str, Any] = {
                "dataset_id": spec["dataset_id"],
                "variables": spec["variables"],
                "minimum_longitude": float(bbox["lon_min"]),
                "maximum_longitude": float(bbox["lon_max"]),
                "minimum_latitude": float(bbox["lat_min"]),
                "maximum_latitude": float(bbox["lat_max"]),
                "start_datetime": dt_start.strftime("%Y-%m-%dT00:00:00"),
                "end_datetime": dt_end.strftime("%Y-%m-%dT23:59:59"),
                "output_directory": str(parts_dir),
                "output_filename": part_path.name,
                "force_download": True,
            }
            if spec.get("has_depth", False):
                min_depth = float(reg_cfg.get("depth_min", 0.49))
                max_depth = float(reg_cfg.get("depth_max", 0.50))
                subset_kwargs["minimum_depth"] = min_depth
                subset_kwargs["maximum_depth"] = max_depth
                if min_depth == max_depth:
                    subset_kwargs["coordinates_selection_method"] = "nearest"

            subset_with_retry(subset_kwargs, retries=retries, wait_sec=wait_sec)

        part_files.append(part_path)

    log.info("Merging %d sub-datasets into %s...", len(part_files), merged_path.name)
    merged_tmp = merged_path.with_suffix(".tmp.nc")
    datasets = [xr.open_dataset(p) for p in part_files]
    try:
        ds_merged = xr.merge(datasets, compat="override")
        ds_merged.attrs["region"] = region
        ds_merged.attrs["init_date"] = target_date
        ds_merged.attrs["lead_days"] = lead_days
        ds_merged.to_netcdf(merged_tmp, mode="w", format="NETCDF4", engine="netcdf4")
        ds_merged.close()
    finally:
        for ds in datasets:
            ds.close()

    merged_tmp.replace(merged_path)
    log.info("Saved merged raw file: %s", merged_path)
    return merged_path


def prune_raw_files(
    raw_root: Path,
    region: str,
    reference_date: str,
    keep_days: int = 4,
) -> None:
    """Remove raw merged files and part directories older than *keep_days*."""
    reg_raw_dir = raw_root / region
    if not reg_raw_dir.exists():
        return

    cutoff = datetime.strptime(reference_date, "%Y-%m-%d") - timedelta(days=keep_days)
    for item in reg_raw_dir.iterdir():
        name = item.name
        date_str: str | None = None
        if item.is_file() and name.startswith(f"raw_{region}_") and name.endswith(".nc"):
            date_str = name[len(f"raw_{region}_") : -3]
        elif item.is_dir() and name.startswith("parts_"):
            date_str = name[len("parts_") :]

        if date_str is None or len(date_str) != 8 or not date_str.isdigit():
            continue

        try:
            item_dt = datetime.strptime(date_str, "%Y%m%d")
        except ValueError:
            continue

        if item_dt < cutoff:
            if item.is_file():
                item.unlink(missing_ok=True)
            else:
                for child in item.iterdir():
                    child.unlink(missing_ok=True)
                item.rmdir()
            log.info("Pruned old raw artifact: %s", item)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download & merge Copernicus forecast sub-datasets for one region."
    )
    parser.add_argument(
        "--date", required=True, help="Initialization date in YYYY-MM-DD format"
    )
    parser.add_argument(
        "--region", required=True, help="Region key matching config.yaml"
    )
    parser.add_argument(
        "--lead-days",
        type=int,
        default=3,
        help="Forecast horizon in days (0 for bootstrap, 3 for daily)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=4,
        help="Max download retries per sub-dataset",
    )
    parser.add_argument(
        "--wait-sec",
        type=int,
        default=300,
        help="Seconds to wait between retries",
    )
    parser.add_argument(
        "--prune-days",
        type=int,
        default=4,
        help="Prune raw files older than this many days (<=0 to disable)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    config_path = root / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.yaml at {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ingest_region(
        target_date=args.date,
        lead_days=args.lead_days,
        region=args.region,
        cfg=cfg,
        raw_root=root / "data" / "raw",
        retries=args.retries,
        wait_sec=args.wait_sec,
    )
    if args.prune_days > 0:
        prune_raw_files(root / "data" / "raw", args.region, args.date, args.prune_days)


if __name__ == "__main__":
    main()
