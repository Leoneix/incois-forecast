from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import xarray as xr
import yaml

from src.features import build_features_region
from src.infer import infer_region
from src.ingest import ingest_region, prune_raw_files
from src.preprocess import preprocess_region, prune_state_files


def _configure_logging(log_path: Path) -> logging.Logger:
    """Configure root and orchestrator loggers for console + daily log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(fmt)

    root_logger.addHandler(stream_handler)
    root_logger.addHandler(file_handler)
    return logging.getLogger("run_daily")


def _state_file_valid(path: Path) -> bool:
    """Return True if an existing state NetCDF opens cleanly and has >=1 time step."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with xr.open_dataset(path) as ds:
            return ds.sizes.get("time", 0) > 0
    except Exception:
        return False


def bootstrap_region(
    target_date: str,
    region: str,
    cfg: dict[str, Any],
    root: Path,
    retries: int,
    wait_sec: int,
    log: logging.Logger,
) -> None:
    """Populate data/state/<region>/ with max_lag_days + 2 past days (lead=0)."""
    reg_cfg = cfg["regions"][region]
    max_lag_days = int(reg_cfg.get("max_lag_days", 7))
    num_history_days = max_lag_days + 2

    dt_ref = datetime.strptime(target_date, "%Y-%m-%d")
    raw_root = root / "data" / "raw"
    state_root = root / "data" / "state"
    pre_root = root / "data" / "preprocessed"

    log.info(
        "[%s] Bootstrapping %d historical days prior to %s...",
        region,
        num_history_days,
        target_date,
    )
    for offset in range(num_history_days, 0, -1):
        hist_dt = dt_ref - timedelta(days=offset)
        hist_str = hist_dt.strftime("%Y-%m-%d")
        state_path = state_root / region / f"state_{hist_dt.strftime('%Y%m%d')}.nc"

        if _state_file_valid(state_path):
            log.info("[%s] State snapshot already exists, skipping %s", region, hist_str)
            continue

        ingest_region(
            target_date=hist_str,
            lead_days=0,
            region=region,
            cfg=cfg,
            raw_root=raw_root,
            retries=retries,
            wait_sec=wait_sec,
        )
        preprocess_region(
            target_date=hist_str,
            region=region,
            cfg=cfg,
            raw_root=raw_root,
            state_root=state_root,
            preprocessed_root=pre_root,
            add_lags=False,
            add_derived=False,
        )


def run_region_daily(
    target_date: str,
    region: str,
    cfg: dict[str, Any],
    root: Path,
    lead_days: int,
    retries: int,
    wait_sec: int,
    skip_ingest: bool,
    raw_keep_days: int,
) -> Path:
    """Execute ingest -> preprocess -> features -> infer -> prune for a single region."""
    raw_root = root / "data" / "raw"
    state_root = root / "data" / "state"
    pre_root = root / "data" / "preprocessed"
    feat_root = root / "data" / "features"
    fcst_root = root / "data" / "forecasts"
    models_root = root / "models"

    if not skip_ingest:
        ingest_region(
            target_date=target_date,
            lead_days=lead_days,
            region=region,
            cfg=cfg,
            raw_root=raw_root,
            retries=retries,
            wait_sec=wait_sec,
        )

    preprocess_region(
        target_date=target_date,
        region=region,
        cfg=cfg,
        raw_root=raw_root,
        state_root=state_root,
        preprocessed_root=pre_root,
        add_lags=True,
        add_derived=True,
    )

    build_features_region(
        target_date=target_date,
        region=region,
        cfg=cfg,
        preprocessed_root=pre_root,
        features_root=feat_root,
        models_root=models_root,
        lead_days=lead_days,
    )

    forecast_path = infer_region(
        target_date=target_date,
        region=region,
        cfg=cfg,
        features_root=feat_root,
        forecasts_root=fcst_root,
        models_root=models_root,
    )

    if raw_keep_days > 0:
        prune_raw_files(raw_root, region, target_date, keep_days=raw_keep_days)
    max_lag = int(cfg["regions"][region].get("max_lag_days", 7))
    prune_state_files(state_root, region, target_date, keep_days=max_lag + 3)
    return forecast_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="INCOIS daily probabilistic forecast pipeline orchestrator."
    )
    parser.add_argument(
        "--date",
        default=datetime.now().strftime("%Y-%m-%d"),
        help="Initialization date in YYYY-MM-DD format (default: today)",
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Populate state/<region>/ with max_lag_days + 2 past days (lead=0) before exiting",
    )
    parser.add_argument(
        "--regions",
        nargs="+",
        default=None,
        help="Subset of regions from config.yaml to run (default: all configured regions)",
    )
    parser.add_argument(
        "--lead-days",
        type=int,
        default=3,
        help="Forecast lead horizon in days (default: 3)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=4,
        help="Max Copernicus download retries per sub-dataset",
    )
    parser.add_argument(
        "--wait-sec",
        type=int,
        default=300,
        help="Seconds between download retries",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip Copernicus download and use existing raw_<region>_YYYYMMDD.nc",
    )
    parser.add_argument(
        "--raw-keep-days",
        type=int,
        default=4,
        help="Days to retain raw downloads before pruning (<=0 to disable)",
    )
    args = parser.parse_args()

    # Validate date format early
    datetime.strptime(args.date, "%Y-%m-%d")

    root = Path(__file__).resolve().parent
    config_path = root / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.yaml at {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    log = _configure_logging(root / "logs" / f"forecast_{args.date}.log")
    configured_regions = list(cfg["regions"].keys())
    target_regions = args.regions if args.regions else configured_regions

    unknown = [r for r in target_regions if r not in cfg["regions"]]
    if unknown:
        raise KeyError(
            f"Unknown region(s) {unknown}. Available in config.yaml: {configured_regions}"
        )

    log.info(
        "=== INCOIS Forecast Run | date=%s | mode=%s | regions=%s ===",
        args.date,
        "bootstrap" if args.bootstrap else "daily",
        ",".join(target_regions),
    )

    failures: dict[str, str] = {}
    for region in target_regions:
        try:
            if args.bootstrap:
                bootstrap_region(
                    target_date=args.date,
                    region=region,
                    cfg=cfg,
                    root=root,
                    retries=args.retries,
                    wait_sec=args.wait_sec,
                    log=log,
                )
            else:
                fcst = run_region_daily(
                    target_date=args.date,
                    region=region,
                    cfg=cfg,
                    root=root,
                    lead_days=args.lead_days,
                    retries=args.retries,
                    wait_sec=args.wait_sec,
                    skip_ingest=args.skip_ingest,
                    raw_keep_days=args.raw_keep_days,
                )
                log.info("[%s] Completed daily forecast: %s", region, fcst)
        except Exception as exc:
            failures[region] = str(exc)
            log.exception("[%s] Region failed: %s", region, exc)

    if failures:
        log.error("Completed with failures in regions: %s", list(failures.keys()))
        return 1

    log.info("All regions completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
