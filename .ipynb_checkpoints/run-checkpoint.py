"""
MLOps Batch Job: Trading Signal Pipeline
Computes rolling mean on OHLCV close price and generates binary signals.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="MLOps Trading Signal Pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON file")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path to log file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Console handler (stderr so stdout stays clean for metrics JSON)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping.")

    required_fields = {"seed", "window", "version"}
    missing = required_fields - config.keys()
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")

    if not isinstance(config["seed"], int):
        raise ValueError(f"'seed' must be an integer, got: {type(config['seed'])}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got: {config['window']}")
    if not isinstance(config["version"], str):
        raise ValueError(f"'version' must be a string, got: {type(config['version'])}")

    logger.info(
        f"Config loaded — seed={config['seed']}, window={config['window']}, version={config['version']}"
    )
    return config


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty (no rows).")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )

    # Coerce close to numeric; drop non-parseable rows
    original_len = len(df)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    dropped = original_len - len(df)
    if dropped:
        logger.warning(f"Dropped {dropped} rows with non-numeric 'close' values.")

    if df.empty:
        raise ValueError("No valid numeric rows remain after cleaning 'close' column.")

    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Processing: rolling mean + signal
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    """
    Compute rolling mean on 'close'. The first (window-1) rows will be NaN;
    those rows are excluded from signal computation downstream.
    """
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()
    nan_count = rolling_mean.isna().sum()
    logger.info(
        f"Rolling mean computed — window={window}, NaN warm-up rows={nan_count}"
    )
    return rolling_mean


def compute_signal(df: pd.DataFrame, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    """
    signal = 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN are excluded (signal stays NaN there).
    """
    signal = pd.Series(np.nan, index=df.index)
    valid_mask = rolling_mean.notna()
    signal[valid_mask] = (df.loc[valid_mask, "close"] > rolling_mean[valid_mask]).astype(int)
    valid_count = valid_mask.sum()
    logger.info(
        f"Signal generated — valid rows={valid_count}, "
        f"signal_1_count={int(signal[valid_mask].sum())}, "
        f"signal_0_count={int((signal[valid_mask] == 0).sum())}"
    )
    return signal


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(config: dict, df: pd.DataFrame, signal: pd.Series,
                    latency_ms: float) -> dict:
    valid_signal = signal.dropna()
    signal_rate = float(valid_signal.mean())
    return {
        "version": config["version"],
        "rows_processed": len(df),
        "metric": "signal_rate",
        "value": round(signal_rate, 4),
        "latency_ms": round(latency_ms),
        "seed": config["seed"],
        "status": "success",
    }


def write_metrics(metrics: dict, output_path: str, logger: logging.Logger):
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics written to {output_path}")


def write_error_metrics(version: str, error_message: str, output_path: str):
    error_metrics = {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }
    try:
        with open(output_path, "w") as f:
            json.dump(error_metrics, f, indent=2)
    except Exception:
        pass  # Best-effort; don't mask original error


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    logger = setup_logging(args.log_file)

    version = "v1"   # fallback before config is loaded
    start_time = time.time()

    logger.info("=" * 60)
    logger.info("Job started")
    logger.info(f"  input   : {args.input}")
    logger.info(f"  config  : {args.config}")
    logger.info(f"  output  : {args.output}")
    logger.info(f"  log-file: {args.log_file}")
    logger.info("=" * 60)

    try:
        # 1. Load + validate config
        config = load_config(args.config, logger)
        version = config["version"]

        # 2. Set random seed for reproducibility
        np.random.seed(config["seed"])
        logger.info(f"Random seed set to {config['seed']}")

        # 3. Load + validate dataset
        df = load_dataset(args.input, logger)

        # 4. Rolling mean
        rolling_mean = compute_rolling_mean(df, config["window"], logger)

        # 5. Signal generation
        signal = compute_signal(df, rolling_mean, logger)

        # 6. Compute metrics
        latency_ms = (time.time() - start_time) * 1000
        metrics = compute_metrics(config, df, signal, latency_ms)

        # 7. Write metrics
        write_metrics(metrics, args.output, logger)

        # 8. Summary log
        logger.info("Metrics summary:")
        for k, v in metrics.items():
            logger.info(f"  {k}: {v}")

        logger.info("Job completed successfully")
        logger.info("=" * 60)

        # Print final metrics JSON to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        error_msg = str(exc)
        logger.error(f"Job failed: {error_msg}", exc_info=True)
        logger.info("=" * 60)
        write_error_metrics(version, error_msg, args.output)
        # Print error metrics to stdout
        print(json.dumps({"version": version, "status": "error", "error_message": error_msg}, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
