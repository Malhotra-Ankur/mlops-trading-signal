# MLOps Trading Signal Pipeline

A minimal MLOps-style batch job that computes a rolling mean on OHLCV close prices and generates binary trading signals. Designed for reproducibility, observability, and deployment readiness.

---

## Project Structure

```
.
├── run.py            # Main pipeline script
├── config.yaml       # Pipeline configuration
├── data.csv          # Input OHLCV dataset (10,000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md
```

---

## Local Run

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

The final metrics JSON is printed to **stdout**. Logs are written to `run.log`.

---

## Docker Build & Run

### Build the image

```bash
docker build -t mlops-task .
```

### Run the container

```bash
docker run --rm mlops-task
```

- Exit code `0` = success
- Exit code `1` = failure (error metrics still written)

### Retrieve output files from a named container

If you need to copy `metrics.json` and `run.log` out of the container:

```bash
docker run --name mlops-run mlops-task
docker cp mlops-run:/app/metrics.json ./metrics.json
docker cp mlops-run:/app/run.log ./run.log
docker rm mlops-run
```

---

## Configuration (`config.yaml`)

| Field     | Type    | Description                          |
|-----------|---------|--------------------------------------|
| `seed`    | int     | NumPy random seed for reproducibility |
| `window`  | int     | Rolling mean window size              |
| `version` | string  | Pipeline version label                |

Example:

```yaml
seed: 42
window: 5
version: "v1"
```

---

## CLI Reference

```
python run.py --input <csv> --config <yaml> --output <json> --log-file <log>
```

| Flag          | Required | Description                    |
|---------------|----------|--------------------------------|
| `--input`     | ✅       | Path to OHLCV CSV file         |
| `--config`    | ✅       | Path to YAML config file       |
| `--output`    | ✅       | Path to write metrics JSON     |
| `--log-file`  | ✅       | Path to write log file         |

---

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 47,
  "seed": 42,
  "status": "success"
}
```

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Columns present: ['open', 'high']"
}
```

---

## Signal Logic

1. **Rolling mean**: computed on the `close` column with the configured `window`. The first `window-1` rows produce NaN and are excluded from signal computation.
2. **Signal**: `1` if `close > rolling_mean`, else `0`.
3. **signal_rate**: mean of all valid (non-NaN) signal values.

---

## Reproducibility

- `numpy.random.seed(seed)` is set before any processing.
- All parameters are config-driven — no hardcoded paths or magic numbers.
- Same config + same data always produces identical output.
