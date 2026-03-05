# Path-Dependence Property in Chinese Equity Index Volatility

This repository implements the empirical analysis from the research paper on path-dependence in Chinese equity index volatility, replicating all five core experiments.

## Overview

The project tests whether realized volatility of Chinese equity indices is better explained by path-dependent features derived from historical price paths versus traditional non-path-dependent models.

## Experiments

### Experiment 1: Path-Dependence Property (Table 1 / Figure 2)
Tests PD model vs non-PD null using adjusted R-squared and cumulative MSE over time.

### Experiment 2: PD Components M1-M5 (Table 2 / Figure 5)
Compares five simple path-dependent models to determine the most informative PD encoding.

### Experiment 3: In-Sample Fit Comparison (Tables 4-7)
Compares HAR family vs HAR-PD family models with AIC/BIC metrics.

### Experiment 4: Rolling Out-of-Sample Forecasting (Table 8)
Comprehensive rolling-window forecasting with Model Confidence Set evaluation.

### Experiment 5: Robustness Checks (Tables 9-10)
Validates results under alternative windows and datasets.

## Data Requirements

5-minute intraday price data for six Chinese equity indices from Wind database:
- SSE Composite (000001): 2005-01-04 to 2023-12-29
- SSE 50 (000016): 2005-01-04 to 2023-12-29
- CSI 300 (000300): 2005-04-08 to 2023-12-29
- GEI/ChiNext (399006): 2010-06-01 to 2023-12-29
- SSE 50 ETF (510050): 2005-02-23 to 2023-12-29
- STAR 50 (000688): 2020-07-23 to 2023-12-29

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Set the MASSIVE_TOKEN environment variable:
```bash
export MASSIVE_TOKEN=your_api_key_here
```

Run all experiments:
```bash
python -m pytest tests/ -v
python run_experiments.py
```

## Project Structure

```
.
├── src/
│   ├── data_loader.py           # Data retrieval and preprocessing
│   ├── realized_measures.py     # RV, RBV, RTQ, CJ, RS, REX, REQ
│   ├── pd_features.py           # Path-dependent feature engineering
│   ├── models.py                # HAR family and HAR-PD models
│   ├── garch_models.py          # GARCH family models
│   ├── experiment_1.py          # Path-dependence property test
│   ├── experiment_2.py          # PD components comparison
│   ├── experiment_3.py          # In-sample fit comparison
│   ├── experiment_4.py          # Rolling OOS forecasting
│   └── experiment_5.py          # Robustness checks
├── tests/
│   ├── test_data_loader.py
│   ├── test_realized_measures.py
│   ├── test_pd_features.py
│   ├── test_models.py
│   └── test_experiments.py
├── results/
│   └── RESULTS.md               # All metrics and summary
├── run_experiments.py           # Main execution script
├── requirements.txt
└── README.md
```

## Results

All results including metrics, tables, and figures are saved in the `results/` directory. See `results/RESULTS.md` for a complete summary.

## Citation

This implementation follows the methodology described in the original research paper on path-dependence in Chinese equity index volatility.

## License

MIT
