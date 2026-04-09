# Finite-Horizon Monte Carlo Replication: Inventory-Based Market Making

This repository replicates the finite-horizon Monte Carlo experiments from the
Avellaneda-Stoikov market-making model, comparing inventory-aware quoting strategies
against symmetric benchmarks.

## Experiments

### Exp 1: Formula-Faithful Finite-Horizon MC Replication
Uses the full finite-horizon spread formula:
`spread = gamma*sigma^2*(T-t) + (2/gamma)*ln(1 + gamma/k)`

### Exp 2: Table-Faithful Finite-Horizon MC Replication
Uses the table-implied spread (omitting the time-dependent term):
`spread = (2/gamma)*ln(1 + gamma/k)`

### Exp 3: Methodology Comparison of Spread Conventions
Direct comparison of both spread conventions under matched random numbers.

## Setup

```bash
pip install -r requirements.txt
```

## Running Experiments

```bash
python run_all.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Results

Results are saved in the `results/` directory:
- `results/RESULTS.md` — summary tables and metrics
- `results/exp1_*.png` — Experiment 1 figures
- `results/exp2_*.png` — Experiment 2 figures
- `results/exp3_*.png` — Experiment 3 figures

## Model Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| S_0 | 100 | Initial mid-price |
| T | 1 | Horizon |
| dt | 0.005 | Time step |
| sigma | 2 | Volatility |
| A | 140 | Arrival intensity scale |
| k | 1.5 | Arrival intensity decay |
| X_0 | 0 | Initial cash |
| q_0 | 0 | Initial inventory |
| N_paths | 1000 | Monte Carlo paths |
| Gamma | {0.01, 0.1, 0.5} | Risk aversion values |

## Reference

Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book.
*Quantitative Finance*, 8(3), 217–224.
