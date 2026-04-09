# Repository Knowledge: qca-formula-faithful-finite-horizon-monte-carlo-replic

## Project Overview
Finite-horizon Monte Carlo replication of the Avellaneda-Stoikov (2008) inventory-based
market-making model. Three experiments compare inventory-aware quoting vs symmetric
benchmark under two spread conventions.

## Architecture
```
src/
  params.py      — SimParams dataclass (S0=100, T=1, dt=0.005, sigma=2, A=140, k=1.5)
  strategies.py  — Quote functions: reservation_price, formula/table spread, inventory/symmetric quotes
  simulation.py  — Monte Carlo engine: _simulate_single_path, run_monte_carlo_with_crn
  analysis.py    — Summary tables, comparison tables, markdown formatting
  plotting.py    — All matplotlib/seaborn visualizations

experiments/
  exp1.py  — Formula-faithful spread: gamma*sigma^2*(T-t) + (2/gamma)*ln(1+gamma/k)
  exp2.py  — Table-faithful spread: (2/gamma)*ln(1+gamma/k) [constant in time]
  exp3.py  — Four-arm CRN comparison of both spread conventions

tests/
  test_params.py       — Parameter validation tests
  test_strategies.py   — Quote function mathematical property tests
  test_simulation.py   — Monte Carlo engine tests (CRN, terminal profit, reproducibility)
  test_experiments.py  — Methodology adherence tests (paper claims)

run_all.py  — Main runner: runs all 3 experiments, saves results/RESULTS.md + figures
```

## Key Implementation Details

### Spread Conventions
- **Formula-faithful (Exp1):** `spread = gamma*sigma^2*(T-t) + (2/gamma)*ln(1+gamma/k)`
  - Time-dependent, wider at t=0, narrows to log term at t=T
- **Table-faithful (Exp2):** `spread = (2/gamma)*ln(1+gamma/k)` (constant)
  - Matches paper-reported values: ~1.33 (γ=0.01), ~1.29 (γ=0.1), ~1.15 (γ=0.5)

### Simulation Convention
- Event ordering: compute quotes at t → simulate executions → update price to t+dt
- Simultaneous fills: allowed via independent Bernoulli draws (one per side)
- CRN protocol: same price innovations + uniform draws reused across strategies
- Seed: 42 (per-gamma RNG: `np.random.default_rng([seed, int(gamma*1000)])`)

### Terminal Profit
- `Profit = X_T + q_T * S_T` (marked-to-market)
- Initial cash X_0=0, initial inventory q_0=0

### Validity Monitoring
- `lambda(delta)*dt > 1` triggers RuntimeWarning (Bernoulli approximation invalid)
- At gamma=0.5 with table spread, many steps have invalid probabilities (high fill rates)

## Running
```bash
python run_all.py          # Run all experiments (~23s)
pytest tests/ -v           # Run all 73 tests (~3s)
```

## Expected Results (Qualitative)
- Inventory-aware strategy: lower std(profit) AND lower std(inventory) vs symmetric
- Effect increases with gamma: strongest at gamma=0.5
- Mean profit sacrifice increases with gamma (inventory control costs profitability)
- Table-faithful spread closer to paper-reported values than formula-faithful

## Custom Implementation Note
All core algorithms are custom implementations (no library equivalent found via Context7):
- Avellaneda-Stoikov reservation price formula
- Finite-horizon spread formulas (Eq. 3.18)
- Bernoulli execution approximation
- CRN Monte Carlo comparison protocol
