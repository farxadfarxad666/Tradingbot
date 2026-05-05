# Trading Study Plan for the XAUUSD Agent

## Phase 1 - Market Mechanics

Read from Larry Harris:

- Bid/ask spread.
- Order types.
- Liquidity.
- Volatility.
- Transaction cost measurement.

Code impact:

- `SessionAgent`
- spread/slippage logs
- execution quality metrics

## Phase 2 - Evidence-Based Technical Rules

Read from David Aronson:

- Objective trading rules.
- Statistical testing.
- Data-mining bias.

Code impact:

- backtest module
- signal result database
- false-positive controls

## Phase 3 - Algo Trading Workflow

Read from Ernie Chan:

- Backtesting.
- Strategy research.
- Paper/live transition.

Code impact:

- paper trading loop
- parameter configs
- walk-forward tests

## Phase 4 - Financial ML Discipline

Read from Marcos Lopez de Prado:

- Labeling.
- Meta-labeling.
- Overfitting.
- Cross-validation for financial time series.

Code impact:

- ML research module
- out-of-sample validation
- AI confidence calibration

