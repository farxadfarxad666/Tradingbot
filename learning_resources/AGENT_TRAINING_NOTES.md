# Agent Training Notes

These notes are distilled from the local books folder. They are not copied book text. They are implementation rules for this project.

## Core Doctrine

The system must trade only when four conditions agree:

1. There is a measurable technical setup.
2. Macro/fundamental context does not contradict the setup.
3. Political/news risk is not extreme.
4. Execution quality is acceptable: spread, liquidity, slippage, stop distance, and session conditions.

Agents may analyze. `TraderBrain` decides. `RiskEngine` can veto. `ExecutionEngine` executes only approved requests.

## Larry Harris - Market Microstructure Lessons

Implementation rules:

- Spread is a real trading cost, not a cosmetic number.
- Slippage must be tracked per order.
- Market orders are dangerous during thin liquidity and news events.
- Wider spread means lower signal quality.
- Execution quality must be logged separately from signal quality.
- Low liquidity sessions need smaller size or no trade.
- Avoid trading around rollover and market-close liquidity gaps.

Code impact:

- Add `SessionAgent` later.
- Add execution quality logs.
- Add max-spread and max-slippage checks.
- Add rule: no trade if spread expands beyond normal XAUUSD regime.

## David Aronson - Evidence-Based Technical Analysis Lessons

Implementation rules:

- A signal is not trusted until it has been tested out-of-sample.
- Avoid optimizing too many parameters.
- Track failed signals, not only successful trades.
- Distinguish hypothesis generation from hypothesis validation.
- Do not let AI invent confidence without evidence.
- Keep every strategy version reproducible.

Code impact:

- Add backtest harness.
- Add strategy versioning.
- Add out-of-sample reports.
- Add false-discovery/overfitting warnings.

## Successful Algorithmic Trading Lessons

Implementation rules:

- Build from research to backtest to paper trading to demo, then only later real.
- Costs must be included: spread, slippage, commissions/swap if applicable.
- Separate data, strategy, risk, execution, and monitoring.
- Avoid hidden lookahead bias.
- Walk-forward testing is required before live deployment.

Code impact:

- Add `backtesting/`.
- Add paper trading loop.
- Add SQLite decision journal.
- Add config snapshots for every run.

## The New Trading for a Living Lessons

Implementation rules:

- Psychology problems become system problems: revenge trading, overtrading, increasing size after losses.
- The bot must have daily loss limits and max trades per day.
- No martingale.
- No grid averaging.
- No trade after kill-switch triggers.
- Risk discipline matters more than prediction.

Code impact:

- Keep `max_daily_loss_pct`.
- Add `max_trades_per_day` enforcement with journal.
- Add kill switch state file.
- Add cooldown after losses.

## XAUUSD Strategy Direction

Initial production direction:

- Trend-following, not scalping.
- H1 trend filter.
- M15 setup.
- M5 timing later.
- ATR-based stop.
- TP around 1.5R to 2R.
- Max one open position.
- No trade before/after high-impact USD news.
- Reduce size under high political risk.

## TraderBrain Checklist

Before allowing a trade:

1. Is action `BUY` or `SELL`, not `NO_TRADE`?
2. Is score above threshold?
3. Is risk level below `EXTREME`?
4. Is spread acceptable?
5. Is stop loss present?
6. Is take profit or exit rule present?
7. Is account within daily loss limit?
8. Is open-position limit respected?
9. Are AI agents supporting, neutral, or low-confidence rather than strongly contradicting?
10. Is execution mode still mock/demo unless explicitly approved?

