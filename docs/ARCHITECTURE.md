# Architecture

## Flow

```text
MarketSnapshot
  -> TechnicalAgent
  -> FundamentalAgent
  -> PoliticalAgent
  -> AITechnicalAgent optional
  -> AIFundamentalAgent optional
  -> AIMacroPoliticalAgent optional
  -> TraderBrain
      -> TradingKnowledgeBase
      -> SignalAggregator
      -> RiskEngine
      -> ExecutionEngine
  -> TradeJournal
  -> MT5 broker reconciliation
```

Runtime operation is supervised by `xauusd_system.supervisor`, which keeps four services alive: `api`, `data_monitor`, `trader_long`, and `trader_short`.

## API Layer

FastAPI exposes the trading core over HTTP:

```text
GET  /health
GET  /status
GET  /journal/latest
GET  /dashboard
GET  /entry-conditions
GET  /deals/analytics
GET  /risk-modes
GET  /risk-balance-policies
GET  /supervisor/status
POST /analyze
POST /risk-check
POST /trader/decide
POST /political-override
POST /risk-config
POST /risk-mode
POST /risk-balance-policy
POST /mt5/deals/sync
POST /supervisor/restart
```

Direct API analysis can analyze, score, risk-check, and return execution output. Real MT5 orders are sent by the supervised `trader_loop` processes only when live execution is explicitly enabled and all risk gates pass. `/risk-config`, `/risk-mode`, and `/risk-balance-policy` update runtime risk policy; they do not bypass execution safeguards.
API decisions are recorded in `data/journal/trades.sqlite3` unless `record_journal` is false.

AI agents are disabled by default and can be enabled per `/analyze` request with:

```json
{
  "enable_ai": true,
  "ai_context": "news or macro-political context"
}
```

You can also enable categories separately:

```json
{
  "enable_ai_technical": true,
  "enable_ai_fundamental": true,
  "enable_ai_macro_political": true,
  "ai_technical_context": "extra chart notes",
  "ai_fundamental_context": "macro notes",
  "ai_macro_political_context": "news notes"
}
```

If `OPENAI_API_KEY` is not set, AI agents use a local mock provider. If the key is set and the OpenAI SDK is installed, they use the Responses API through `OpenAILLMProvider`.

## Agent Contract

Each agent returns:

```json
{
  "agent": "technical",
  "bias": "BUY",
  "confidence": 75,
  "risk_level": "MEDIUM",
  "reason": "human-readable explanation"
}
```

Agents do not place trades. They only provide structured opinions.

## TraderBrain

`TraderBrain` is the central trading decision layer. It is the only module allowed to convert agent opinions into a trade request.

```text
AgentDecision[]
  -> TradingKnowledgeBase audit
  -> SignalAggregator
  -> CompositeSignal
  -> RiskEngine
  -> RiskDecision
  -> ExecutionEngine
```

`TraderBrain` returns a structured decision. The live trader loop then applies runtime guards, order locking, MT5 account/position checks, and position protection rules before sending an order.

## TradingKnowledgeBase

`TradingKnowledgeBase` stores book-derived discipline as deterministic checks and audit notes:

- Market microstructure: spread and slippage are costs.
- Evidence-based testing: signals need out-of-sample validation.
- Algo workflow: research -> backtest -> paper -> controlled live -> scale only after current broker metrics and walk-forward validation agree.
- Trading psychology: no revenge trading, no martingale, no grid, obey kill switches.

The source notes are stored in `learning_resources/AGENT_TRAINING_NOTES.md`.

## Risk Rules

The risk engine blocks trades when:

- Signal score is below threshold.
- Risk level is `EXTREME`.
- Spread is above `max_spread_points`.
- Max open positions is reached.
- Daily loss limit is reached.
- Floating loss limit is reached.
- Total open risk/lot caps are reached.
- Runtime `live_min_signal_score` is not met.
- A max single-loss dollar cap rejects or shrinks the lot.
- Manual/unprotected open positions have no SL/TP.
- Broker reconciliation reports recent orphan positions or poor live quality.

It also calculates:

- Lot size.
- Stop loss.
- Take profit.
- Cash risk amount.

## MT5 Integration

`xauusd_system.mt5_connector.MT5Connector` is the boundary for real MT5 access.

Current boundaries:

- `RiskConfig.live_trading_enabled = False`
- `ExecutionEngine.execute_mock(...)`
- `trader_loop` owns real order sending when live execution is enabled.
- `position_manager` protects or closes existing MT5 positions.
- `mt5_deals.py` syncs broker history into `TradeJournal`.

Real order path:

```python
connector = MT5Connector(config.symbol.symbol_candidates)
connector.connect()
connector.send_order(request)
```

Account type is not a gate. Risk policy, strict bot ownership (`magic=260427` plus `xauusd` comment marker), SL/TP checks, order lock, and broker reconciliation are the safeguards.

## Broker Metrics

`deal_events` keeps all imported history for audit. The current broker-history view is based on the latest MT5 sync marker:

```text
POST /mt5/deals/sync?symbol=GOLD&days=365&bot_only=true
GET  /deals/analytics?current_only=true
```

`current_only=true` is the default for dashboard/API analytics. Rows not seen in the latest MT5 sync are stale audit rows and must not be mixed into live edge metrics.

## DataCollector

`MT5DataCollector` exports XM MT5 candles into standard CSV:

```powershell
python -m xauusd_system.data.collect mt5-prices --timeframe M15 --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/xauusd_prices.csv
```

The CSV becomes the input for technical features, research, labeling, training profile generation, and backtesting.

## Current Priority Additions

1. Decision provenance: persist config/risk mode/git SHA/process metadata for every accepted decision.
2. Execution linkage: explain and reduce MT5 orphan positions versus journal accepted decisions.
3. Live/backtest signal contract: make backtest use the same `TradingEngine.evaluate_once()` path as live.
4. Cost-realistic backtest: variable spread, commission, swap, and slippage.
5. Rolling walk-forward and stress tests before any scaling.
