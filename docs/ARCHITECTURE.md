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
```

## API Layer

FastAPI exposes the trading core over HTTP:

```text
GET  /health
GET  /status
GET  /journal/latest
POST /analyze
POST /risk-check
POST /trader/decide
POST /political-override
POST /risk-config
```

The API currently runs in mock market mode. It can analyze, score, risk-check, and return mock execution output. It cannot enable live trading through `/risk-config`.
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

Current execution mode is mock/paper. Live MT5 execution should be added only after demo testing and explicit safety controls.

## TradingKnowledgeBase

`TradingKnowledgeBase` stores book-derived discipline as deterministic checks and audit notes:

- Market microstructure: spread and slippage are costs.
- Evidence-based testing: signals need out-of-sample validation.
- Algo workflow: research -> backtest -> paper -> demo -> live.
- Trading psychology: no revenge trading, no martingale, no grid, obey kill switches.

The source notes are stored in `learning_resources/AGENT_TRAINING_NOTES.md`.

## Risk Rules

The risk engine blocks trades when:

- Signal score is below threshold.
- Risk level is `EXTREME`.
- Spread is above `max_spread_points`.
- Max open positions is reached.
- Daily loss limit is reached.

It also calculates:

- Lot size.
- Stop loss.
- Take profit.
- Cash risk amount.

## MT5 Integration Point

`xauusd_system.mt5_connector.MT5Connector` is the boundary for real MT5 access.

Current safe default:

- `RiskConfig.live_trading_enabled = False`
- `ExecutionEngine.execute_mock(...)`

Later real demo execution should call:

```python
connector = MT5Connector(config.symbol.symbol_candidates)
connector.connect()
connector.send_order(request)
```

Only do this on an XM MT5 demo account first.

## DataCollector

`MT5DataCollector` exports XM MT5 candles into standard CSV:

```powershell
python -m xauusd_system.data.collect mt5-prices --timeframe M15 --from-date 2021-04-27 --to-date 2026-04-27 --output data/raw/xauusd_prices.csv
```

The CSV becomes the input for technical features, research, labeling, training profile generation, and backtesting.

## Next Additions

1. Real XM MT5 market snapshot builder.
2. Economic calendar provider.
3. Manual political risk override file.
4. SQLite decision log.
5. Demo-only live execution adapter.
6. Backtest harness.
