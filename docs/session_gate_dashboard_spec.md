# Session Gate Dashboard Counter — Specification

**Owner:** Claude (spec) → Codex (implementation, owns dashboard).
**Status:** P1 — после session gate ✓ landed in code (`risk.py:69-79`).
**Goal:** показать на dashboard сколько entries за день / неделю / месяц заблокированы session gate'ом, с распределением по часам.

## Why

Session gate сейчас работает silently — decision получает `controls=["session_blocked: hour_21_utc"]` и попадает в journal, но dashboard это не суммирует. Без видимой метрики:
- Невозможно понять "работает ли gate" не делая SQL
- Невозможно увидеть pattern (всегда ли блокируется в hour 21? может ли расширяться на другие часы?)
- Farhad не видит value прямого PnL save'а (+212 на 5 trades)

## Data source

`journal.decisions` table → `payload_json.signal.controls` array (когда `risk_allowed = 0`).

SQL для счёта:
```sql
SELECT
  CAST(strftime('%H', created_at) AS INTEGER) AS hour_utc,
  COUNT(*) AS blocked_count
FROM decisions
WHERE created_at >= datetime('now', '-7 days')
  AND risk_allowed = 0
  AND payload_json LIKE '%session_blocked%'
GROUP BY hour_utc
ORDER BY hour_utc;
```

Альтернативно — добавить отдельную column `block_reason` в `decisions` table (по аналогии с уже существующим `execution_message`), которая хранит machine-readable код `session_blocked_hour_21`, `news_blocked`, `spread_blocked`, etc. Это **option** для будущего refactor — текущий patch не требует schema change.

## Dashboard panel design

В `dashboard.py` существует `entry_conditions` panel и `risk_dashboard`. Добавить новую секцию `session_gate_status`:

```json
{
  "session_gate": {
    "enabled": true,
    "blocked_hours_utc": [21],
    "blocked_today": 0,
    "blocked_last_7d": 5,
    "blocked_last_30d": 18,
    "last_blocked": {
      "decision_id": 12973,
      "created_at": "2026-05-14T21:13:22Z",
      "hour_utc": 21,
      "action": "SELL",
      "score": -75.0,
      "reason": "session gate: hour 21 UTC blocked"
    },
    "blocked_by_hour_last_30d": {
      "21": 18
    }
  }
}
```

Render in HTML dashboard как панель:
```
┌─ Session Gate ─────────────────────┐
│ Status: ENABLED                    │
│ Blocked hours: 21 UTC              │
│                                    │
│ Blocked today:       0             │
│ Blocked last 7d:     5             │
│ Blocked last 30d:    18            │
│                                    │
│ Last blocked: 2026-05-14 21:13     │
│   action=SELL score=-75.0          │
└────────────────────────────────────┘
```

## Implementation outline

1. **`dashboard.py`** — new builder function:
```python
def build_session_gate_status(journal: TradeJournal, config: RiskConfig) -> dict:
    if not config.session_gate_enabled:
        return {"enabled": False}
    
    # Counts via SQL
    blocked_counts = journal.count_session_blocked(window_days=[1, 7, 30])
    last_blocked = journal.latest_session_blocked()
    by_hour = journal.session_blocked_by_hour(window_days=30)
    
    return {
        "enabled": True,
        "blocked_hours_utc": list(config.session_blocked_hours_utc),
        "blocked_today": blocked_counts[1],
        "blocked_last_7d": blocked_counts[7],
        "blocked_last_30d": blocked_counts[30],
        "last_blocked": last_blocked,
        "blocked_by_hour_last_30d": by_hour,
    }
```

2. **`journal.py`** — add 3 query helpers (read-only):
```python
def count_session_blocked(self, *, window_days: list[int]) -> dict[int, int]:
    """Returns {window_days: count}."""
    ...

def latest_session_blocked(self) -> dict | None:
    """Latest decision blocked by session gate, or None."""
    ...

def session_blocked_by_hour(self, *, window_days: int) -> dict[int, int]:
    """Histogram by UTC hour."""
    ...
```

Pattern: `payload_json LIKE '%session_blocked%'` для поиска. Optionally можно искать в `controls` field если она парсится отдельно.

3. **API endpoint** — `dashboard()` уже агрегирует blocks, добавить `session_gate` в response.

4. **HTML render** — добавить панель в `server.py` HTML template.

## Tests

```python
def test_dashboard_exposes_session_gate_status_when_enabled():
    journal = TradeJournal(":memory:")
    journal.record_decision(...)  # one with session_blocked
    journal.record_decision(...)  # one without
    config = AppConfig(risk=replace(AppConfig().risk, session_gate_enabled=True, session_blocked_hours_utc=(21,)))
    
    status = build_session_gate_status(journal, config.risk)
    assert status["enabled"]
    assert status["blocked_hours_utc"] == [21]
    assert status["blocked_last_30d"] == 1

def test_dashboard_session_gate_disabled_when_config_off():
    journal = TradeJournal(":memory:")
    config = AppConfig(risk=replace(AppConfig().risk, session_gate_enabled=False))
    
    status = build_session_gate_status(journal, config.risk)
    assert status["enabled"] is False
```

## Effort estimate

| Task | Time |
|---|---|
| 3 journal SQL helpers | 45 min |
| `build_session_gate_status` | 30 min |
| API `/dashboard` integration | 15 min |
| HTML panel | 30 min |
| Tests | 30 min |
| **Total** | **~2.5 hours** |

## Open questions for Codex

1. Хочешь отдельную панель `session_gate` или встроить в существующий `risk_dashboard`?
2. Window для counts — мой default (1d / 7d / 30d) или другие?
3. Когда в будущем добавим anti-pyramid — нужна ли отдельная subsection или один общий `session_blocked` counter?
4. Schema change (`block_reason` column в `decisions`) — делать сейчас или отложить?
