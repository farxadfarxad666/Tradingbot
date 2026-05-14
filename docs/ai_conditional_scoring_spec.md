# AI Conditional Scoring — Specification

**Owner:** Claude (spec) → Codex (implementation).
**Status:** P0 #4 (after session gate ✓ done, after news exception removal pending).
**Goal:** AI agents contribute to `CompositeSignal.score` ТОЛЬКО когда provider реально `openai` и ответ валидный. Mock / error / disabled → advisory in journal but `score weight = 0`.

## Motivation

Audit от 14:50 (`artifacts/ai_provider_audit.json`):
- Текущее runtime AI работает на реальном OpenAI — 1192/1197 real LLM responses в последних 1000 decisions
- НО `provider.py:127-135` имеет silent fallback на `MockLLMProvider` при любой ошибке
- Если ключ revoke'нется, network упадёт, или OpenAI вернёт неожиданный response → mock keyword-heuristic тихо станет частью score
- Это создаёт **fake confidence**: пользователь видит "AI: BUY 60%" не понимая что это keyword match по словам "ema50" / "war"

**Goal:** observable + safe AI scoring. Real AI → full weight. Anything else → advisory only.

## Current state (verified)

`src/xauusd_system/ai/provider.py`:
- `OpenAILLMProvider.__init__()` reads `OPENAI_MODEL` env var, default `gpt-5.4-mini`
- `complete_json()` returns `LLMResult(text, provider="openai", model)`
- `MockLLMProvider.complete_json()` returns `LLMResult(text, provider="mock", model=self.model, diagnostic=self.diagnostic)`
- `build_llm_provider()` (`:127-135`):
  - Tries `OpenAILLMProvider` if `OPENAI_API_KEY` is set
  - Falls back to `MockLLMProvider(diagnostic=...)` silently on any error

`src/xauusd_system/agents/ai_base.py`:
- Already has `provider` and `model` somewhere in agent decision metadata (per Codex 14:09 note)
- Need to verify exact structure and standardize

`src/xauusd_system/core/aggregator.py:44`:
- Score computed as `direction * weight * (confidence/100)` per agent
- AI weights: `ai_technical=15`, `ai_fundamental=15`, `ai_macro_political=20` (total 50)

## New design

### Standardize AI metadata schema

In `ai_base.py`, every AI `AgentDecision` MUST emit these keys in `metadata`:

```python
metadata = {
    "ai_provider": "openai" | "mock" | "error" | "disabled",  # canonical status
    "ai_model": "gpt-5.4-mini" | actual_model_name,           # what model responded
    "ai_response_ms": int,                                     # latency, 0 if mock/disabled
    "ai_error": Optional[str],                                 # error message if status != "openai"
    "ai_text_preview": str,                                    # first 200 chars of response, for journal
}
```

**Status mapping:**
- `"openai"` — `LLMResult.provider == "openai"` AND no parsing errors
- `"mock"` — `LLMResult.provider == "mock"` (silently fell back to MockLLMProvider)
- `"error"` — exception during provider call OR JSON parse error
- `"disabled"` — `--enable-ai` not set (no provider call attempted)

### Aggregator conditional weight

In `aggregator.py` `_weights()` (or similar score loop), AI agents get weight ONLY if `ai_provider == "openai"`:

```python
def _agent_score_contribution(agent_decision: AgentDecision, weight: float) -> float:
    name = agent_decision.agent
    if name.startswith("ai_"):
        provider_status = agent_decision.metadata.get("ai_provider", "disabled")
        if provider_status != "openai":
            return 0.0  # advisory only — record in journal, exclude from score
    direction = _direction_from_bias(agent_decision.bias)
    return direction * weight * (agent_decision.confidence / 100.0)
```

Bias and confidence still recorded in `agent_decisions[]` and `reasons[]` for transparency, just don't enter `CompositeSignal.score`.

### Journal — provider status visibility

Update `journal.record_decision()` to extract AI provider status into `decisions.payload_json` at top level for fast querying:

```python
payload["ai_provider_summary"] = {
    "ai_technical": metadata.get("ai_technical_provider"),
    "ai_fundamental": metadata.get("ai_fundamental_provider"),
    "ai_macro_political": metadata.get("ai_macro_political_provider"),
}
```

Or simpler: keep metadata in `agent_decisions[]`, allow `ai_provider_audit.py` to keep querying that path.

### Dashboard indicator

In `dashboard.py` (entry conditions panel):

```
AI Layer:
  ai_technical:      openai / gpt-5.4-mini   ✓
  ai_fundamental:    openai / gpt-5.4-mini   ✓
  ai_macro_political: mock                   ⚠️ advisory only
```

Show actual status of each AI agent on latest decision. Color-code:
- Green ✓ — `openai`
- Yellow ⚠️ — `mock` or `disabled`
- Red ❌ — `error`

### Tests (acceptance)

In `tests/test_system.py` (or new `tests/test_ai_conditional_scoring.py`):

```python
def test_aggregator_includes_openai_ai_weight():
    """When ai_provider='openai', AI confidence enters score."""
    ai_decision = AgentDecision(
        agent="ai_technical", bias=Bias.BUY, confidence=60,
        risk_level=RiskLevel.MEDIUM, reason="...",
        metadata={"ai_provider": "openai", "ai_model": "gpt-5.4-mini"},
    )
    # ... build composite, assert score reflects AI contribution

def test_aggregator_excludes_mock_ai_weight():
    """When ai_provider='mock', AI confidence does NOT enter score."""
    ai_decision = AgentDecision(
        agent="ai_technical", bias=Bias.BUY, confidence=60,
        risk_level=RiskLevel.MEDIUM, reason="...",
        metadata={"ai_provider": "mock", "ai_error": "OpenAI provider unavailable"},
    )
    # ... assert AI contribution to score == 0

def test_aggregator_excludes_error_ai_weight():
    """When ai_provider='error', AI confidence does NOT enter score."""
    # ... assert AI contribution == 0

def test_aggregator_excludes_disabled_ai_weight():
    """When ai_provider='disabled', AI confidence does NOT enter score."""
    # ... assert AI contribution == 0

def test_journal_captures_ai_provider_per_agent():
    """ai_provider tag survives the journal write path."""
    # ... record decision, query journal, verify metadata
```

## Implementation steps

1. **Phase A — metadata standardization (~1 hour):**
   - Edit `ai_base.py` to emit `ai_provider`, `ai_model`, `ai_response_ms`, `ai_error`, `ai_text_preview`
   - Verify `LLMResult` carries provider/model fields back to caller
   - Existing tests should pass — no behavior change yet

2. **Phase B — aggregator conditional (~30 min):**
   - Edit `aggregator.py` `_weights()` (or where individual agent score is computed)
   - Add the provider check for `agent.startswith("ai_")`
   - Run pytest, expect existing AI-impacting tests to still pass (since current provider IS openai in audit)

3. **Phase C — tests (~1 hour):**
   - Add 5 tests from above (or similar)
   - Verify all 4 paths: openai / mock / error / disabled
   - Update any tests that mocked AI before — they may need explicit `ai_provider` metadata now

4. **Phase D — dashboard (~30 min):**
   - Add AI provider summary to `dashboard.py` panel
   - JSON `/status` endpoint exposes `ai_provider_per_agent`

**Total: ~3 hours**

## Acceptance criteria

- [ ] `ai_base.py` emits standardized metadata keys для всех 3 AI agents
- [ ] Aggregator excludes non-openai AI from score (weight = 0)
- [ ] Aggregator includes openai AI normally (full weight)
- [ ] All 5 tests pass
- [ ] Dashboard shows per-agent AI provider status
- [ ] `python -m xauusd_system.research.ai_provider_audit` все ещё работает (читает новые metadata keys)
- [ ] Full pytest suite зелёный

## Risks

1. **Existing tests may break** — некоторые тесты могли создавать AI decisions без `ai_provider` metadata. Default: treat missing as `"disabled"` (weight = 0). Tests которые ожидали AI contribution to score должны явно set `"ai_provider": "openai"` в test metadata.
2. **Existing journal payloads** — старые decisions не имеют `ai_provider` field. Audit script должен gracefully handle missing field (treat as "unknown").
3. **Provider != openai в production** — если OpenAI key revoke'нется или network упадёт, AI agents начнут возвращать "mock" status. После этого patch'а AI weight автоматически уйдёт в 0 → fundamental_agent + technical_agent + gold_regime станут единственными scorers. Это **именно то поведение которое мы хотим** (fail-safe), но Farhad должен быть готов что без AI signal будет слабее.

## Open questions for Codex

1. `ai_base.py` exact location — `src/xauusd_system/agents/ai_base.py`?
2. Где сейчас в metadata лежит provider/model? Если уже есть — нужна только переименование. Если нет — добавить.
3. Aggregator code — какая точная функция считает score per agent? `_weights()`, `_forecast()`, или прямо в `combine()`?
4. Dashboard — какой endpoint и какой панель показывать? Существующий `entry_conditions` или новая `ai_layer_status`?
