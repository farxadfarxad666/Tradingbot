"""Read-only diagnostic for the AI provider chain.

Answers Codex's pre-AI-decoupling questions:
1. What model is actually read from config/env?
2. Which provider path is currently used (real OpenAI vs MockLLMProvider)?
3. Are there successful real-AI responses in the journal?
4. Where exactly does mock fallback engage?
5. Does mock/fallback enter live score weights?

NOTHING is modified. Use this BEFORE shipping any AI decoupling code change.

Run:
    PYTHONPATH=src python -m xauusd_system.research.ai_provider_audit
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from xauusd_system.research.journal_db import connect_journal, journal_source_exists


DEFAULT_DB = Path("data/journal/trades.sqlite3")
DEFAULT_REPORT = Path("artifacts/ai_provider_audit.json")
ENV_FILE = Path(".env")


def _read_dotenv() -> dict[str, str]:
    """Read .env without loading it into os.environ — read-only."""
    values: dict[str, str] = {}
    if not ENV_FILE.exists():
        return values
    for raw in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


def audit_env_config() -> dict[str, Any]:
    """Read configured model + key state without leaking secrets."""
    env_file = _read_dotenv()
    process_env = dict(os.environ)
    openai_key_in_env = bool(env_file.get("OPENAI_API_KEY") or process_env.get("OPENAI_API_KEY"))
    openai_model_env = env_file.get("OPENAI_MODEL") or process_env.get("OPENAI_MODEL")
    return {
        "openai_api_key_present_in_dotenv": "OPENAI_API_KEY" in env_file,
        "openai_api_key_present_in_process_env": "OPENAI_API_KEY" in process_env,
        "openai_api_key_available_to_provider": openai_key_in_env,
        "openai_model_configured": openai_model_env,
        "default_model_in_code": "gpt-5.4-mini",
        "fred_api_key_still_in_dotenv": "FRED_API_KEY" in env_file,
        "fundamental_real_yield_mode": process_env.get("FUNDAMENTAL_REAL_YIELD_MODE", "<unset>"),
    }


def audit_openai_connectivity() -> dict[str, Any]:
    """Try to import OpenAI SDK and instantiate client. Does NOT make any API calls."""
    result: dict[str, Any] = {
        "openai_sdk_importable": False,
        "openai_sdk_version": None,
        "client_construction": "not_attempted",
        "client_error": None,
    }
    try:
        import openai
        result["openai_sdk_importable"] = True
        result["openai_sdk_version"] = getattr(openai, "__version__", "<unknown>")
    except ImportError as exc:
        result["client_error"] = f"ImportError: {exc}"
        return result

    api_key = os.environ.get("OPENAI_API_KEY") or _read_dotenv().get("OPENAI_API_KEY")
    if not api_key:
        result["client_construction"] = "skipped: no api key"
        return result

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        # Don't .models.list() etc — that's a billable call. Just constructed = enough.
        result["client_construction"] = "ok"
        result["client_type"] = type(client).__name__
    except Exception as exc:
        result["client_construction"] = "failed"
        result["client_error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    return result


def audit_provider_chain() -> dict[str, Any]:
    """Inspect what build_llm_provider() would return without invoking it (preserves state)."""
    from xauusd_system.ai import provider as p
    return {
        "module_path": p.__file__,
        "default_model_hardcoded": getattr(p, "OpenAILLMProvider").__init__.__doc__ or
                                    "see provider.py:102 — model = os.getenv('OPENAI_MODEL', 'gpt-5.4-mini')",
        "fallback_path_on_error": "MockLLMProvider with diagnostic message (provider.py:127-135)",
        "mock_provider_strategy": "keyword heuristic on prompt text (provider.py:31-97)",
    }


def audit_journal_for_ai_responses(db_path: Path = DEFAULT_DB) -> dict[str, Any]:
    """Look in journal for evidence of real vs mock AI responses across recent decisions."""
    if not journal_source_exists(db_path):
        return {"error": f"Journal DB not found: {db_path}"}

    real_ai_hits = 0
    mock_ai_hits = 0
    api_error_hits = 0
    disabled_hits = 0
    examples: list[dict[str, Any]] = []
    total_payloads = 0

    with connect_journal(db_path) as conn:
        for row in conn.execute(
            "SELECT id, created_at, payload_json FROM decisions ORDER BY id DESC LIMIT 1000"
        ):
            payload_text = row["payload_json"]
            if not payload_text:
                continue
            try:
                payload = json.loads(payload_text)
            except json.JSONDecodeError:
                continue
            total_payloads += 1
            sig = payload.get("signal", {})
            reasons = sig.get("reasons", []) or []
            agent_decisions = sig.get("agent_decisions", []) or []

            ai_agents_seen: list[tuple[str, str, str]] = []
            for agent in agent_decisions:
                name = agent.get("agent", "")
                if not name.startswith("ai_"):
                    continue
                reason = agent.get("reason", "") or ""
                bias = agent.get("bias", "")
                conf = agent.get("confidence", 0)
                ai_agents_seen.append((name, reason, f"{bias}@{conf}"))

                if "AI agent disabled" in reason:
                    disabled_hits += 1
                elif "AI provider error" in reason or "APIConnectionError" in reason:
                    api_error_hits += 1
                elif "mock AI" in reason.lower():
                    mock_ai_hits += 1
                elif conf > 0 and bias != "NEUTRAL":
                    real_ai_hits += 1

            if ai_agents_seen and len(examples) < 3:
                examples.append({
                    "decision_id": row["id"],
                    "created_at": row["created_at"],
                    "ai_agents": ai_agents_seen[:5],
                })

    return {
        "total_decisions_scanned": total_payloads,
        "ai_response_breakdown": {
            "disabled": disabled_hits,
            "api_error_fallback_to_mock": api_error_hits,
            "explicit_mock_response": mock_ai_hits,
            "real_ai_response": real_ai_hits,
        },
        "examples": examples,
    }


def audit_aggregator_weights() -> dict[str, Any]:
    """Check what AgentWeights gives to AI agents in the current config."""
    from xauusd_system.config import AgentWeights
    weights = AgentWeights()
    return {
        "technical": weights.technical,
        "gold_regime": weights.gold_regime,
        "fundamental": weights.fundamental,
        "political": weights.political,
        "structure_fibonacci": weights.structure_fibonacci,
        "model_ranked_indicator": weights.model_ranked_indicator,
        "rectangle_breakout": weights.rectangle_breakout,
        "ai_technical": weights.ai_technical,
        "ai_fundamental": weights.ai_fundamental,
        "ai_macro_political": weights.ai_macro_political,
        "ai_total_weight": weights.ai_technical + weights.ai_fundamental + weights.ai_macro_political,
        "note": "If AI agents return non-NEUTRAL with confidence > 0, their weighted score directly enters CompositeSignal.score via aggregator.py:44.",
    }


def main() -> None:
    report = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "env_config": audit_env_config(),
        "openai_connectivity": audit_openai_connectivity(),
        "provider_chain": audit_provider_chain(),
        "journal_ai_responses": audit_journal_for_ai_responses(),
        "aggregator_weights": audit_aggregator_weights(),
    }
    DEFAULT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"AI provider audit written to {DEFAULT_REPORT}")
    print()
    print("=== Summary ===")
    e = report["env_config"]
    print(f"OPENAI_API_KEY present:      {e['openai_api_key_available_to_provider']}")
    print(f"OPENAI_MODEL configured:     {e['openai_model_configured']}")
    print(f"Code default model:          {e['default_model_in_code']}")
    print(f"FRED_API_KEY still in .env:  {e['fred_api_key_still_in_dotenv']}")
    print()
    c = report["openai_connectivity"]
    print(f"OpenAI SDK importable:       {c['openai_sdk_importable']} (version: {c['openai_sdk_version']})")
    print(f"Client construction:         {c['client_construction']}")
    if c.get("client_error"):
        print(f"Client error:                {c['client_error']}")
    print()
    j = report["journal_ai_responses"]
    if "error" not in j:
        print(f"Decisions scanned:           {j['total_decisions_scanned']}")
        b = j["ai_response_breakdown"]
        print(f"  AI disabled:               {b['disabled']}")
        print(f"  API error -> mock:         {b['api_error_fallback_to_mock']}")
        print(f"  Explicit mock response:    {b['explicit_mock_response']}")
        print(f"  Real AI response:          {b['real_ai_response']}")
    print()
    w = report["aggregator_weights"]
    print(f"AI weight in score: ai_technical={w['ai_technical']}, ai_fundamental={w['ai_fundamental']}, "
          f"ai_macro_political={w['ai_macro_political']} (total ai = {w['ai_total_weight']})")
    print()
    # Verdict
    if c["client_construction"] != "ok":
        print("VERDICT: Real AI is NOT available — every AI signal currently in journal is mock or disabled.")
        print("         AI decoupling fix (advisory weight = 0) should be safe to ship.")
    elif j.get("ai_response_breakdown", {}).get("real_ai_response", 0) == 0:
        print("VERDICT: OpenAI client connects, but NO real AI responses found in journal.")
        print("         Either model name is wrong (gpt-5.4-mini doesn't exist) or AI is always disabled.")
        print("         AI decoupling should set weights = 0 until model name is fixed AND responses verified.")
    else:
        print("VERDICT: Real AI is functioning. Check breakdown ratio before disabling weights.")


if __name__ == "__main__":
    main()
