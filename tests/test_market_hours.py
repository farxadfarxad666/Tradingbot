from datetime import datetime, timezone

from xauusd_system.data.market_hours import is_forex_open, market_closed_reason


def _utc(year, month, day, hour, minute=0):
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def test_open_during_weekday_business_hours():
    # Wednesday 12:00 UTC — clearly open
    assert is_forex_open(_utc(2026, 5, 27, 12, 0)) is True
    # Monday 03:00 UTC — Asia session, open
    assert is_forex_open(_utc(2026, 5, 25, 3, 0)) is True
    # Friday 20:59 UTC — open until 21:00
    assert is_forex_open(_utc(2026, 5, 29, 20, 59)) is True


def test_closed_on_saturday_all_day():
    assert is_forex_open(_utc(2026, 5, 30, 0, 0)) is False
    assert is_forex_open(_utc(2026, 5, 30, 12, 0)) is False
    assert is_forex_open(_utc(2026, 5, 30, 23, 59)) is False


def test_closed_friday_after_2100_utc():
    assert is_forex_open(_utc(2026, 5, 29, 21, 0)) is False
    assert is_forex_open(_utc(2026, 5, 29, 23, 30)) is False


def test_closed_sunday_before_2200_utc():
    assert is_forex_open(_utc(2026, 5, 31, 0, 0)) is False
    assert is_forex_open(_utc(2026, 5, 31, 12, 0)) is False
    assert is_forex_open(_utc(2026, 5, 31, 21, 59)) is False
    # 22:00 Sunday — open again
    assert is_forex_open(_utc(2026, 5, 31, 22, 0)) is True


def test_naive_datetime_treated_as_utc():
    naive = datetime(2026, 5, 30, 12, 0)  # Saturday no tz
    assert is_forex_open(naive) is False


def test_closed_reason_strings():
    assert "Saturday" in market_closed_reason(_utc(2026, 5, 30, 12, 0))
    assert "Friday" in market_closed_reason(_utc(2026, 5, 29, 22, 0))
    assert "Sunday" in market_closed_reason(_utc(2026, 5, 31, 12, 0))
    assert market_closed_reason(_utc(2026, 5, 27, 12, 0)) == "open"
