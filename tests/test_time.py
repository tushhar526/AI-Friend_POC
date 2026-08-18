from datetime import datetime, timedelta, timezone

from app.core.time import format_relative_time

NOW = datetime(2026, 8, 18, 10, 0, 0, tzinfo=timezone.utc)


def _ago(days: int) -> datetime:
    return NOW - timedelta(days=days)


def test_today():
    assert format_relative_time(NOW, now=NOW) == "today"


def test_yesterday():
    assert format_relative_time(_ago(1), now=NOW) == "yesterday"


def test_days_ago():
    assert format_relative_time(_ago(2), now=NOW) == "2 days ago"
    assert format_relative_time(_ago(6), now=NOW) == "6 days ago"


def test_weeks_ago():
    assert format_relative_time(_ago(7), now=NOW) == "1 week ago"
    assert format_relative_time(_ago(21), now=NOW) == "3 weeks ago"
    assert format_relative_time(_ago(34), now=NOW) == "4 weeks ago"


def test_months_ago():
    assert format_relative_time(_ago(35), now=NOW) == "1 month ago"
    assert format_relative_time(_ago(180), now=NOW) == "6 months ago"


def test_years_ago():
    assert format_relative_time(_ago(365), now=NOW) == "1 year ago"
    assert format_relative_time(_ago(800), now=NOW) == "2 years ago"


def test_future_or_same_day_is_today():
    assert format_relative_time(NOW + timedelta(days=1), now=NOW) == "today"