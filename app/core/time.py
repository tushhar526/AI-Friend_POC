from datetime import datetime
from zoneinfo import ZoneInfo

from app.core.config import get_settings


def app_tzinfo() -> ZoneInfo:
    return ZoneInfo(get_settings().app_timezone)


def now_local() -> datetime:
    return datetime.now(app_tzinfo())


def format_datetime(dt: datetime) -> str:
    """ISO 8601 with offset (seconds precision).

    Timezone-aware datetimes are rendered as given, so a stored turn timestamp
    keeps the offset of the original statement. Naive datetimes are treated
    as app-timezone. The backend clock (now_local) stays authoritative.
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=app_tzinfo())
    return dt.isoformat(timespec="seconds")


def format_relative_time(dt: datetime, now: datetime | None = None) -> str:
    """Deterministic, human relative label for a past timestamp.

    Used to distinguish "when the user originally said something" from the
    current date in retrieved-memory context. Pure date arithmetic in the app
    timezone; no natural-language parsing.
    """
    current = now or now_local()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=app_tzinfo())
    days = (current.astimezone(app_tzinfo()).date() - dt.astimezone(app_tzinfo()).date()).days
    if days <= 0:
        return "today"
    if days == 1:
        return "yesterday"
    if days < 7:
        return f"{days} days ago"
    weeks = days // 7
    if weeks < 5:
        return f"{weeks} week{'s' if weeks > 1 else ''} ago"
    months = days // 30
    if months < 12:
        return f"{months} month{'s' if months > 1 else ''} ago"
    years = days // 365
    return f"{years} year{'s' if years > 1 else ''} ago"