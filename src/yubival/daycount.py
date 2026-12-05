"""Day-count conventions."""
from __future__ import annotations

import calendar
from datetime import date

CONVENTIONS = ("30/360", "ACT/365F", "ACT/ACT")


def year_fraction(start: date, end: date, convention: str) -> float:
    """Signed year fraction between two dates."""
    if end < start:
        return -year_fraction(end, start, convention)
    if convention == "ACT/365F":
        return (end - start).days / 365.0
    if convention == "30/360":  # US bond basis
        d1 = min(start.day, 30)
        d2 = 30 if end.day == 31 and d1 == 30 else end.day
        days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + d2 - d1
        return days / 360.0
    if convention == "ACT/ACT":  # ISDA: split by calendar year
        total, cursor = 0.0, start
        while cursor.year < end.year:
            boundary = date(cursor.year + 1, 1, 1)
            total += (boundary - cursor).days / (366 if calendar.isleap(cursor.year) else 365)
            cursor = boundary
        return total + (end - cursor).days / (366 if calendar.isleap(end.year) else 365)
    raise ValueError(f"unknown day-count convention: {convention!r}")


def add_months(d: date, months: int, anchor_day: int) -> date:
    """Shift by whole months, keeping the anchor day where the month allows it."""
    index = d.year * 12 + d.month - 1 + months
    year, month = divmod(index, 12)
    return date(year, month + 1, min(anchor_day, calendar.monthrange(year, month + 1)[1]))
