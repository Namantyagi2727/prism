"""The public status page. No key, no cookies, no JavaScript."""

import base64
import hashlib
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from fastapi import APIRouter, Request, Response
from fastapi.templating import Jinja2Templates

from prism.core import status
from prism.core.status import DAYS_SHOWN, FRESH_S, Day

router = APIRouter(tags=["operational"])

_TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

_BAR_HEIGHT = 44
_SMALLEST_GAP = 9  # one missed minute in a day would otherwise be invisible
_NAMED_GAPS = 3


def _style_hash() -> str:
    """Lets the browser accept the page's own stylesheet and no other."""
    page = (_TEMPLATES_DIR / "status.html").read_text(encoding="utf-8")
    style = re.search(r"<style>(.*?)</style>", page, re.S)
    assert style is not None
    return base64.b64encode(hashlib.sha256(style[1].encode()).digest()).decode()


_HEADERS = {
    "Content-Security-Policy": (
        f"default-src 'none'; style-src 'sha256-{_style_hash()}'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",  # for browsers that don't know frame-ancestors
    "Referrer-Policy": "no-referrer",
}


def day_of(moment: date) -> str:
    return f"{moment.day} {moment:%B %Y}"


def short_day(moment: date) -> str:
    return f"{moment.day} {moment:%b}"


def moment_of(moment: datetime) -> str:
    return f"{day_of(moment)}, {moment:%H:%M} UTC"


def count(number: int, thing: str) -> str:
    return f"{number:,} {thing}{'' if number == 1 else 's'}"


def length(minutes: int) -> str:
    hours, rest = divmod(minutes, 60)
    if not hours:
        return count(minutes, "minute")
    days, hours_left = divmod(hours, 24)
    if days:
        parts = [count(days, "day"), f"{hours_left} h" if hours_left else ""]
    else:
        parts = [f"{hours} h", f"{rest} min" if rest else ""]
    return " ".join(part for part in parts if part)


def duration(ms: float) -> str:
    if ms < 1:
        return "under 1 ms"
    if round(ms) < 1000:
        return f"{ms:.0f} ms"
    seconds = ms / 1000
    return f"{seconds:.1f} s" if seconds < 10 else f"{seconds:,.0f} s"


def dollars(cost: Decimal) -> str:
    return "under $0.01" if 0 < cost < Decimal("0.01") else f"${cost:,.2f}"


def percent(value: float) -> str:
    return "100%" if value == 100 else f"{value:.2f}%"


def share(part: int, whole: int) -> str:
    """Rounded, but never to nothing or to everything unless that's true."""
    if 0 < part < whole:
        if part * 100 < whole:
            return "under 1%"
        if part * 100 > whole * 99:
            return "over 99%"
    return f"{part / whole:.0%}"


@dataclass(frozen=True)
class _Bar:
    x: float  # in percent of the strip's width
    gap: float  # how much of the bar's height was missed
    label: str


def _bars(days: tuple[Day, ...]) -> list[_Bar]:
    bars = []
    for n, day in enumerate(days):
        gap = 0.0
        if day.missed:
            gap = max(_BAR_HEIGHT * day.missed / day.minutes, _SMALLEST_GAP)
        missed = f"{length(day.missed)} missed" if day.missed else "nothing missed"
        label = f"{day_of(day.date)}: {missed}"
        bars.append(_Bar(round(n * 100 / DAYS_SHOWN, 3), round(gap, 1), label))
    return bars


templates.env.filters.update(
    day_of=day_of,
    short_day=short_day,
    moment_of=moment_of,
    timespan=length,
    duration=duration,
    dollars=dollars,
    percent=percent,
)
templates.env.globals.update(share=share, count=count)


# HEAD is what most uptime checkers send.
@router.api_route("/status", methods=["GET", "HEAD"], include_in_schema=False)
async def status_page(request: Request) -> Response:
    report = await status.board.report()
    uptime = report.figures.uptime if report.figures else None
    days = uptime.days if uptime else ()
    gaps = [day for day in reversed(days) if day.missed]
    caching = f"public, max-age={FRESH_S}" if report.postgres else "no-store"
    return templates.TemplateResponse(
        request=request,
        name="status.html",
        context={
            "report": report,
            "figures": report.figures,
            "not_ai": {status.TEST_REPLIES, status.FROM_CACHE},
            "bars": _bars(days),
            "bar_height": _BAR_HEIGHT,
            "days_shown": DAYS_SHOWN,
            "named_gaps": gaps[:_NAMED_GAPS],
            "other_gaps": len(gaps[_NAMED_GAPS:]),
        },
        status_code=200 if report.postgres else 503,
        headers={**_HEADERS, "Cache-Control": caching},
    )
