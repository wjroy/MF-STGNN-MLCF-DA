"""Build the five daily construction-semantic units in Supplementary Note S1.

Consecutive daily records produce [days, 5] text units in FIELD_NAMES order,
with None marking an unavailable unit. Trends use the current and preceding six records.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
import math


FIELD_NAMES = (
    "excavation depth condition",
    "earthwork condition",
    "support action",
    "weather and rainfall condition",
    "temperature condition",
)
TREND_WINDOW = 7
_REFERENCE_FIELDS = ("depth", "earthwork_total", "temp")
_DEFAULT_THRESHOLDS = {
    "depth": (3.0, 6.0, 9.0, 12.0),
    "earthwork_total": (80000.0, 160000.0, 240000.0, 320000.0),
    "temp": (17.9, 24.7, 27.6, 28.7),
}
_NUMERIC_FIELDS = (
    "depth", "depth_change", "earthwork_total", "earthwork_daily",
    "rain_amount", "temp",
)
_CATEGORICAL_FIELDS = ("support", "weather")
_WEATHER_CATEGORIES = frozenset((
    "sunny", "mostly clear", "partly cloudy", "overcast", "light drizzle",
    "moderate drizzle", "dense drizzle", "light rain", "moderate rain", "heavy rain",
))
_LEVEL_LABELS = {
    "depth": ("very shallow", "shallow", "medium depth", "deep", "very deep"),
    "earthwork_total": (
        "very low cumulative earthwork", "low cumulative earthwork",
        "medium cumulative earthwork", "high cumulative earthwork",
        "very high cumulative earthwork",
    ),
    "temp": ("cool", "mild", "warm", "hot", "very hot"),
}


def _number(value: object, field: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return Decimal(str(number))


def _measurement_text(value: Decimal) -> str:
    one_decimal = format(value, ".1f")
    return one_decimal if Decimal(one_decimal) == value else str(value)


def default_level_reference() -> dict[str, dict[str, object]]:
    """Return independent copies of the fixed Supplementary Note S1 cutoffs."""
    return {field: {"type": "fixed", "thresholds": list(values)}
            for field, values in _DEFAULT_THRESHOLDS.items()}


def _reference_thresholds(
    reference: Mapping[str, Mapping[str, object]],
) -> dict[str, list[Decimal]]:
    result = {}
    for field in _REFERENCE_FIELDS:
        try:
            raw = list(reference[field]["thresholds"])
        except (KeyError, TypeError) as exc:
            raise ValueError(f"level_reference requires {field}.thresholds") from exc
        if len(raw) != 4:
            raise ValueError(f"{field}.thresholds must contain four cutoffs")
        values = [_number(v, f"{field}.thresholds") for v in raw]
        if values != sorted(values):
            raise ValueError(f"{field}.thresholds must be nondecreasing")
        result[field] = values
    return result


def _normalize_record(record: Mapping[str, object], *, first_day: bool) -> tuple[dict, dict]:
    numbers, display = {}, {}
    for field in _NUMERIC_FIELDS:
        raw = None if field == "depth_change" and not first_day else record.get(field)
        if raw is None or raw == "unknown":
            numbers[field], display[field] = None, None
        else:
            numbers[field] = _number(raw, field)
            display[field] = str(raw)
            if field != "temp" and numbers[field] < 0:
                numbers[field] = None
    for field in _CATEGORICAL_FIELDS:
        value = record.get(field)
        numbers[field] = (value if isinstance(value, str) and value.strip()
                          and value != "unknown" else None)
    support = numbers["support"]
    display["support"] = support
    if support is not None and support.strip().casefold() in ("none", "no support installation"):
        numbers["support"] = "none"
    if numbers["weather"] not in _WEATHER_CATEGORIES:
        numbers["weather"] = None
    return numbers, display


def _quantile_level(value: Decimal, field: str, thresholds: dict) -> str:
    labels = _LEVEL_LABELS[field]
    for index, cutoff in enumerate(thresholds[field]):
        if value <= cutoff:
            return labels[index]
    return labels[-1]


def _depth_increment_level(value: Decimal) -> str:
    if value == 0:
        return "no depth increase"
    if value <= 0.5:
        return "very small depth increase"
    if value <= 1.5:
        return "small depth increase"
    return "notable depth increase"


def _earthwork_increment_level(value: Decimal) -> str:
    if value == 0:
        return "no daily earthwork increase"
    if value <= 500:
        return "small daily earthwork addition"
    if value <= 2000:
        return "moderate daily earthwork addition"
    return "large daily earthwork addition"


def _rain_level(value: Decimal) -> str:
    if value == 0:
        return "no rainfall"
    if value <= 2:
        return "very light rainfall"
    if value <= 10:
        return "light rainfall"
    if value <= 25:
        return "moderate rainfall"
    return "heavy or extreme rainfall"


def _trend(history: list[dict], field: str) -> str | None:
    if len(history) < TREND_WINDOW:
        return "insufficient history at project start"
    values = [row[field] for row in history]
    if any(value is None for value in values):
        return None
    first, last = values[0], values[-1]
    if field == "depth":
        delta = last - first
        if delta < 0:
            return None
        if delta < Decimal("0.05"):
            return "depth remained unchanged"
        if delta > 1:
            return "depth increased notably"
        if delta > Decimal("0.1"):
            return "depth increased gradually"
        return "depth increased slightly"
    if field == "earthwork_total":
        if first == 0:
            return "cumulative earthwork stayed at early-stage level"
        ratio = (last - first) / first
        if ratio < Decimal("0.01"):
            return "cumulative earthwork remained nearly unchanged"
        if ratio > Decimal("0.5"):
            return "cumulative earthwork increased sharply"
        if ratio > Decimal("0.1"):
            return "cumulative earthwork increased steadily"
        return "cumulative earthwork increased slightly"
    if field == "support":
        if all(value == first for value in values):
            return f"support action remained {last}"
        return f"support action changed from {first} to {last}"
    if field == "rain_amount":
        if all(value < Decimal("0.5") for value in values):
            return "recent precipitation stayed near zero"
        if last > max(values[:-1]) * 2:
            return "recent precipitation increased sharply"
        prior_mean = sum(values[:-1]) / len(values[:-1])
        if last > prior_mean:
            return "recent precipitation increased"
        if last < prior_mean * Decimal("0.5"):
            return "recent precipitation decreased"
        return "recent precipitation stayed low"
    if field == "temp":
        average = sum(values) / len(values)
        if max(values) - min(values) < 2:
            if average < 15:
                return "temperature stayed cool"
            if average < 22:
                return "temperature stayed mild"
            if average < 28:
                return "temperature stayed warm"
            return "temperature stayed hot"
        if last > first + 2:
            return "temperature warmed up"
        if last < first - 2:
            return "temperature cooled down"
        return "temperature fluctuated mildly"
    raise ValueError(f"unsupported trend field: {field}")


def _unit(field: str, value: str, level: str, trend: str | None, meaning: str) -> str | None:
    if trend is None:
        return None
    return (
        f"Field: {field}.\n"
        f"Value: {value}.\n"
        f"Relative level: {level}.\n"
        f"Trend: {trend}.\n"
        f"Meaning: {meaning}."
    )


def build_construction_templates(
    records: Sequence[Mapping[str, object]],
    *,
    level_reference: Mapping[str, Mapping[str, object]] | None = None,
) -> list[tuple[str | None, str | None, str | None, str | None, str | None]]:
    """Render five semantic units per daily record using frozen reference rules.

    An explicit ``level_reference`` requires depth, earthwork_total, and temp mappings, each
    containing four nondecreasing ``thresholds``. Extra entries are ignored. Each output
    row depends only on its current record, up to six previous records, and the
    supplied fixed thresholds. A unit with missing or undefined inputs is None.
    Valid cumulative values remain available for subsequent trend windows.
    Nonfinite and malformed numeric values raise ValueError.
    """
    thresholds = _reference_thresholds(default_level_reference() if level_reference is None
                                       else level_reference)
    output = []
    history: list[dict] = []
    for record in records:
        row, display = _normalize_record(record, first_day=not history)
        if history:
            previous_depth = history[-1]["depth"]
            if previous_depth is None or row["depth"] is None:
                row["depth_change"] = None
            else:
                advance = row["depth"] - previous_depth
                row["depth_change"] = advance if advance >= 0 else None
                display["depth_change"] = format(advance, "f")
        history.append(row)
        history = history[-TREND_WINDOW:]
        depth_valid = row["depth"] is not None and row["depth_change"] is not None
        earthwork_valid = row["earthwork_total"] is not None and row["earthwork_daily"] is not None
        support = row["support"]
        support_level = ("no support installation" if support == "none"
                         else "Support installation is in progress")
        weather, rain = row["weather"], row["rain_amount"]
        weather_valid = weather is not None and rain is not None
        weather_level = (f"{weather}; {_rain_level(rain)}" if rain == 0
                         else f"{weather} with {_rain_level(rain)}") if weather_valid else ""
        output.append((
            _unit(
                FIELD_NAMES[0],
                f"current depth {_measurement_text(row['depth'])} m; daily depth change {display['depth_change']} m",
                f"{_quantile_level(row['depth'], 'depth', thresholds)}; {_depth_increment_level(row['depth_change'])}",
                _trend(history, "depth"),
                "current excavation depth and recent excavation progress",
            ) if depth_valid else None,
            _unit(
                FIELD_NAMES[1],
                f"total earthwork {_measurement_text(row['earthwork_total'])} m3; daily earthwork change {display['earthwork_daily']} m3",
                f"{_quantile_level(row['earthwork_total'], 'earthwork_total', thresholds)}; {_earthwork_increment_level(row['earthwork_daily'])}",
                _trend(history, "earthwork_total"),
                "cumulative and daily excavation workload",
            ) if earthwork_valid else None,
            _unit(
                FIELD_NAMES[2], display["support"], support_level, _trend(history, "support"),
                "structural support installation activity",
            ) if support is not None else None,
            _unit(
                FIELD_NAMES[3],
                f"{weather}; daily rainfall {_measurement_text(rain)} mm",
                weather_level, _trend(history, "rain_amount"),
                "daily weather and precipitation conditions",
            ) if weather_valid else None,
            _unit(
                FIELD_NAMES[4], f"{_measurement_text(row['temp'])} C",
                _quantile_level(row["temp"], "temp", thresholds),
                _trend(history, "temp"), "daily mean air temperature",
            ) if row["temp"] is not None else None,
        ))
    return output


__all__ = ["FIELD_NAMES", "TREND_WINDOW", "default_level_reference",
           "build_construction_templates"]
