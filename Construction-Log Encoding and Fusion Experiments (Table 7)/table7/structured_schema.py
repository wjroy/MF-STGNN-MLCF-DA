"""Ordered fields and one-hot vocabularies for the Table 7 B/C construction units."""

from .structured import UnitSchema


BC_SCHEMAS = (
    UnitSchema(
        name="excavation depth condition",
        numerical_fields=("current_depth_m", "daily_depth_change_m"),
        categorical_fields=(
            ("relative_depth", (
                None, "deep", "medium depth", "shallow", "very deep", "very shallow",
            )),
            ("relative_daily_depth_change", (
                None, "no depth increase", "notable depth increase", "small depth increase",
            )),
            ("trend", (
                None, "depth increased gradually", "depth increased notably",
                "depth remained unchanged",
            )),
        ),
        card_layout=True,
    ),
    UnitSchema(
        name="earthwork condition",
        numerical_fields=("total_earthwork_m3", "daily_earthwork_change_m3"),
        categorical_fields=(
            ("relative_total_earthwork", (
                None, "high cumulative earthwork", "low cumulative earthwork",
                "medium cumulative earthwork", "very high cumulative earthwork",
                "very low cumulative earthwork",
            )),
            ("relative_daily_earthwork_change", (
                None, "large daily earthwork addition", "moderate daily earthwork addition",
                "no daily earthwork increase", "small daily earthwork addition",
            )),
            ("trend", (
                None, "cumulative earthwork increased sharply",
                "cumulative earthwork increased slightly",
                "cumulative earthwork increased steadily",
                "cumulative earthwork remained nearly unchanged",
            )),
        ),
        card_layout=True,
    ),
    UnitSchema(
        name="support action",
        numerical_fields=(),
        categorical_fields=(
            ("support_action", (None, "install", "none")),
            ("relative_level", (None, "Support installation is in progress", "no support installation")),
            ("trend", (
                None, "support action changed from install to install",
                "support action changed from install to none",
                "support action changed from none to install",
                "support action changed from none to none", "support action remained install",
                "support action remained none",
            )),
        ),
        card_layout=True,
    ),
    UnitSchema(
        name="weather and rainfall condition",
        numerical_fields=("rainfall_mm",),
        categorical_fields=(
            ("weather", (
                None, "dense drizzle", "heavy rain", "light drizzle", "light rain",
                "moderate drizzle", "moderate rain", "mostly clear", "overcast",
                "partly cloudy", "sunny",
            )),
            ("rainfall_level", (None, "heavy", "light", "moderate", "none", "trace")),
            ("relative_level", (
                None, "dense drizzle with light rainfall",
                "heavy rain with heavy or extreme rainfall",
                "heavy rain with moderate rainfall", "light drizzle with light rainfall",
                "light drizzle with very light rainfall", "light rain with light rainfall",
                "light rain with moderate rainfall", "light rain with very light rainfall",
                "moderate drizzle with light rainfall",
                "moderate drizzle with very light rainfall",
                "moderate rain with heavy or extreme rainfall",
                "moderate rain with light rainfall", "moderate rain with moderate rainfall",
                "mostly clear; no rainfall", "overcast; no rainfall",
                "partly cloudy; no rainfall", "sunny; no rainfall",
            )),
            ("trend", (
                None, "recent precipitation decreased", "recent precipitation increased",
                "recent precipitation increased sharply", "recent precipitation stayed low",
                "recent precipitation stayed near zero",
            )),
        ),
        card_layout=True,
    ),
    UnitSchema(
        name="temperature condition",
        numerical_fields=("temperature_c",),
        categorical_fields=(
            ("relative_level", (None, "cool", "hot", "mild", "very hot", "warm")),
            ("trend", (
                None, "temperature cooled down", "temperature fluctuated mildly",
                "temperature stayed cool", "temperature stayed hot", "temperature stayed mild",
                "temperature stayed warm", "temperature warmed up",
            )),
        ),
        card_layout=True,
    ),
)
