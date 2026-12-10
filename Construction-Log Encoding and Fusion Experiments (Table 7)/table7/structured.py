"""Structured construction encoding for Table 7 variants B and C.

Rows map unit names to fields in chronological order. In the B/C layout, each
unit starts with its five-column identity, followed by numerical fields and
categorical one-hot blocks. The active widths are (21, 23, 18, 47, 20).

``fit`` estimates numerical means and population standard deviations from the
supplied training rows; constant fields use scale 1. Reuse these statistics and
the declared vocabularies for validation, testing, and deployment.

``transform`` returns CPU float32 values [T, 5, 47] and a bool valid mask [T, 5].
True entries in the optional ``unavailable`` mask [T, 5] leave whole units zero.
Available units require finite numerical fields. The first column of each B/C
category block represents an unknown level. Additional fields are ignored.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Optional, Union

import torch
from mf_stgnn.construction_templates import FIELD_NAMES


UNIT_NAMES = FIELD_NAMES
UNIT_DIMS = (21, 23, 18, 47, 20)
PADDED_DIM = 47

Category = Union[str, bool, int, float, None]
Row = Mapping[str, Optional[Mapping[str, object]]]


def _field_name(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("unit and field names must be nonempty strings")
    return value


def _category_key(value: object) -> tuple[type, Category]:
    if value is None:
        return type(None), None
    if type(value) not in (str, bool, int, float):
        raise ValueError("categorical levels must be JSON scalar values")
    if type(value) is float and not math.isfinite(value):
        raise ValueError("categorical levels must be finite")
    return type(value), value


def _number(value: object, context: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{context} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{context} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{context} must be a finite number")
    return number


@dataclass(frozen=True)
class UnitSchema:
    """Field order and categorical vocabularies for one construction unit.

    ``categorical_fields`` accepts ordered ``(field, levels)`` pairs or a mapping.
    Each categorical level occupies one column. Integer, float, bool, and string
    categories are type-distinct. Five identity columns
    precede the fields and each category block starts with a reserved null level.
    """

    name: str
    numerical_fields: Sequence[str] = ()
    categorical_fields: Sequence[tuple[str, Sequence[Category]]] = ()
    card_layout: bool = True

    def __post_init__(self) -> None:
        _field_name(self.name)
        if self.card_layout is not True:
            raise ValueError("B/C units require the five identity columns")
        if isinstance(self.numerical_fields, (str, bytes)):
            raise ValueError("numerical_fields must be an ordered sequence of names")
        numerical = tuple(_field_name(field) for field in self.numerical_fields)
        raw_categories = self.categorical_fields
        if isinstance(raw_categories, Mapping):
            raw_categories = raw_categories.items()
        categorical = []
        for field, raw_levels in raw_categories:
            field = _field_name(field)
            if isinstance(raw_levels, (str, bytes)):
                raise ValueError(f"{field!r} requires an ordered sequence of levels")
            levels = tuple(raw_levels)
            keys = tuple(_category_key(level) for level in levels)
            if not levels or len(set(keys)) != len(keys):
                raise ValueError(f"{field!r} requires a nonempty, duplicate-free vocabulary")
            if levels[0] is not None:
                raise ValueError(f"{field!r} must reserve its first level for unknown categories")
            categorical.append((field, levels))
        names = numerical + tuple(field for field, _ in categorical)
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name!r} has duplicate numerical/categorical field names")
        object.__setattr__(self, "numerical_fields", numerical)
        object.__setattr__(self, "categorical_fields", tuple(categorical))

    @property
    def numerical_offset(self) -> int:
        return len(UNIT_NAMES)

    @property
    def output_dim(self) -> int:
        """Dimension before the common zero padding."""
        return self.numerical_offset + len(self.numerical_fields) + sum(
            len(levels) for _, levels in self.categorical_fields
        )


def _fixed_schemas(schemas: Sequence[UnitSchema]) -> tuple[UnitSchema, ...]:
    from .structured_schema import BC_SCHEMAS

    if tuple(schemas) != BC_SCHEMAS:
        raise ValueError("B/C encoding requires the fields, categories and column order in BC_SCHEMAS")
    return BC_SCHEMAS


def _rows_and_mask(
    rows: Iterable[Row], unavailable: object | None,
) -> tuple[tuple[Row, ...], torch.Tensor]:
    if isinstance(rows, (Mapping, str, bytes)):
        raise ValueError("rows must be an ordered iterable of per-unit row mappings")
    rows = tuple(rows)
    known_units = set(UNIT_NAMES)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping) or set(row) - known_units:
            raise ValueError(f"row {index} must map only declared unit names to field mappings")
    if unavailable is None:
        mask = torch.zeros((len(rows), len(UNIT_NAMES)), dtype=torch.bool)
    else:
        try:
            mask = torch.as_tensor(unavailable)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("unavailable must be a rectangular bool mask [T, 5]") from exc
        if mask.dtype != torch.bool or tuple(mask.shape) != (len(rows), len(UNIT_NAMES)):
            raise ValueError("unavailable must be a bool mask of shape [T, 5]")
        mask = mask.detach().to(device="cpu").clone()
    return rows, mask


def _read_unit(
    row: Row, schema: UnitSchema, row_index: int,
) -> tuple[list[float], list[int]]:
    context = f"row {row_index}, unit {schema.name!r}"
    values = row.get(schema.name)
    if not isinstance(values, Mapping):
        raise ValueError(f"{context} requires a field mapping when available")
    numerical = []
    for field in schema.numerical_fields:
        if field not in values:
            raise ValueError(f"{context} is missing numerical field {field!r}")
        numerical.append(_number(values[field], f"{context}, field {field!r}"))
    categorical = []
    for field, levels in schema.categorical_fields:
        if field not in values:
            raise ValueError(f"{context} is missing categorical field {field!r}")
        key = _category_key(values[field])
        level_keys = tuple(_category_key(level) for level in levels)
        try:
            level_index = level_keys.index(key)
        except ValueError:
            level_index = 0
        categorical.append(level_index)
    return numerical, categorical


class StructuredEncoder:
    """Standardize numerical fields and one-hot encode categorical fields.

    ``means`` and positive ``scales`` are five sequences in each schema's
    numerical-field order. ``fit`` estimates them; ``from_settings`` restores them.
    """

    def __init__(
        self,
        schemas: Sequence[UnitSchema],
        means: Sequence[Sequence[float]],
        scales: Sequence[Sequence[float]],
    ) -> None:
        self.schemas = _fixed_schemas(schemas)
        if len(means) != len(UNIT_NAMES) or len(scales) != len(UNIT_NAMES):
            raise ValueError("means and scales must each contain five per-unit sequences")
        parsed_means, parsed_scales = [], []
        for schema, unit_means, unit_scales in zip(self.schemas, means, scales):
            if len(unit_means) != len(schema.numerical_fields) or len(unit_scales) != len(
                schema.numerical_fields
            ):
                raise ValueError(f"{schema.name!r} numerical statistics do not match its fields")
            parsed_means.append(tuple(_number(value, "mean") for value in unit_means))
            unit_scales = tuple(_number(value, "scale") for value in unit_scales)
            if any(scale <= 0 for scale in unit_scales):
                raise ValueError("every numerical scale must be strictly positive")
            parsed_scales.append(unit_scales)
        self._means = tuple(parsed_means)
        self._scales = tuple(parsed_scales)

    @classmethod
    def fit(
        cls,
        schemas: Sequence[UnitSchema],
        training_rows: Iterable[Row],
        unavailable: object | None = None,
    ) -> StructuredEncoder:
        """Estimate numerical means and scales from supplied training rows.

        Each unit with numerical fields requires an available training row.
        Masked units are omitted; categorical vocabularies remain fixed.
        """
        schemas = _fixed_schemas(schemas)
        rows, mask = _rows_and_mask(training_rows, unavailable)
        if not rows:
            raise ValueError("training_rows must contain at least one row")
        means, scales = [], []
        for unit, schema in enumerate(schemas):
            samples = []
            for index, row in enumerate(rows):
                if mask[index, unit].item():
                    continue
                numbers, _ = _read_unit(row, schema, index)
                samples.append(numbers)
            if schema.numerical_fields:
                if not samples:
                    raise ValueError(f"{schema.name!r} has no available numerical training rows")
                reference = torch.tensor(samples, dtype=torch.float64)
                unit_means = reference.mean(dim=0).tolist()
                std = reference.std(dim=0, unbiased=False)
                unit_scales = torch.where(std == 0, torch.ones_like(std), std).tolist()
            else:
                unit_means, unit_scales = [], []
            means.append(unit_means)
            scales.append(unit_scales)
        return cls(schemas, means, scales)

    def transform(
        self, rows: Iterable[Row], unavailable: object | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return padded encodings [T, 5, 47] and a valid-unit mask [T, 5]."""
        rows, mask = _rows_and_mask(rows, unavailable)
        encoded = torch.zeros((len(rows), len(UNIT_NAMES), PADDED_DIM), dtype=torch.float32)
        for index, row in enumerate(rows):
            for unit, schema in enumerate(self.schemas):
                if mask[index, unit].item():
                    continue
                numbers, categories = _read_unit(row, schema, index)
                offset = schema.numerical_offset
                encoded[index, unit, unit] = 1.0
                standardized = [
                    (number - mean) / scale
                    for number, mean, scale in zip(numbers, self._means[unit], self._scales[unit])
                ]
                if standardized:
                    numeric_tensor = torch.tensor(standardized, dtype=torch.float32)
                    if not torch.isfinite(numeric_tensor).all().item():
                        raise ValueError(f"row {index}, unit {schema.name!r} exceeds float32 range")
                    encoded[index, unit, offset:offset + len(standardized)] = numeric_tensor
                offset += len(standardized)
                for (_, levels), category in zip(schema.categorical_fields, categories):
                    encoded[index, unit, offset + category] = 1.0
                    offset += len(levels)
        return encoded, ~mask

    def to_settings(self) -> dict[str, Any]:
        """Return a JSON-compatible copy of schemas and fitted statistics."""
        return {
            "version": 2,
            "units": [
                {
                    "name": schema.name,
                    "numerical_fields": list(schema.numerical_fields),
                    "categorical_fields": [
                        {"name": field, "levels": list(levels)}
                        for field, levels in schema.categorical_fields
                    ],
                    "means": list(self._means[unit]),
                    "scales": list(self._scales[unit]),
                    "card_layout": schema.card_layout,
                }
                for unit, schema in enumerate(self.schemas)
            ],
        }

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any]) -> StructuredEncoder:
        """Load fitted means and scales for the fixed B/C column layout."""
        from .structured_schema import BC_SCHEMAS

        try:
            if set(settings) != {"version", "units"} or type(settings["version"]) is not int:
                raise ValueError("settings require integer version and units")
            if settings["version"] != 2:
                raise ValueError("B/C encoding requires settings version 2")
            units = settings["units"]
            if len(units) != len(BC_SCHEMAS):
                raise ValueError("settings require five construction units")
            means, scales = [], []
            unit_keys = {"name", "numerical_fields", "categorical_fields", "card_layout", "means", "scales"}
            for unit, expected in zip(units, BC_SCHEMAS):
                if set(unit) != unit_keys:
                    raise ValueError("each unit requires schema, means, and scales")
                categories = []
                for field in unit["categorical_fields"]:
                    if set(field) != {"name", "levels"}:
                        raise ValueError("categorical fields require name and levels")
                    categories.append((field["name"], field["levels"]))
                schema = UnitSchema(unit["name"], unit["numerical_fields"], categories,
                                    card_layout=unit["card_layout"])
                if schema != expected:
                    raise ValueError(f"expected the B/C fields, categories and column order for {expected.name!r}")
                means.append(unit["means"])
                scales.append(unit["scales"])
            return cls(BC_SCHEMAS, means, scales)
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid structured-encoding settings") from exc


__all__ = ["UNIT_NAMES", "UNIT_DIMS", "PADDED_DIM", "UnitSchema", "StructuredEncoder"]
