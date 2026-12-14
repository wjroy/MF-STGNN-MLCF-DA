# Construction-log encoders and fusion strategies

The seven Table 7 configurations (A–G) forecast next-day wall deflection and ground settlement from seven days of monitoring. Variant E is MF-STGNN. Run the examples from this directory.

| Task | Dependencies | Install |
| --- | --- | --- |
| Train or evaluate A–C, or D–G with precomputed embeddings | PyTorch ≥1.10.1 | `python -m pip install -r requirements.txt` |
| Encode construction logs for D–G | PyTorch ≥2.5.1 and Transformers 4.51.0 | `python -m pip install -r requirements-gemma.txt` |

For training or evaluation with PyTorch 1.10.1, use a Python 3.9 environment and run `python -m pip install "torch==1.10.1" -r requirements.txt`.

## Variant hyperparameters

| Variant | Representation per unit | Fusion | Trend MLP | Frequency-band MLP |
| --- | --- | --- | --- | --- |
| A | None | Gated local and SP-GCN states | 7 → 32 → 16 | 21 → 32 → 16 |
| B | Structured features, 47 dimensions | Direct concatenation | 242 → 32 → 16 | 256 → 32 → 16 |
| C | Structured features, 47 dimensions | CS-GAT | 7 → 32 → 16 | 21 → 32 → 16 |
| D | Gemma 3 1B-IT, 1,152 dimensions | Direct concatenation | 5,767 → 32 → 16 | 5,781 → 32 → 16 |
| E | Gemma 3 1B-IT, 1,152 dimensions | CS-GAT | 7 → 32 → 16 | 21 → 32 → 16 |
| F | Qwen2.5-1.5B-Instruct, 1,536 dimensions | CS-GAT | 7 → 32 → 16 | 21 → 32 → 16 |
| G | Qwen2.5-3B-Instruct, 2,048 dimensions | CS-GAT | 7 → 32 → 16 | 21 → 32 → 16 |

B and D concatenate the five masked origin-day vectors in Table 1 order. Each node's trend MLP takes its seven displacement trend values and the construction vector. Its frequency-band MLP takes its 21 band values and the same vector. C and E–G apply cross-attention after SP-GCN, using one virtual node per construction unit. All variants use the gated forecast head.

## Default configuration

Shared model and training settings, including the MLP hidden width of 32, are defined in [table7/settings.py](table7/settings.py). Encoder dimensions and fusion strategies are defined in [table7/variants.py](table7/variants.py).

| Component | Settings |
| --- | --- |
| TDT | Causal trend window 5, state dimension 16, dropout 0.10 |
| SP-GCN | Two graph layers, state dimension 16, dropout 0.05, geometric kernel scale 0.3, matrix scaling floor 10⁻⁸ |
| Physical kernel | Initial `theta_a = 1` and `theta_b = 0`, trained jointly with the network |
| CS-GAT (C, E–G) | Key dimension 128, value dimension 96, attention temperature 2.5, dropout 0.05 |
| Adam | Batch size 32, initial learning rate 0.0003, weight decay 0.0001, betas (0.9, 0.999), epsilon 10⁻⁸ |
| Schedule and selection | Cosine decay to zero over 2,000 epochs, with early stopping after 20 epochs without improvement in validation MSE |
| Repetitions | Seeds 42, 2026, 3407, 0, 1. Training windows are shuffled within the training partition. |

## Model input and output

| Input | Shape and units |
| --- | --- |
| `history` | Floating point `[B, N, 7]`, cumulative displacements in training-normalized units |
| `coordinates`, `n_wall` | Normalized positions `[N, 2]` and number of wall nodes. Order wall nodes first, then ground nodes. Apply `mf_stgnn.normalize_coordinates` to the full profile once. |
| `wall_bounds_m`, `ground_distances_m`, `wall_depth_m` | Wall segment top and bottom depths `[n_wall, 2]`, ground-node distances from the wall `[N - n_wall]`, and wall depth in metres |
| `physical_matrix` | Signed symmetric `[N, N]` matrix before Eq. (7) scaling. Compute it from the model's kernel parameters and profile geometry, or supply the matrix paired with the selected checkpoint. |
| `units`, `valid_mask` | Origin-day features `[B, 5, d]` and boolean `[B, 5]`; true denotes an available unit. Omit both for A. |

```python
import torch
from table7 import build_variant

model = build_variant("E")
model.load_state_dict(prediction_state)
model.eval()
with torch.inference_mode():
    matrix = model.physical_matrix(wall_bounds_m, ground_distances_m, wall_depth_m)
    forecast = model(history, coordinates, n_wall, matrix, units, valid_mask)
    forecast_mm = forecast[..., 0] * scale_mm + offset_mm
```

`forecast` has shape `[B, N, 1]`. Supply floating inputs on the model device and boolean masks on that device. The inverse response transform uses the training offsets and scales for the same node order.

To use a trained E model with the MF-STGNN inference entry, pass the matrix returned by `model.physical_matrix` for the target profile and the following checkpoint.

```python
checkpoint = {"horizon_days": 1, "state_dict": {
    name: value for name, value in model.state_dict().items()
    if name not in ("theta_a", "theta_b")
}}
```

## Construction units

The five units are excavation depth, earthwork, support action, weather and rainfall, and temperature. Complete missing weather and rainfall fields before encoding the logs.

**B and C.** Both variants use [the same ordered fields and category vocabularies](table7/structured_schema.py). Each daily row maps the five unit names to dictionaries of the declared fields. For each available unit, columns 0–4 encode its identity in Table 1 order. Standardized numerical fields follow, then one one-hot block per categorical field. The first column in each block represents a null or unrecognized category. A missing field on an available unit raises an error. Use `unavailable` to mask a whole unit and set all its columns to zero.

The active widths are 21, 23, 18, 47 and 20, including the identity columns. Shorter units are right-padded with zeros to width 47. Fit numerical means and population standard deviations on training rows and reuse them for all partitions. A constant field uses scale 1.

```python
from table7.structured import StructuredEncoder
from table7.structured_schema import BC_SCHEMAS

encoder = StructuredEncoder.fit(BC_SCHEMAS, training_rows)
daily_units, daily_valid = encoder.transform(rows)
```

For each forecast, select the origin-day entries from `daily_units` (shape `[T, 5, 47]`) and `daily_valid` (shape `[T, 5]`) for both B and C. B flattens the five units into 235 features per monitoring node. C keeps them separate for cross-attention.

**D–G.** Prepare the four-field texts with the fixed templates in Supplementary Note S1. Depth cutoffs are 3, 6, 9 and 12 m; cumulative earthwork cutoffs are 80,000, 160,000, 240,000 and 320,000 m³; temperature cutoffs are 17.9, 24.7, 27.6 and 28.7 °C. Supply the local checkpoint and tokenizer for the selected encoder. Each unit is encoded independently and pooled over its valid tokens.

```python
from mf_stgnn import build_construction_templates, default_level_reference
from table7.text_encoders import make_text_encoder

reference = default_level_reference()
texts = build_construction_templates(chronological_records, level_reference=reference)
encoder = make_text_encoder("E", local_encoder_path, device=device)
daily_units, daily_valid = encoder.encode(texts)
```

Supply the preceding daily records needed for the trend fields. Use identical Gemma vectors for D and E on the same dates. For F and G, pass the same variant letter to `make_text_encoder` and `build_variant` and supply the corresponding Qwen2.5 checkpoint. Precomputed embeddings must match the encoder and feature dimension listed above.

Support-action descriptions and types remain in Value. Installation uses “Support installation is in progress.” as the relative level; `none` and `no support installation` both indicate a day without support work. Missing support fields make the unit unavailable.

Daily depth advance is calculated from consecutive depths; the first record may supply `depth_change`. Weather inputs comprise one of the ten categories in Supplementary Note S1 and daily rainfall in mm. Missing fields (`None`, `"unknown"` or absent keys), negative non-temperature quantities, unrecognized weather categories, and undefined decreasing depth trends make the affected unit unavailable (`None`), with a false embedding mask. Valid cumulative values remain usable for later trends. Numeric values must be finite. The first six records report insufficient history. An explicit `level_reference` can supply the reference used for a model with different site limits.

## Training and evaluation

Call `ExperimentData.from_days` with the complete consecutive daily sequence: displacement measurements in mm `[T, N]`, a boolean measurement mask of the same shape, and optional construction units `[T, 5, d]` and masks `[T, 5]`. Unmeasured displacement entries may be NaN. The measurement mask identifies actual observations for both history preparation and target scoring.

The entry point first builds all seven-day/next-day windows, then partitions their chronological target dates in the ratio 5:2:3. For `S = T - 7` windows, training ends at `floor(S / 2)` and validation ends at `floor(7 * S / 10)`; the remaining windows are test examples. Validation and test histories can include preceding dates across a partition boundary. `data.train`, `data.validation` and `data.test` retain the global `origin_rows` and `target_rows`.

Each history uses only measurements available by its forecast origin. Internal gaps are linearly interpolated. A gap extending to the origin takes the last available measurement. A leading gap requires an earlier measurement at the same node. Construction units are selected at the origin. For B and C, fit the numerical feature statistics on training rows and reuse them for validation and testing. The text encoders for D–G remain frozen.

Response offsets and population standard deviations are fitted per node to measured entries from the beginning of the sequence through the last training target day. A constant response uses scale 1. Validation and test use these same statistics, available as `data.normalization.offset` and `.scale`.

```python
from table7 import TRAINING_SEEDS, TrainingSettings, build_variant
from table7.experiment import ExperimentData, run_experiment

data = ExperimentData.from_days(
    displacements_mm, observed_mask, coordinates, n_wall, wall_bounds_m,
    ground_distances_m, wall_depth_m, units=daily_units, valid_mask=daily_valid,
)
for seed in TRAINING_SEEDS:
    result = run_experiment(lambda: build_variant("E"), data, TrainingSettings(seed=seed),
                            device=device)
    print(seed, result.best_epoch, result.test.wall.rmse_mm, result.test.ground.mae_mm)
```

Omit `units` and `valid_mask` for variant A. `result.model` holds the checkpoint with the lowest validation MSE. Target dates with no measurements remain in their partitions. Training and validation MSE use only dates with measured targets, and batches without measured training targets make no optimizer update. RMSE and MAE are computed over measured nodes on each target date, then averaged over dates for all nodes, wall nodes and ground nodes separately. Each group's `scored_dates` and `observed_targets` report its scoring coverage; a group without measurements has NaN errors. Training and validation must each contain at least one measured target.

## Deployment timing

Supply an importable function `prepare(variant, day)` that loads the selected prediction state, geometry, one normalized window and the encoder, and returns a `table7.deployment.DeploymentCase`. Its zero-argument `encode` callable reads the origin-day log features and returns `(units, valid_mask)`; set it to `None` for A. Load models in `prepare` and perform the timed encoding inside `encode`. Place the prediction model, window, coordinates, physical matrix and per-node offset and scale tensors on the same device.

```shell
python -B -m table7.deployment site_inputs:prepare E DAY1 DAY2 DAY3 DAY4 DAY5
```

Use five distinct daily log identifiers from the local data provider. The command launches three fresh processes per log. It prints median encoding time, prediction time after encoding and total time from process launch to the first forecast, in seconds. CUDA runs also report the maximum peak GPU memory allocated by PyTorch across the 15 launches, in GiB.

## License

The prediction and experiment code is distributed under the MIT License in `LICENSE`. Encoder checkpoints and tokenizers are supplied separately under their respective licenses.
