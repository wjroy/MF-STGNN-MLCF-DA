# MF-STGNN

`mf_stgnn.model.MFSTGNN` forecasts wall deflection and ground settlement 1, 3, 5, or 8 days ahead. The model comprises a trend-decomposition temporal encoder (`tdt.py`), spatial–physical graph convolution (`sp_gcn.py`), and construction-semantic attention with a gated prediction head (`cs_gat.py`).

This package provides inference. Supply the prediction weights and the matching physical matrix for the trained model and monitoring profile.

Run the examples from this directory. Choose the dependencies for your input:

| Input | Dependencies | Install |
| --- | --- | --- |
| Precomputed construction embeddings | PyTorch ≥1.10.1 | `python -m pip install -r requirements.txt` |
| Daily construction logs | PyTorch ≥2.5.1 and Transformers 4.51.0 | `python -m pip install -r requirements-gemma.txt` |

For prediction from precomputed embeddings with PyTorch 1.10.1, use Python 3.9 and run `python -m pip install "torch==1.10.1" -r requirements.txt`. For GPU inference, use a CUDA-enabled PyTorch build.

## Forecast horizons

Select `horizon_days` from `1, 3, 5, 8` and load the checkpoint trained for that lead time. The input comprises seven consecutive daily observations and the five construction units from the last observed day. The model directly predicts one target day, `t + horizon_days`, where `t` is the last observed day. Each output has shape `[B, N, 1]`.

For retrospective forecasts, supply the full series of consecutive daily displacements in mm and a boolean measurement mask, both shaped `[days, N]`. `prepare_forecast_data` pairs each history with its target day, then splits the ordered targets into training, validation and test sets in a 5:2:3 ratio. The cumulative split positions are rounded down. A validation or test window may use earlier observations across the partition boundary.

```python
from mf_stgnn import ForecastConfig, prepare_forecast_data

data = prepare_forecast_data(displacements_mm, observed_mask,
                             config=ForecastConfig(horizon_days=horizon_days))
split = data.test
history = (split.history_mm - data.train_mean_mm[None, :, None]) / data.train_std_mm[None, :, None]
origin_rows = split.origin_rows.tolist()
target_mm, target_mask = split.target_mm, split.observed_mask
```

Each history uses only measurements available by its forecast origin. A gap bounded by two known readings at the same node is interpolated linearly in days. A gap extending to the origin takes the latest observed value. Each node needs an observation at or before the first day to be filled. Targets stay in mm with unobserved values marked as NaN. All target dates remain in their partition; compute errors only where `target_mask` is true.

The per-node mean and population standard deviation use measured values from the start of the record through the final training target, counting each reading once. Constant training series use a scale of one. Use the same training statistics for all partitions. For a live forecast, normalize the latest seven daily displacements with the statistics supplied with the checkpoint.

`origin_rows` and `split.target_rows` index the full daily series. Match each origin to the same date in `records` or the embedding sequence. Supply `checkpoint` as a mapping with `horizon_days` and the inference model's `state_dict`. Pair it with the trained physical matrix, node order and profile for that horizon.

## Inputs

Use the same node order throughout, with the wall segments first and the ground monitoring points second. `B` is the batch size, `N` the number of monitoring nodes, and `N = W + G` for `W` wall segments and `G` ground points. Geometry is shared within a batch.

| Argument | Shape | Meaning |
|---|---|---|
| `history` | `[B, N, 7]` | Seven consecutive daily cumulative displacements, oldest first, in the normalization used for training. The measured displacements are in mm. |
| `coordinates` | `[N, 2]` | Normalized coordinates for the spatial Gaussian. Apply `normalize_coordinates()` once to all wall and ground positions in the profile. Each nonconstant axis is scaled to [0, 1]. |
| `n_wall` | Integer | Number of wall nodes `W`, with `0 < W < N`. |
| `physical_matrix` | `[N, N]` | Signed, symmetric wall–ground weights before scaling. Within-domain blocks are zero. Entry `[i, j]` weights the message from node `j` to node `i`. |
| `semantic_nodes` | `[B, 5, 1152]` | Frozen embeddings for the final input day, ordered by excavation depth, earthwork volume, support activity, weather and rainfall, and temperature. |
| `valid_mask` | `[B, 5]` | Boolean mask. `True` marks an available semantic unit. |

Pass floating-point tensors on the model device and use the model dtype for the history and geometry. For token-level inputs, `pool_semantic_units(token_states, token_mask)` takes `[B, 5, tokens, 1152]` final hidden states and a `[B, 5, tokens]` boolean mask and returns `semantic_nodes, valid_mask`.

Use `build_fixed_reference_matrix(wall_bounds_m, ground_distances_m, wall_depth_m=H, theta_a=theta_a, theta_b=theta_b)` with the selected checkpoint's kernel parameters. Supply the upper and lower segment depths `[W, 2]`, the ground distances from the wall `[G]`, and the full wall depth `H` in metres.

## Inference from construction logs

Set `gemma_model_path` to a local directory containing the safetensors checkpoint, configuration, and tokenizer for Google Gemma 3 1B-IT. The encoder loads these files offline and runs in evaluation mode with frozen weights. [Model files](https://huggingface.co/google/gemma-3-1b-it)

Pass `records` as a sequence of date-aligned daily mappings in chronological order. Fill in missing weather and rainfall fields with observations for the same date before calling `forward_from_logs`. Use all the records through the latest forecast origin so each unit's trend can use the current record and its previous six records. `origin_rows` gives the zero-based row of the final input day for each of the `B` displacement windows, in batch order.

| Record key | Value |
|---|---|
| `depth`, `depth_change` | Excavation depth (m). Daily advance is calculated from consecutive depths; `depth_change` supplies the first record's advance. |
| `earthwork_total`, `earthwork_daily` | Cumulative earthwork and daily change (m³). |
| `support` | Normalized support-action description or support type, retained in Value. Installation uses the relative level “Support installation is in progress.” Use `none` or `no support installation` for a day without support work. |
| `weather`, `rain_amount` | One of the ten weather categories in Supplementary Note S1, and daily rainfall (mm). |
| `temp` | Daily mean air temperature (°C). |

Template defaults follow Supplementary Note S1: depth cutoffs 3, 6, 9 and 12 m; cumulative earthwork cutoffs 80,000, 160,000, 240,000 and 320,000 m³; temperature cutoffs 17.9, 24.7, 27.6 and 28.7 °C. Use `level_reference = default_level_reference()` from `mf_stgnn`, or supply the explicit reference used for the prediction weights.

Missing fields (`None`, `"unknown"` or absent keys), negative non-temperature quantities, unrecognized weather categories, and undefined decreasing depth trends make the affected semantic unit unavailable. Its embedding mask is false. Valid cumulative values remain usable for subsequent trends; missing daily volumes are not replaced with zero. Numeric values must be finite. Trends use the current and preceding six records; the first six records report insufficient history.

```python
import torch
from mf_stgnn import FrozenGemma3Encoder, MFSTGNN, default_level_reference

level_reference = default_level_reference()
encoder = FrozenGemma3Encoder(gemma_model_path, device=history.device)
model = MFSTGNN(horizon_days=horizon_days).to(device=history.device, dtype=history.dtype)
model.load_forecast_checkpoint(checkpoint)
model.eval()
with torch.inference_mode():
    forecast = model.forward_from_logs(
        history, coordinates, n_wall, physical_matrix,
        records=records, origin_rows=origin_rows,
        level_reference=level_reference, encoder=encoder,
    )
```

`build_construction_templates` renders five four-field units per day. `encoder.encode` accepts these units in Table 1 order, using `None` for an unavailable unit. It right-pads each complete unit to 128 tokens and raises an error if any unit exceeds that limit. It returns float16 embeddings and a boolean unit mask on CPU. Reuse those tensors with the inference entry below when forecasting repeatedly for the same origin day.

## Inference from embeddings

Run from this directory or add it to the Python import path. Supply the input tensors, inference checkpoint, and matching physical matrix for the selected horizon.

```python
import torch
from mf_stgnn import MFSTGNN

model = MFSTGNN(horizon_days=horizon_days).to(device=history.device, dtype=history.dtype)
model.load_forecast_checkpoint(checkpoint)
model.eval()
with torch.inference_mode():
    forecast = model(history, coordinates, n_wall, physical_matrix, semantic_nodes, valid_mask)
```

`forecast` has shape `[B, N, 1]`. Apply the inverse training normalization to express displacement in mm. Pass `return_aux=True` to also obtain per-node semantic attention `[B, N, 5]`, the fusion gate `[B, N, 16]`, and the enhanced spatial–physical states `[B, N, 16]`.

## License

The source code and documentation in this package are licensed under the [MIT License](LICENSE).

## Third-party components

The prediction code uses PyTorch. The optional construction-log encoder uses Hugging Face Transformers and a separately supplied Google Gemma 3 model. [PyTorch license](https://github.com/pytorch/pytorch/blob/v2.5.1/LICENSE) · [Transformers license](https://github.com/huggingface/transformers/blob/v4.51.0/LICENSE) · [Gemma terms](https://gemma.ai/resources/terms/)
