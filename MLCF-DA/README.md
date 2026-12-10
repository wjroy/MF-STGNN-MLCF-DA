# MLCF-DA deformation assessment

MLCF-DA computes node and profile grades for one forecast target day (Eqs. (19)–(28)). Start with your own forecast samples or generate them from seven daily observations using a trained MF-STGNN.

Run the examples from the directory containing this README. Install NumPy with `python -m pip install -r requirements.txt`. Assessment from existing forecast samples uses NumPy alone. Forecast generation also uses the separate MF-STGNN package and PyTorch.

## Common grading inputs

Use the same order for every node-indexed input, with wall nodes first and ground nodes second. `N` is the total number of nodes and `K` is the number of grades.

| Input | Shape and meaning |
| --- | --- |
| `n_wall` | Integer number of wall nodes, with `0 < n_wall < N`. |
| `wall_boundaries_mm`, `ground_boundaries_mm` | Arrays of shape `[K+1]` in mm, with `K >= 2`. Each array contains finite, strictly increasing grade boundaries for its response group. |
| `grade_matrix` | Integer array `[K, K]`. Rows denote wall grades and columns denote ground grades, both ordered from 1 to `K`. Each cell contains its profile grade in `1..K`, and every profile grade must appear. |
| `seed` | Nonnegative integer for reproducible sampling. |
| `q`, `q2` | Positive integer cloud-drop counts. The defaults are 3,000 drops per node and 5,000 pairs per profile. |
| `alpha_he` | Nonnegative, dimensionless standard-cloud hyper-entropy coefficient. The default is 0.10. |

## Assessment from forecast samples

Supply `samples_mm` as a finite array `[M, N]` of cumulative displacement predictions for the same target day, expressed in mm. `M` is the number of forecast replicas and must be at least two. Use the same displacement sign convention for the forecasts and grade boundaries. The case study uses `M = 300`.

```python
from mlcf_da import assess_nodes, assess_profile, weight_nodes

nodes = assess_nodes(
    samples_mm, n_wall=n_wall, wall_boundaries_mm=wall_boundaries_mm,
    ground_boundaries_mm=ground_boundaries_mm, seed=seed,
)
weights = weight_nodes(nodes, n_wall=n_wall)
profile = assess_profile(nodes, weights, grade_matrix=grade_matrix, seed=seed)
node_memberships = nodes.memberships
profile_memberships = profile.memberships
dominant_grade = profile.dominant_grade
```

## Assessment with the MF-STGNN forecaster

Place the `MLCF-DA` and `MF-STGNN` directories side by side. From `MLCF-DA`, install the prediction dependencies with `python -m pip install -r ../MF-STGNN/requirements.txt`. The example adds the prediction directory to the Python import path. For embedding preparation from construction logs, see the [MF-STGNN instructions](../MF-STGNN/README.md#inference-from-construction-logs).

Supply the common grading inputs together with the following prediction inputs. The physical matrix is exported after training by evaluating Eq. (6) for the monitoring geometry with the physical parameters of the selected checkpoint. Supply the matrix with that checkpoint and use the same node order. MF-STGNN applies the matrix scaling in Eq. (7). All perturbation replicas share the physical matrix and origin-day embeddings.

| Input | Shape and meaning |
| --- | --- |
| `checkpoint` | Mapping containing `horizon_days=1` and the inference model's `state_dict`. |
| `training_displacements_mm` | Complete, finite daily training displacements `[T, N]` in mm, oldest first, with `T >= 2`. If the fitted scales are available, pass `scales_mm [N]` directly to `assess_forecast`. |
| `history_mm` | Cumulative displacements `[7, N]` in mm for the seven consecutive days ending at the forecast origin, oldest first. |
| `train_mean_mm`, `train_std_mm` | Finite per-node means and standard deviations used to train the predictor. Each has shape `[N]` and units of mm. All standard deviations must be positive. |
| `coordinates` | Normalized coordinates `[N, 2]` for the same monitoring profile. Use `mf_stgnn.normalize_coordinates()` on the node positions if needed. |
| `physical_matrix` | Finite, signed, symmetric floating-point matrix `[N, N]` before scaling. Its wall–wall and ground–ground blocks are zero. |
| `semantic_nodes`, `valid_mask` | Frozen embeddings `[5, 1152]` for the last observation day and a boolean mask `[5]`, where `True` marks an available unit. Follow the order in Table 1 (excavation depth, earthwork volume, support activity, weather and rainfall, and temperature). |
| `replicas`, `batch_size` | Number of perturbed windows (at least two) and positive inference batch size. The defaults are 300 and 32. |

```python
from pathlib import Path
import sys

sys.path.insert(0, str(Path("../MF-STGNN").resolve()))
from mf_stgnn import MFSTGNN
from mlcf_da import assess_forecast, estimate_perturbation_scales

model = MFSTGNN(horizon_days=1)
model.load_forecast_checkpoint(checkpoint)
model.eval()

scales_mm = estimate_perturbation_scales(training_displacements_mm)
result = assess_forecast(
    model, history_mm, scales_mm, train_mean_mm=train_mean_mm, train_std_mm=train_std_mm,
    coordinates=coordinates, n_wall=n_wall, physical_matrix=physical_matrix,
    semantic_nodes=semantic_nodes, valid_mask=valid_mask, wall_boundaries_mm=wall_boundaries_mm,
    ground_boundaries_mm=ground_boundaries_mm, grade_matrix=grade_matrix, seed=seed,
)
samples_mm = result.samples_mm
node_memberships = result.nodes.memberships
profile_memberships = result.profile.memberships
dominant_grade = result.profile.dominant_grade
```

`estimate_perturbation_scales` subtracts a seven-day running median from each node's daily displacement increments and returns 1.4826 times the median absolute deviation of the residuals. For a comparison across periods, call the same function separately on the training and test series. Use the training-period scales throughout baseline forecasting (Sections 2.3.1 and 3.3.1).

`perturb_history(history_mm, scales_mm, seed=seed)` can generate the `[M, 7, N]` input replicas separately. Each replica keeps the first observation fixed and perturbs the six subsequent increments. `assess_forecast()` applies the training normalization for inference and returns the predicted cumulative displacements as `samples_mm [M, N]` in mm, alongside `nodes`, `weights`, and `profile`.

## Assessment outputs

| Object | Fields |
| --- | --- |
| `nodes` | `event_clouds [N, 3]` stores `(Ex, En, He)` in mm. `wall_standard` and `ground_standard` each contain `parameters [K, 3]` in mm and dimensionless `severity [K]`. `certainties` and normalized `memberships` each have shape `[N, K]`. |
| `weights` | `wall` and `ground` each contain `node_weights [group nodes]`, which sum to one within the group. They also retain the grade distributions and weights, weighted severity, membership entropy, and information intensity. |
| `profile` | `wall_cloud` and `ground_cloud` each contain three aggregated cloud parameters in mm. `cell_certainties [K, K]` follows the grade matrix. `grade_certainties [K]` contains the within-grade means, and `memberships [K]` contains their normalized values. `dominant_grade` is the integer grade with the largest membership, using the lower grade in an exact tie. |

Certainties, memberships, and weights are dimensionless. Memberships are ordered from grade 1 to `K` and sum to one for each node or profile.

## License

The source code and documentation in this package are licensed under the [MIT License](LICENSE). Third-party dependencies retain their respective licenses.
