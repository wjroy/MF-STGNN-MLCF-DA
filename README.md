# MF-STGNN and MLCF-DA

The multimodal fusion spatiotemporal graph neural network (MF-STGNN) forecasts retaining wall deflection and ground settlement from monitoring histories and daily construction logs. Multilevel cloud-model fusion for deformation assessment (MLCF-DA) uses these forecasts to assess deformation severity at individual monitoring nodes and across an excavation profile.

## Repository structure

Run each module’s examples from the directory containing its README. The linked READMEs specify the input shapes, units and Python calls.

| Module | Method |
| --- | --- |
| [MF-STGNN](MF-STGNN/README.md) | TDT decomposes each node’s displacement history into a trend and residual frequency bands. SP-GCN propagates these features along within-domain spatial edges and mechanics-informed wall–ground edges. CS-GAT lets each monitoring node attend to five construction-semantic virtual nodes before gated fusion produces the deformation forecast. |
| [Comparison of construction-log encoding and fusion strategies](Construction-Log%20Encoding%20and%20Fusion%20Experiments%20%28Table%207%29/README.md) | Eight variants share the same forecasting backbone. They compare structured features with frozen text embeddings, direct concatenation with virtual-node attention, and alternative text encoders in terms of forecast accuracy and deployment time. |
| [MLCF-DA](MLCF-DA/README.md) | Forecast samples define a deformation cloud for each node. Matching these clouds to standard grade clouds yields node-level memberships. Nodes are weighted by deformation severity and grade-assignment clarity within each response group, and two-dimensional cloud matching combines wall deflection and ground settlement into a profile grade. |

## Installation

Run the installation commands from the **repository root**.

For forecasting and encoder comparisons with structured features or precomputed embeddings, install PyTorch 1.10.1 or later.

```bash
python -m pip install -r MF-STGNN/requirements.txt
```

To encode raw construction logs, install PyTorch 2.5.1 or later and Transformers 4.51.0 using the command below. Supply the pretrained text encoder and tokenizer in a local directory.

```bash
python -m pip install -r MF-STGNN/requirements-gemma.txt
```

MLCF-DA requires only NumPy when working with existing forecast samples. To generate samples with MF-STGNN, also install the prediction dependencies above.

```bash
python -m pip install -r MLCF-DA/requirements.txt
```

Supply your own monitoring data and site geometry. For inference, use the prediction weights and training normalization statistics for the selected forecast horizon.
