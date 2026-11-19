# Vendored external baselines

Both are MIT-licensed; licences are kept next to the code. Only compatibility
patches were applied -- no model, loss or training logic was changed.

## Trajectron++  (StanfordASL/Trajectron-plus-plus @ 1031c7bd1a444273af378c1ec1dcca907ba59830)
Directory `trajectron/` copied to `trajectron_pp/` (tests, visualisation and the online
demo removed). Patches for Python >= 3.10 / NumPy >= 1.24:
- `environment/data_structures.py`: `collections.Sequence` moved to `collections.abc` (removed in Python 3.10).
- `environment/scene_graph.py`: `np.float` -> `float` (2 places; alias removed in NumPy 1.24).
- `environment/node.py`: top-level `ncls` import made lazy (only used by MultiNode, never by single-agent scenes).
- `environment/node.py`: (same change, import moved here)

## HEAT  (Xiaoyu006/MATP-with-HEAT @ 1c206c6280d053fc63c31f5e6966bf5d043420c3)
Files `heat.py`, `it_base_model.py`, `it_heat_g_model.py`, `TDE_Loss.py` copied unchanged except:
- `it_heat_g_model.py`: removed unused imports (`os.path`, `torch.nn.functional`,
  `torch_geometric.data.Data/DataLoader`, `torch_geometric.nn.GATConv`) and made the two
  local imports package-relative. torch_geometric is therefore not required; batching of
  scene graphs into one disjoint graph is done by our adapter (`tsi/external/heat_adapter.py`).

### Architecture used: HEAT-IR without the map branch
The repository's map-free `IT_Heat_Net` does not run with the published hyperparameters
(`it_all_train.py`): its decoder LSTM is built for `encoder_size` = 64 inputs but receives
the `heat_out_channels` = 128-dimensional interaction encoding. The repository's full model,
`IT_HeatIR_Net` (HEAT-IR), decodes the concatenation [history encoding, interaction encoding,
map vector]. Our datasets have no HD maps, so we use HEAT-IR with the map vector removed:
the decoder takes [history encoding, interaction encoding] (64 + 128). This is implemented
as a subclass in `heat_adapter.py`; the vendored files are not modified.
