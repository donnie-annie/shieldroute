# Project Structure

ShieldRoute is organized around four parts:

| Area | Directories |
| --- | --- |
| Core implementation | `net_env/`, `policy_network/` |
| Experiment execution | `experiments/`, `configs/` |
| Reproducibility utilities | `tools/`, `canonical_eval.py` |
| Compact data and results | `data/`, `analysis/`, `model/` |

New source code should go into `net_env/`, `policy_network/`, or `tools/`.
New experiment launchers should go into `experiments/`.
Generated logs and large intermediate outputs should stay outside the submitted
source artifact.
