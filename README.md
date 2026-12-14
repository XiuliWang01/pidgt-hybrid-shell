# PI-DGT / UA-SFP: progressive collapse of steel-aluminum hybrid single-layer reticulated shells

Code accompanying the manuscript

> P. Wang, X. Wang. *Progressive Collapse of Steel-Aluminum Hybrid Single-Layer
> Reticulated Shells with Coupled Joint Degradation Using Physics-Informed Graph
> Learning.* Buildings, 2026 (under review).

The repository implements

1. the **bidirectional joint-member coupling model** (Equations (2)-(5)): a
   damage-scaled three-parameter power model for semi-rigid joints, a
   Park-Ang type damage index with a member-to-joint force transfer term, end
   fixity factors and Eurocode 9 / EN 1993-1-1 member checks;
2. a **staged alternate-path analysis** of Kiewitt-8, Schwedler and Lamella
   domes with hybrid layouts S-A1, S-A2 and S-A3, used to generate the staged
   collapse datasets (Section 4.1), and an **OpenSeesPy** nonlinear dynamic
   member-removal model;
3. the **damage-gated heterogeneous graph transformer PI-DGT** (Equations
   (7)-(12)) with the equilibrium and energy residuals of Equations (13)-(15);
4. the **uncertainty-aware sequential failure propagation UA-SFP** (Equations
   (16)-(18)) with deep-ensemble uncertainty and proximity-weighted FE
   correction;
5. scripts for the accuracy comparison, collapse path identification,
   ablation, coupling-assumption (M1-M5) and layout/parameter studies.

## Repository layout

```
hybridshell/
  geometry.py         Kiewitt-8, Schwedler and Lamella domes; removal scenarios
  sections.py         H-section and CHS properties; 6061-T6 and Q355 materials
  structure.py        hybrid layouts, joint classification, loads (1.2D + 0.5L)
  joint.py            Eq. (2) power model, Eq. (3) damage index, Eq. (4) fixity, curve fitting
  member.py           Eq. (5) buckling reduction and interaction check
  frame.py            second-order 3D frame solver with condensed semi-rigid end springs
  collapse.py         staged alternate-path analysis, Eq. (6), robustness index Eq. (18)
  opensees_model.py   OpenSeesPy corotational fiber model with element deletion
  graph.py            heterogeneous stage graph, Eq. (1); shortest-path damage features
  model.py            PI-DGT, Eqs. (7)-(12)
  losses.py           data, equilibrium (13), energy (14) and weighted failure (15) losses
  training.py         training loop, inference and accuracy metrics
  uasfp.py            UA-SFP rollout, Eqs. (16)-(17)
  metrics.py          F1, AUC, Kendall tau, top-k hit, criticality
  studies.py          coupling-assumption and layout studies
scripts/
  generate_dataset.py     staged collapse data for all models and scenarios
  train.py                PI-DGT training (one network per seed), test and OOD metrics
  run_uasfp.py            collapse path identification against the reference analysis
  coupling_study.py       M1-M5 comparison and lambda_c sensitivity (Table 5)
  parametric_study.py     layouts, joint stiffness and rise-to-span ratio (Table 6)
  run_opensees_scenario.py  nonlinear dynamic removal analysis of one scenario
  calibrate_joint.py      fit of Eq. (2) to a measured moment-rotation curve
  run_ablation.sh         ablation study
  run_all.sh              complete pipeline
configs/
  default.yaml        full setting (108 K8 models, 24 scenarios each, OOD sets)
  quick.yaml          reduced setting for a short CPU run
tests/                unit tests
```

## Installation

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests
```

Python 3.10 or newer is required. A CUDA build of PyTorch can be installed
for GPU training; all scripts also run on a CPU.

## Usage

### Short end-to-end run

```
python scripts/generate_dataset.py --config configs/quick.yaml --out data/quick --workers 4
python scripts/train.py            --config configs/quick.yaml --data data/quick --out runs/quick
python scripts/run_uasfp.py        --config configs/quick.yaml --data data/quick --runs runs/quick
python scripts/coupling_study.py   --span 40 --rings 8 --per-type 4 --out results/quick/coupling_study.json
```

### Full setting

```
bash scripts/run_all.sh          # data, training, UA-SFP, Tables 5 and 6
bash scripts/run_ablation.sh     # ablation study
```

The full configuration contains 108 Kiewitt-8 models (spans 40, 50 and 60 m;
rise-to-span ratios 1/4 to 1/7; layouts S-A1 to S-A3; joint stiffness 0.6,
1.0 and 1.4 k0), 24 removal scenarios per model (8 rib, 8 diagonal and 8
hoop members of one sector) split by structural model into training,
validation and test sets, and three out-of-distribution sets (50 m Schwedler
and Lamella domes, 80 m Kiewitt-8 dome).

### Individual analyses

```
# one removal scenario under the five coupling assumptions
python scripts/coupling_study.py --span 50 --rings 10 --layout S-A1 --member 1234

# nonlinear dynamic removal analysis in OpenSeesPy
python scripts/run_opensees_scenario.py --span 50 --rings 10 --layout S-A1 --member 1234

# joint calibration
python scripts/calibrate_joint.py data/calibration/gusset_joint.csv --plot fit.png
```

Any configuration entry can be overridden from the command line, e.g.
`--set analysis.lambda_c=0.2 model.global_attention=false`.

## Outputs

| Script | Output |
| --- | --- |
| `generate_dataset.py` | `scenarios/*.npz` (one file per scenario with all stage snapshots), `manifest.json`, `summary.csv` |
| `train.py` | `seed_*.pt` checkpoints and `metrics.json` (NRMSE of u, R2 of f, MAE of D, F1, AUC, parameters, inference time; test and OOD sets) |
| `run_uasfp.py` | mode accuracy, Kendall tau of the failure order, top-10 hit rate, FE stage calls and speed-up for the triggers `none`, `uasfp`, `variance` and `random`, plus the stiffness-based importance index |
| `coupling_study.py` | RI, maximum DAF, failed members, first failure and collapse mode under M1-M5, interaction ratio, lambda_c sensitivity |
| `parametric_study.py` | coupled and uncoupled RI of the most critical scenario, DAF, mode, steel/aluminum mass and ultimate load factor for each layout and parameter set |

## Implementation notes

* **Coupling assumptions.** `analysis.coupling` selects `rigid` (M1), `none`
  (M2, semi-rigid without degradation), `j2m` (M3, joint-to-member only,
  lambda_c = 0), `m2j` (M4, member-to-joint only, fixity frozen at its initial
  values) and `bi` (M5, bidirectional).
* **Joint damage.** Equation (3) is evaluated incrementally: the Park-Ang part
  is non-decreasing because the peak rotation and the hysteretic energy are
  cumulative, and the coupling part adds lambda_c |N_e| / N_u,e to both end
  joints of every member that fails. A joint with D = 1 keeps its
  translational connection and loses its moment resistance.
* **Staged analysis.** `collapse.py` solves each stage with a second-order 3D
  frame model whose strong-axis member-end rotations are connected to the
  joints by springs following the secant of Equation (2). The peak state of a
  stage is obtained under P + (1 - Omega) R_r, where R_r are the end forces
  released by the members lost in the previous stage (Equation (6) with
  psi = 1; Omega = 2 gives the instantaneous-removal peak of a linear system).
  Loss of stability of the stage solution is treated as local snap-through of
  the joints that dominate the unstable mode. This solver is used for data
  generation because it is several orders of magnitude faster than an explicit
  dynamic analysis; `opensees_model.py` provides the corotational fiber-element
  model with element deletion for dynamic verification of selected scenarios.
* **Energy residual.** Equation (14) is applied between the input state of a
  stage and its peak state and normalized by the gravity work at the peak. The
  stored energy of the input state is precomputed with the labels.
* **Calibration.** The joint parameters and member sections in
  `configs/default.yaml` define the reference model of this repository.
  Parameters calibrated from other test data are obtained with
  `scripts/calibrate_joint.py` and entered in the `joints` block.
* **Reproducibility.** Splits are fixed by `dataset.seed`; every network is
  trained with its own seed, and UA-SFP uses the first `uasfp.ensemble`
  checkpoints of a run directory as one ensemble.

## Citation

```
@article{Wang2026HybridShell,
  author  = {Wang, Peng and Wang, Xiuli},
  title   = {Progressive Collapse of Steel-Aluminum Hybrid Single-Layer Reticulated Shells
             with Coupled Joint Degradation Using Physics-Informed Graph Learning},
  journal = {Buildings},
  year    = {2026}
}
```

## License

MIT License, see `LICENSE`.
