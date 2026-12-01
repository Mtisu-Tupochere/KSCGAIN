# KSCGAIN

Code for the paper **"Soft Medoid-Affinity Conditioning for Generative Adversarial Imputation of Tabular Data"**.

KSCGAIN extends GAIN with a structural prior. Each sample receives a vector of soft affinities to K-Medoids anchors, computed from its observed values with a missingness-aware partial distance or a mean-filled proxy (chosen on validation). The affinities are given to the generator and the discriminator as extra inputs, and two losses are added to the generator: a cluster-consistency loss and a cosine alignment loss on the observed features.

## Installation

```bash
git clone https://github.com/<your-username>/KSCGAIN.git
cd KSCGAIN
pip install -r requirements.txt
```

Python 3.10 or newer. A GPU is not required.

## Data

Place the datasets in `data/`.

## Experimental protocol

All settings are defined at the top of `kscgain_final.py`.

- **Split.** Each dataset is split once (seed 0) into disjoint training, validation and test rows (80/10/10).
- **Scaling.** Min-max scaling uses the observed training entries only.
- **Masks.** One mask per dataset, mechanism (MCAR, MAR, MNAR) and missing rate (0.2, 0.4, 0.6, 0.8), shared by all methods and seeds.
- **Validation.** 20% of the observed validation entries are hidden before the prior is built. Hyperparameters, the per-condition weight β and the checkpoint (evaluated every 100 iterations) are selected only by the RMSE on these hidden entries.
- **Test.** The ground truth of the test entries is used only to compute the reported RMSE. It is never used for training, tuning or model selection.
- **Seeds.** Tuning uses seeds 100 and 101. All reported results use five different seeds (0–4).
- **Tuning.** K ∈ {4, 8, 12, 16}, τ ∈ {0.05, 0.1, 0.25, 0.5, 1}, θ ∈ {0, 0.1, 0.5, 1, 5} and the distance are tuned once per dataset at MCAR, MR = 0.4. β ∈ {0.5, 1, 2, 5, 10} is selected for every condition.
- **GAIN settings.** Batch size 128, 10,000 iterations, hint rate 0.9, reconstruction weight λ = 10, Adam.
- **K-Medoids.** Deterministic PAM BUILD initialisation, fitted on at most 10,000 training rows.

## Reproducing the results

All scripts must be run from this folder. They write to `kscgain_final_out/` and can be resumed: every finished run is appended to `results/<data>_units.jsonl`, and finished runs are skipped on restart.

**Main pipeline** (tuning, MCAR/MAR/MNAR results, component and conditioning ablations):

```bash
# all stages for one dataset
python kscgain_final.py run --data credit

# selected stages only (tune, main, abl_bt, abl_var)
python kscgain_final.py run --data credit --stages tune,main

# merge all logs into kscgain_final_out/kscgain_final_results.csv
python kscgain_final.py report

# quick pipeline test 
python kscgain_final.py run --data airquality --smoke
```

Valid dataset names are `letter`, `credit`, `wine`, `airquality`, `news`, `stock` and `lendingclub`. The tuned hyperparameters are written to `results/<data>_tuned.json`, and the masks with the split and scaling to `masks/`.

**Additional analyses** (run after the main pipeline, which they reuse):

| Script | Paper |
|---|---|
| `rebuild_conditioning_table.py --data <names>` | Structural-conditioning comparison (no prior, shuffled, mean proxy, partial distance) |
| `exp3a.py --data credit stock lendingclub --mrs 0.8` | Ablation at MR = 0.8 with the shuffled-affinity control and paired *t*-tests |
| `prior_diagnostics.py --data airquality stock credit lendingclub --summary` | Reliability of the prior (skill score *S*), mask dependence (*R*<sub>mask</sub>), partition agreement and co-observation statistics (Section 4.4.3, Appendix D) |
| `cluster_stability.py --data <names>` | Cluster stability of K-Means, FCM and K-Medoids under both distances (Appendix D) |
| `plot_mar_mnar.py` | MAR and MNAR figure |

Every script accepts `--data-dir` and `--out` if your folders differ from the defaults.

## Citation

If you use this code, please cite the paper:
Citation will be shown here


## License

MIT. See [`LICENSE`](LICENSE).
