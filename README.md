# Multi-Modal Medical Data Analysis (MMMDA): reproducibility archive

High Activity-Recognition Accuracy Can Conceal Sensor Mispairing: A Multimodal Wearable Audit

## Run

Python 3.12.14 was used. Create an isolated environment and run:

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_experiment.py
python scripts/make_outputs.py
```

Run from this archive root. The raw source data are supplied, so the study does not need a network service. Results are written to results/, figures to figures/, and generated LaTeX tables to manuscript/. Existing result files are replaced. No access to private patient records, private incident reports, online models, or user accounts is needed.

For MHEALTH, the supplied features.npz cache avoids raw parsing. The original raw archive is stored in eight parts in this repository. To restore and verify it offline, run this command from the repository root with Python 3.12:

```bash
python scripts/restore_data.py
```

To regenerate the features from the restored archive, remove data/features.npz before running the experiment. The raw data and derived participant/start-index provenance are included.

## Evidence and scope

The results directory includes machine-readable outcome tables and the study-specific prediction or ranking files described in the paper. Fixed seeds and complete parameters are in the scripts. The protocol was written locally before the primary runs, not externally preregistered. The named manuscript is intentionally excluded from this artifact. The manuscript source is supplied separately.

O. Banos, R. Garcia, and A. Saez (2014), MHEALTH, UCI Machine Learning Repository, https://doi.org/10.24432/C5TW22. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ . Derived features and synthetic donor assignments are analysis transformations; original raw archive is retained.

AI assistance with design, implementation, analysis, and drafting is disclosed in the manuscript. No human verification, ethics approval, clinical readiness, operational incident performance, or new architecture is asserted by this archive.
