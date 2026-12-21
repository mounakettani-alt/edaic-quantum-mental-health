# Data (not redistributed)

* **E-DAIC** (licensed, USC ICT EULA): request access, then place `detailed_lables.csv` (and optionally
  `Detailed_PHQ8_Labels.csv`, `train_split.csv`, `dev_split.csv`, `metadata_mapped.csv`) in this folder.
  See the main README, section 1.
* **DASS-42** (open, Open-Source Psychometrics Project): run `scripts/download_dass42.sh`. It downloads the archive and
  checks the SHA-256 of the archive and of `data.csv`.
* No data file is distributed. `src/dass_data.py` writes `dass/subsample_ids.csv` and `dass/subsample_ids_balanced.csv`
  (the 400 respondents of the primary and of the joint-severity-balanced DASS-42 samples) locally and checks them
  against the SHA-256 fingerprints of the paper's samples; it prints "identical to the paper's sample".
