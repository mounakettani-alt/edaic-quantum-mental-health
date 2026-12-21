#!/usr/bin/env bash
# Download the open DASS-42 data (Open-Source Psychometrics Project) and check its SHA-256.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p data/dass
curl -fL -o data/dass/dass.zip https://openpsychometrics.org/_rawdata/DASS_data_21.02.19.zip
python - <<'PY'
import hashlib, zipfile, os
h = hashlib.sha256(open("data/dass/dass.zip", "rb").read()).hexdigest()
assert h == "38d1707cf1f9effec45c41f61c4fdc0ab245021da635a57a7f0e69edd965f3f5", f"unexpected archive hash {h}"
z = zipfile.ZipFile("data/dass/dass.zip")
for n in z.namelist():
    b = os.path.basename(n)
    if b in ("data.csv", "codebook.txt"): open(f"data/dass/{b}", "wb").write(z.read(n))
h = hashlib.sha256(open("data/dass/data.csv", "rb").read()).hexdigest()
assert h == "f1fa8d6508499e9e0ac32efaf08a4e5540729f9529734a3c5e804f6aec1a2d47", f"unexpected data.csv hash {h}"
print("DASS-42 data verified: data/dass/data.csv")
PY
