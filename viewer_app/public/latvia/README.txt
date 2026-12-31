Origin Datum — Latvia public-data reproducibility supplement
Captured 30 December 2026 UTC, source-clock DATETIME is unzoned.
Public source: LVĢMC Latvian Open Data Portal. CC0-1.0.
https://data.gov.lv/dati/dataset/hidrometeorologiskie-noverojumi

Original HTTP JSON responses:
stations.json — datastore_search?resource_id=93fd5e2c-20c4-496e-a920-ff29bda20383&limit=1000
parameters.json — datastore_search?resource_id=714ab60d-d93e-4403-b76d-2fb865d15d63&limit=100
HD073151.json, HD073904.json — datastore_search?resource_id=de5f06e9-6f44-497d-8ec2-72a2483608e8; filters STATION_ID=<filename stem>, ABBREVIATION=LIMEN; limit 48; sort DATETIME desc.
Endpoint base: https://data.gov.lv/dati/api/3/action/datastore_search
The four responses remain unmodified. A future API request may return a later rolling-window snapshot; use these preserved files to reproduce the reported numbers.
Run Python 3: python verify_latvia.py
This regenerates normalized.csv and results.json. No external dependencies or API keys.
Data quality checks enforce selected station and parameter, numeric finite values, dictionary range, 48 unique hourly timestamps and no gaps in this sample. Eight deliberately corrupted input cases (four per station) were rejected.
The first 24 hours supply a constant 24-hour persistence comparator using their last recorded value; the second 24 hours are scored. This is a retrospective computation from a previously retrieved series. It does not establish historical real-time availability, independent measurement accuracy, operational flood prediction, alert lead time or sensor calibration. Individual gauge datums may differ; do not compare absolute values between stations or interpret them as hazard thresholds.
Historical reference: Copernicus EMSR644 (January 2023) is separate from these December 2026 records. Historic 2023 gauge and receipt records not obtained.
