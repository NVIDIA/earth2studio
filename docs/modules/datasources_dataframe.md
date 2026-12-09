<!-- markdownlint-disable MD013 -->

# DataFrame Sources

`earth2studio.data`

Data sources that provide tabular data as DataFrames.

<!-- e2s-autosummary
currentmodule: earth2studio.data
template: datasource
output: generated/data/dataframe
-->
<!-- mkdocs-badges:filter region:global region:na region:eu region:as region:au region:af region:sa dataclass:analysis dataclass:reanalysis dataclass:observation dataclass:simulation product:wind product:precip product:temp product:atmos product:ocean product:land product:veg product:solar product:radar product:sat product:insitu mode=or order=fixed toggle=true labels=label hidden="product" -->
{% autosummary %}
earth2studio.data.DWDSynop
earth2studio.data.GHCNDaily
earth2studio.data.GHCNHourly
earth2studio.data.GOESGLM
earth2studio.data.IBTrACS
earth2studio.data.IEM_ASOS
earth2studio.data.ISD
earth2studio.data.JPSS_ATMS
earth2studio.data.JPSS_CRIS
earth2studio.data.MeteosatLI
earth2studio.data.MetOpAMSUA
earth2studio.data.MetOpAVHRR
earth2studio.data.MetOpIASI
earth2studio.data.MetOpMHS
earth2studio.data.NNJAObsConv
earth2studio.data.NNJAObsSat
earth2studio.data.NNJAObsSatwnd
earth2studio.data.NOAAGTSObsConv
earth2studio.data.NomadsGDASObsConv
earth2studio.data.RandomDataFrame
earth2studio.data.UFSObsConv
earth2studio.data.UFSObsSat
{% endautosummary %}

<!-- mkdocs-badges:end -->

## NOAA incoming GTS and NCEP compatibility

`NOAAGTSObsConv` reads anonymous, near-real-time conventional BUFR bulletins from
[NOAA's incoming GTS index](https://wis2node.globaldata.nws.noaa.gov/collections/gtsdata).
It supports `t` (K), `q` (kg/kg), `u` and `v` (m/s), and surface `pres` (Pa).
Install the `data` extra for ecCodes. Both synchronous calls and `await source.fetch(...)`
return Arrow-backed DataFrames, with the same field projection and `layout="long"`
or `layout="wide"` options as `NomadsGDASObsConv` and `NNJAObsConv`.

```python
from datetime import datetime, timedelta, timezone
from earth2studio.data import NOAAGTSObsConv

source = NOAAGTSObsConv(time_tolerance=timedelta(minutes=15))
time = datetime.now(timezone.utc) - timedelta(hours=1)
observations = source(time, ["t", "q", "u", "v", "pres"])
```

The long layout uses the exact 20-field NCEP conventional public schema, including
its Arrow types and metadata. This enables schema-compatible concatenation and
downstream field selection; it does not imply equivalent processing or coverage.

| Field or behavior | NOAA GTS interpretation and replacement limit |
| --- | --- |
| `time`, `lat`, `lon` | Observation/level coordinates; encoded sounding drift retained; longitude in [0, 360). |
| `report_time`, `report_lat`, `report_lon` | Decoded report-header coordinates. Selection uses `report_time`, retaining whole profiles. |
| `pres` | Level or station pressure. Aircraft pressure altitude can be converted using the standard atmosphere; geometric height alone is not converted. Never MSL pressure. |
| `elev`, `station_elev` | Encoded level height and station elevation, respectively. Surface rows use station elevation; sensor height is not exposed. Some encoded heights are geopotential metres. |
| `quality`, `pressure_quality`, `cycle_time` | Typed nulls. No NCEP QC/event stacks, pressure QC or assimilation cycle exists in this feed. Native BUFR QC is not translated. |
| `radius_curvature`, `geoid_undulation` | Typed nulls; GPSRO is unsupported. |
| `type`, `class`, `level_cat` | Compatibility crosswalks below, not actual NCEP processing assignments. Missing or ambiguous classifications remain null. |

The descriptor-qualified families are SYNOP (`ADPSFC`, mass/wind types 181/281),
marine (`SFCSHP`, 180/280), TEMP (`ADPUPA`, 120/220), aircraft (`AIRCFT`, null type),
and selected wind profilers (`PROFLR`, wind type 223 for equipment code 6;
other equipment retains a null type).
Aircraft templates do not reliably distinguish AMDAR, AIREP and ACARS, so assigning
one common NCEP type would be misleading. `level_cat` is 0 for surface and 1 for
encoded standard-pressure levels; other categories remain null.
Mass (`t`, `q`, `pres`) and wind (`u`, `v`) records remain separate in wide layout.
The scalar `pres` variable includes surface pressures at or above 50,000 Pa,
matching the NCEP adapter's surface-pressure selection; the pressure coordinate
can be present on any level.

Temperature is **sensible air temperature**, while NCEP PrepBUFR may contain virtual
temperature. Specific humidity is reported directly or derived from mixing ratio,
dewpoint, or relative humidity and pressure using liquid-water saturation.
Wind components can be derived from speed and meteorological direction. These
conversions do not reproduce NCEP bias corrections or assimilation QC. Consumers
that filter on NCEP quality codes must explicitly handle null quality and apply
their own QC; treating null as "good" is inappropriate.

The index timestamp is receipt time, not observation time. `receipt_tolerance`
expands the decoded observation search (default -3 h/+24 h), and `as_of` caps
receipts at a fixed UTC cutoff (default fetch start). Separate requested windows
are merged only if they overlap. Late observations outside the search bounds are
missed. The index has no snapshot pagination: overlapping pages reduce, but cannot
eliminate, gaps during live updates. `available(time)` checks for nearby indexed
receipts, not guaranteed decoded observations. Old index entries may outlive their
payloads; this is not a historical archive substitute for NNJA.

Supported BUFR templates are listed in the API docstring. TAC/CREX, unknown/local
templates, satellite observations and GPSRO are excluded; warnings describe skipped
content. Identical payloads and identical output rows are deduplicated, while
corrections and cross-source station identities require downstream adjudication.
Use `errors="raise"` to fail on skipped/invalid content instead of accepting a partial
result. Broad windows can download thousands of whole bulletins: the payload format
does not offer server-side variable subsetting. `async_workers` bounds downloads,
`decode_workers` optionally isolates concurrent decoders in processes, and
`async_timeout` limits the asynchronous fetch (synchronous decoding/pool shutdown
can delay cancellation). Cached payloads are reusable; `cache=False` removes the
per-instance temporary cache after the last overlapping fetch finishes.
