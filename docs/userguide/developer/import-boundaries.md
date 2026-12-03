# Model and data-source import boundaries

Keep implementations standalone. Import contracts and shared helpers, not sibling implementations.

- A model in `models/px`, `models/dx`, or `models/da` must not import another model
  implementation, within its category or across categories.
- A source in `data` must not import another source implementation.
- Standard `base` and `utils` imports are valid, including `PrognosticModel` and
  `PrognosticMixin`. Existing `data/utils_*.py` helpers and `_gdal.py` are shared.
   The config lists these explicitly; a new helper needs review before exemption.
- Models may import data sources. Shared packaging, neural networks, grids, and
  project utilities remain available.
- Category `__init__.py` files may export implementations. Consumers of shared
  contracts should import their defining module, not the whole category package.
- Avoid model-family base classes. A justified base stays in one wrapper file
  with very thin extensions. Inheritance quality remains a review decision.
- Execution isolation and stability outweigh deduplication. Repeat wrapper execution,
  coordinate definitions, and package loading when needed to keep wrappers independent.
- Share neural-network components through `earth2studio.models.nn`. Keep wrapper
  orchestration in each wrapper; do not relocate it merely to evade this boundary.

```python
# Valid shared imports
from earth2studio.models.px.base import PrognosticModel
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.data.utils import prep_data_inputs

# Violations inside another model/source implementation
from earth2studio.models.px.aifs import _aifs_step
from earth2studio.data import GOES
```

## Run

```sh
make lint-imports
# Or scan another checkout with this trusted checker:
uv run --no-project python test/_ci/lint_imports.py --root /path/to/earth2studio
# Optional pre-commit entry:
uvx pre-commit run import-boundaries --hook-stage manual --all-files
```

The standard-library checker parses source without importing Earth2Studio, installing
model dependencies, or executing PR code. It checks absolute, relative, local, and
type-only imports, and follows named import re-exports. New implementations are
discovered automatically. Output includes paths and lines; violations exit 1,
incomplete scans exit 2.

This is a direct-import rule, not a transitive independence claim. It does not trace
function calls, dynamic imports, or assignment-based aliases. Standard utility
imports remain valid even when those utilities internally depend on implementations.

## Configuration and existing exceptions

`test/_ci/import_boundaries.json` owns the boundary roots, shared module names, and
exceptions. Roots in the same group cannot import each other's implementations.
Shared names apply to the first module below each root. Use `--config PATH` to
select another config; `--root` alone keeps the trusted checker's config.

The config exempts 19 existing source/target pairs: 17 model and two data-source
locations. Examples include AIFS-family helpers, CorrDiff bases, DA wrappers importing
PX/DX wrappers, `cfs_reforecast -> cfs`, and `planetary_computer -> goes`.
StormScope also has cross-file imports; a good same-file inheritance pattern does
not exempt those imports.

Exceptions match exact importing and imported module names, independent of line
numbers. They do not exempt a whole file, family, or new import target. Remove a
pair when its dependency is removed; additions need maintainer review. The current
checkout passes with these exceptions. New non-exempt dependencies still fail.
The checker remains a separate make target and manual hook; it does not change `make lint`.
Prefer independent wrappers, even with repeated code. Share genuine neural-network
components in `models.nn` or pass protocol-compatible components. Do not create a new
abstraction merely to silence lint or remove duplication.
