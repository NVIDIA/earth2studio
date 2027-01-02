# Workflows

`earth2studio.run`

Built in workflows and execution tools designed to be a catalyst to help accelerate
user defined inference use cases.

## Work Items

<!-- e2s-autosummary
currentmodule: earth2studio.run
template: class
output: generated/workflows
-->

{% autosummary %}
earth2studio.run.WorkItem
earth2studio.run.ProgressStore
{% endautosummary %}

<!-- e2s-autosummary
currentmodule: earth2studio.run
template: function
output: generated/workflows
-->

{% autosummary %}
earth2studio.run.work_items
{% endautosummary %}

## Runners

A runner executes one work item. `PrognosticRunner` rolls out a prognostic model and
`DiagnosticRunner` applies diagnostics to source data. Custom runners only need to
satisfy the `Runner` protocol.

<!-- e2s-autosummary
currentmodule: earth2studio.run
template: class
output: generated/workflows
-->

{% autosummary %}
earth2studio.run.Runner
earth2studio.run.PrognosticRunner
earth2studio.run.DiagnosticRunner
earth2studio.run.DataRequest
{% endautosummary %}

## Pipeline

`Pipeline` drives a runner over
many work items, handling distribution across ranks, resume, scoring, and IO. See the
[execution guide](../userguide/components/execution.md) for usage.

<!-- e2s-autosummary
currentmodule: earth2studio.run
template: class
output: generated/workflows
-->

{% autosummary %}
earth2studio.run.Pipeline
earth2studio.run.Scorer
{% endautosummary %}

`stored_coords` returns the coordinates a `Pipeline` will store for each stream,
given the runner's signatures and the same `output_variables`, `reduction` and
`regridder` settings. Use it to set up anything that needs those coordinates before
the pipeline runs, such as a scorer or a verification store.

<!-- e2s-autosummary
currentmodule: earth2studio.run
template: function
output: generated/workflows
-->

{% autosummary %}
earth2studio.run.stored_coords
{% endautosummary %}

## Lead Time Reductions

<!-- e2s-autosummary
currentmodule: earth2studio.run
template: class
output: generated/workflows
-->

{% autosummary %}
earth2studio.run.LeadReduction
earth2studio.run.LeadWindow
{% endautosummary %}

## Legacy Workflows

!!! warning
    `deterministic`, `diagnostic`, and `ensemble` are legacy workflows limited to
    simple cases: a single unforced prognostic model and one output store. For forced
    or coupled models, multiple output streams, distributed runs, or resuming
    interrupted work, use [`Pipeline` and runners](../userguide/components/execution.md).

<!-- e2s-autosummary
currentmodule: earth2studio.run
template: function
output: generated/workflows
-->

{% autosummary %}
earth2studio.run.deterministic
earth2studio.run.diagnostic
earth2studio.run.ensemble
earth2studio.run.map_field
{% endautosummary %}
