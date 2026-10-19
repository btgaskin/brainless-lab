# Report presentation

Use the maintained renderer and site report pages for every report. Renderer version
2 supplies the current offline layout. Version 1 remains supported for byte-verified
validation of existing publications. Export changes to the offline article as a new revision;
preserve earlier articles, figures, receipts and release inventories.
Shared site navigation and layout may improve around these validated exports without
changing their bytes or revision identity.

## Charts

Custom analysis figures use `brainlesslab.report_style.chart_style`, `style_axis`
and `plot_interval`. Capture the style source with the analysis source or in a
declared source archive so figure regeneration uses the recorded conventions.

```python
import matplotlib.pyplot as plt
from brainlesslab.report_style import COLOURS, chart_style, plot_interval, style_axis

with chart_style():
    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    plot_interval(axis, [0, 1], [(0.2, 0.1, 0.3), (0.4, 0.25, 0.55)],
                  colour=COLOURS[0], label="Condition")
    style_axis(axis)
    axis.set(xlabel="Declared parameter", ylabel="Native task outcome")
    axis.legend()
    figure.savefig("outcomes.png")
    plt.close(figure)
```

This example creates a figure from supplied values and intervals. It runs no model.
Use plain condition labels, native outcome units, restrained grid lines and a
consistent condition palette. Use panel titles or marker shapes alongside colour.
When uncertainty bands overlap densely, use condition panels with shared axes.
Keep zero reference lines on contrasts. Explain interval type and independent units
in the caption; identify adaptive selection and axis transformations where used.

Retain all sampled points and signed values. Connect sampled means only; smoothing,
aggregation, exclusions or changed interval methods require an explicit analysis.
Record plotting source, inputs and output hashes in an analysis receipt. Check
figures at their final page width and at full size. Keep complete numerical tables
available below the narrative or in declared downloads.

## Pages and loading

Report pages use readable prose, section navigation, labelled figures, horizontally
scrollable wide tables and downloads grouped by purpose. Original run supplements
remain accessible in an expandable list. Avoid exposing provenance hashes as the
main reading experience; keep inventories and selection details available.
Use one page title. Link to a concise experiment overview when its metadata names
the report. Fold complete numerical tables behind labelled controls, retain their
captions and exact cells, and bound scrolling within each expanded table. Keep
catalogue controls and download lists independent of the surrounding prose styles.

The site validates publications before deriving presentation. It extracts exact
embedded raster bytes into content-hashed figure assets, reserves PNG dimensions,
and uses lazy loading with asynchronous decoding. The offline article remains
self-contained. Figure links open their original full-size image.
The same validated asset routes work in the development server and static builds.
Static hosting cache rules keep versioned figure and download assets immutable.

Run package and site gates. Check desktop and narrow layouts, light and dark themes,
section links, figures, table scrolling, catalogue filters and download responses.
Verify both old and new revisions with the trusted catalogue validator. Distinguish
local browser checks, build success and a verified deployment in the work log.
