# Learn the implementation

The maintained [implementation exercises](../../site/src/content/docs/python/learning.mdx)
cover six hands-on checks: model equations, scientific identity across batching,
kernel compilation and caching, workload measurement, portable records and minimal
upstream compiler reproducers.

Start with the locked development environment and focused model tests:

```bash
uv sync --locked --group dev
uv run pytest python/tests/test_falandays.py python/tests/test_sorn.py
```

Read the independent NumPy equations beside the Quadrants kernels before timing or
optimising. Use the [performance guide](performance.md) for bounded latency, throughput
and memory measurements, and [platform limits](../../site/src/content/docs/platform-limits.mdx)
for supported backends and exclusions.
