# Performance profiling

Run matched WGPU and CPU comparisons at 128×128 output with 64×64 seeds:

```bash
RUST_LOG=info OBAMIFY_PROFILE=1 OBAMIFY_RENDERER=wgpu OBAMIFY_RESOLUTION=128 OBAMIFY_SEED_SIDE=64 cargo run --release
RUST_LOG=info OBAMIFY_PROFILE=1 OBAMIFY_RENDERER=cpu OBAMIFY_RESOLUTION=128 OBAMIFY_SEED_SIDE=64 cargo run --release
```

Compare the steady `avg_render_ms` values. Omit `OBAMIFY_JFA_PASSES` to use all 7 passes and preserve the normal quality.

To inspect per-stage timings, add `OBAMIFY_PROFILE_STAGES=1` to either command. This synchronizes after each WGPU pass and slows profiling runs, so use those logs to find bottlenecks, not to compare normal FPS.
