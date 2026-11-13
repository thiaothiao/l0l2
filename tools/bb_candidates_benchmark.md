# BCR candidate heuristic benchmark

After building the Python extension, run:

```sh
python tools/benchmark_bb_candidates.py --module-dir build/python --output build-bb-candidates/results.json
```

The fixed-seed experiment compares primary-only, disabled dispatch carrying
nonzero heuristic controls, root-only and periodic BCR candidates for WBCR and
OTR on correlated and rank-deficient designs. It reuses native rank-aware
`q=w*d` geometry, with uniform weights on nonzero projection curvatures.
Beta defaults to 0.01. Input/geometry preparation and independent support
enumeration occur outside the timed search. The default is three repetitions,
six features and one native worker. Use a quiet machine and fixed library
thread settings for performance comparisons; no timing assertions are used.

JSON includes per-run total time, processed nodes, final bounds/status,
incumbent trajectories, auxiliary sweeps/refits/time/improvements and geometry.
The runner rejects mismatched objective witnesses, primary failures and
disagreement with small-support numerical QR enumeration. It reports numerical
guarantees separately from rigorous certification. Improved upper bounds do not
guarantee lower total time. The disabled comparison measures dispatch behavior;
it does not prove absence of every compiler-level overhead.
