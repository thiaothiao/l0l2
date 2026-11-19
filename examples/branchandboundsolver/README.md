# Branch-and-bound example

Run the built executable as `branchandbound.exe [beta] [delta] [shrink]` (or
`main.exe [beta] [delta] [shrink]` if compiled under that name). All arguments are
optional: beta defaults to `0.001` and delta to `1900`. Beta must be finite and
strictly positive; delta must be finite and nonnegative. Decimal and scientific
notation are accepted. The resulting `beta * delta^2` must also be finite.
The optional shrink fraction defaults to `0.01` and must be in [0,1), with
positive values large enough to change `1-shrink` in double precision.

```sh
branchandbound.exe
branchandbound.exe 0.01
branchandbound.exe 0.01 2000
branchandbound.exe 0.01 2000 0.05
branchandbound.exe --help
```

Invalid arguments print an error and usage to stderr. Solver exceptions print
an error to stderr. Both return a nonzero exit code; successful runs and help
return zero.

The three branch-and-bound runs use `kappa=beta*ones+d/n` (uniform weights),
`kappa=beta*ones+(1-shrink)*c1Max*d`, and
`kappa=(1-shrink)*cMax*eta`. The original beta and delta stay fixed. The second
run shrinks the added q curvature while retaining the beta offset; the OTR run
shrinks total curvature, so its derived q=kappa-beta may be negative.

Both this example and `examples/production/main.cpp` use the shared
`computeProjectedCurvature` helper for d and `computeRidgeCurvature` for eta.
`computeProjectedCMax` selects the d multiplier and `computeRidgeCMax` selects
the eta multiplier, reusing the existing LDLT. The examples no longer import
the small-matrix test oracle. Zero directions have zero endpoints even though
their maximum multiplier is infinite.
If intercept fitting is enabled in the source, both constructions use the
centered design. See the [OTR guide](../../l0l2/leastsquares/otr.md) for helper
contracts and the distinction between coordinate intercepts and admissible
full curvature vectors.
