# Branch-and-bound example

See [the Python production example](python.md) for full-path loss-versus-cardinality plots.
Both production examples include `ElasticNetPath` with fixed `betaPrime=beta`
alongside the four fixed-curvature paths. They report minimum/maximum raw
least-squares loss by cardinality; Elastic Net varies gamma independently of
the other paths' delta.
The Python figure includes both raw loss and loss plus `beta*||x||^2`, with
separate minimum/maximum error segments for each cardinality.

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

The WBCR CCD and matching canonical path use
`kappa=beta*ones+(1-shrink)*c1Max*d`. OTR CCD uses
`kappa=(1-shrink)*cMax*eta`. The original beta and delta stay fixed; q is derived
as kappa-beta and can be negative. Zero disables total shrink. One is excluded
here because the matching positive-delta path requires positive curvature.
The branch-and-bound rows use separate nonnegative-q models.
