# Branch-and-bound example

Run the built executable as `branchandbound.exe [beta] [delta]` (or
`main.exe [beta] [delta]` if compiled under that name). Both arguments are
optional: beta defaults to `0.001` and delta to `1900`. Beta must be finite and
strictly positive; delta must be finite and nonnegative. Decimal and scientific
notation are accepted. The resulting `beta * delta^2` must also be finite.

```sh
branchandbound.exe
branchandbound.exe 0.01
branchandbound.exe 0.01 2000
branchandbound.exe --help
```

Invalid arguments print an error and usage to stderr. Solver exceptions print
an error to stderr. Both return a nonzero exit code; successful runs and help
return zero.
