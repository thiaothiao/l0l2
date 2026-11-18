# Radial curvature regression fixtures

The native `radial_q` and `radial_q_solvers` tests and Python `python_radial_q`
test exercise the public `computeProjectedCMax` and `computeRidgeCMax` helpers
alongside the solver APIs. The SVD/spectral helpers in `radial_reference.hpp`
remain independent small-matrix test oracles; examples use the public helpers.

```sh
cmake --build build --config Release --parallel 2
ctest --test-dir build -C Release -R radial_q --output-on-failure
```

`q=c*d` uses residual squared column projections from `A`, with admissibility
`A.transpose()*A-diag(q) >= 0`. In ridge adapters, total curvature is
`kappa=beta+q`. For the distinct full-OTR family, set
`H=A.transpose()*A+beta*I`, `eta_i=1/(H^{-1})_ii`, and `E=diag(eta)`.
The tests compute eta through LDLT solves, cross-check it against augmented-design
SVD residuals, and check the exact-arithmetic bound
`0 <= c <= 1/lambda_max(sqrt(E)*H^{-1}*sqrt(E))` for `kappa=c*eta`.
Zero total curvature is not baseline BCR. Redundant columns can have all
residual d zero and all eta positive.

Full-OTR coverage includes ten designs at beta=0.1, 0.7 and 3, in float and
double: scalar, nonunit orthogonal, zero, positive/negative correlated,
duplicate/triplicate, zero-column, mixed and redundant wide matrices.
Analytic thresholds and independent SVD references check the solve-based
spectral bound. Interior residuals must be positive definite; exact numerical
boundary residuals have the expected nullity (including repeated eigenvalues)
and an explicit null witness. Negative and 1%-above-boundary multipliers are
rejected; the latter also give a negative Rayleigh witness. Tests preserve
the requested kappa, verify q=kappa-beta, and reject adding beta twice at the
boundary. Both Eigen and Gram production builders must return radial atoms
within the reference bound. These are numerical tests, not interval proofs.

Total-curvature shrink checks use `shrinkTotalCurvature(kappa, fraction)` at
fractions 0, 0.01, 0.2 and 1, including the floor
`H-diag(shrunk) >= fraction*H` at every radial boundary. Full-rank and singular
fixtures compare canonical CCD against continuation for both WBCR and OTR
endpoint families, verify fixed beta/rho and negative derived q, and compare
zero total curvature against an independent ridge solve. Invalid components,
fractions and unrepresentably small positive fractions must be rejected.

Analytic cases include a single column, nonunit orthogonal columns, positive
and negative correlations, mixed singular/rectangular blocks, duplicate and
zero columns, a fully redundant wide design and an incompatible arbitrary
direction. Samples include zero, uniform-all/uniform-active choices, interior,
exact numerical boundary and 1% above-boundary multipliers. Zero directions
use finite multipliers only. Negative-q input is rejected.

Independent JacobiSVD projections use relative rank threshold
`10*epsilon*max(rows,columns)`, matching the existing QR geometry's documented
policy. Residual norms at most that threshold times the column norm snap to
zero. Spectral rank decisions use singular values of A, not squared Gram
eigenvalues. The test reference reports uncertainty for singular values within
a factor four of the rank threshold, or a retained singular-value ratio below
`8*sqrt(epsilon)`. Controlled fixtures stay away from these zones; a separate
near-rank-change case requires uncertainty. The public projected helper rejects
these unresolved cases with `runtime_error`; neither rank policy is an
algebraic rank certificate. Tests also cover raw/factor ridge overloads,
centering, direction scaling, invalid inputs, zero maxima and unbounded zero
directions without forming infinity-times-zero endpoints.

The active spectral matrix uses solves in the SVD range. Full-rank cases also
check independent LDLT solves and residuals. Checks cover unit active diagonal,
trace, universal multiplier bounds, persistent original kernels, additional
boundary null directions and above-boundary Rayleigh witnesses. PSD reference
tolerances use `128*epsilon*columns*norm(Q)` plus the smallest subnormal value;
ordinary eigensolver acceptance is never called rigorous certification.

Fixed-seed (41027) metamorphic cases test row orthogonal transforms, coordinate
permutations, signed global scaling and invertible signed column scaling.
Independent piecewise scalar minima check orthogonal CCD values and numerical
primal/dual brackets. Exactly representable coefficients exercise flat scalar
ties separately from spectral boundaries. Native continuation, legacy weights,
direct q, total kappa, centering, all 27 three-coordinate paid partitions,
selected elimination and exhaustive-support branch-and-bound are included in
float and double. Child radial domains are recomputed from actual reduced
matrices; inherited feasible curvature is checked separately. Invalid root q
must suspend search without pruning.

Ridge-free optimization is unsupported by these beta-positive CCD/path APIs;
the tests require rejection rather than adding a ridge perturbation. General
PSD validation, support enumeration and selected elimination remain dense
small-problem checks; no wide-matrix performance improvement is claimed.
