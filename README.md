# l0l2
**Sparse Modeling via Biconjugate Convex Relaxation Techniques**\
The solver addresses solutions for sparse linear least squares problems via $l_0$, $l_2$  combined regularizations.
```math
\min \left\|Ax-b\right\|^2_2 + \rho\left\|x\right\|_0 + \beta\left\|x\right\|^2_2,\;x\in\mathbb{R}^n.
```
$\rho \geq 0$ is a parameter that controls the sparsity of the solutions. With $\rho = \beta\delta^2$, we simply consider
```math
(\mathbb{P}^{\beta, \delta}) \min \left\|Ax-b\right\|^2_2 + \beta\delta^2\left\|x\right\|_0 + \beta\left\|x\right\|^2_2,\;x\in\mathbb{R}^n.
```
The considered Biconjugate Convex Relaxation is given by
```math
(\mathbb{Q}^{\beta, \delta}) \min \left\|Ax-b\right\|^2_2 + \beta\delta^2(\left\|.\right\|_0 + \frac{1}{\delta^2}\left\|.\right\|_2^2)^{**}(x),\;x\in\mathbb{R}^n.
```
Implemented solutions:
- Linear solver and full regularization path solver via Gauss-Jordan eliminations and the piecewise linearity of the solutions with respect to $\delta$.
- BCR Cyclic Coordinate Descent solver (`BCRRegressor<Scalar>`).
- Interior Point Method solver. WIP
- Branch and Bound solver. WIP

![l0l2 towards l0 illustrations within images folder](images/l0l2towardsl0.png)

Technical details are exposed in the report and references therein.

We use c++ 23 and later.

The BCR solver is available from
`<l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>` as
`l0l2::linearmodel::leastsquares::BCRRegressor<Scalar>`, with parameters in
`BCRRegressor<Scalar>::Param` and coordinate updates in `BCRImplementation<Scalar>`.
Python exposes `BCRRegressorf`, `BCRRegressord`, `BCRRegressorParamf`, and
`BCRRegressorParamd` under `l0l2.linearmodel`.

[`ElasticNetPath<Scalar>`](l0l2/leastsquares/linear/elasticnetpath.md) computes
the piecewise-affine Elastic Net path in gamma for fixed positive betaPrime,
with zero/ridge traversal, target computation, stored queries and numerical
KKT/dual diagnostics. Python exposes `ElasticNetPathf` and `ElasticNetPathd`.

The C++ `BCRNEW<Scalar>` solver adds fixed-anchor piecewise-affine continuation
from zero or ridge, rank-aware singular regime solves, and optional parallel
exhaustive boundary search. See [BCRNEW usage and status semantics](l0l2/leastsquares/linear/bcrnew.md).

[`CardinalityPath<Scalar>`](l0l2/leastsquares/cardinality/README.md) certifies the
original sparse value path in rho using exact arithmetic for binary inputs.
It supports optional singleton-cardinality completion, serial or bounded pool
execution, replay and resumable frontier checkpoints. Install Boost headers
or run `python tools/fetch_cardinality_boost.py`; legacy-only builds can disable
`L0L2_BUILD_CARDINALITY`. Python exposes `CardinalityPathf` and `CardinalityPathd`.

[`BCRKSI<Scalar>` and `WBCRKSI<Scalar>`](l0l2/leastsquares/linear/ksi.md)
share that engine, adding fixed-weight coefficients, optional extra ridge,
explicit relocation, canonical xi queries and static solver backend policies.

[`WBCRKSIQ<Scalar>` and direct-q CCD](l0l2/leastsquares/linear/ksi_q.md)
accept any numerically matrix-admissible diagonal curvature vector, with
shared objective/contact-gap diagnostics, explicit certificate metadata and
optional independent curvature-selection policies. Legacy weight APIs remain.

Additional Python solvers use the same `f` (float) and `d` (double) suffixes:

| Solver | Double-precision class | Parameters |
| --- | --- | --- |
| Weighted BCR | `WeightedBCRRegressord` | `WeightedBCRRegressorParamd(weights, delta=0, beta=1, ...)` |
| Lasso | `LASSORegressord` | `LASSORegressorParamd(gamma=0, ...)` |
| Elastic Net | `ELASTICNETRegressord` | `ELASTICNETRegressorParamd(gamma=0, beta=1, ...)` |
| Ridge, LDLT | `LDLTL2Regressord` | Constructor accepts `beta=1, hasIntercept=False` |
| Ridge, QR | `QRL2Regressord` | Constructor accepts `beta=1, hasIntercept=False` |
| Ridge, PCG | `PCGL2Regressord` | Constructor accepts `beta=1, hasIntercept=False` |

All expose `fit(matData, vectData)` and return `Solutionf` or `Solutiond`.
PCG additionally accepts `epsilon=1e-6` and `maxNumberOfIterations=100000` in
`fit`; reaching the iteration limit can return a finite approximation. Ridge
results supply coefficients and intercept; the CCD-specific gradient and gap
diagnostics are not populated by ridge solvers.

```python
import numpy as np
from l0l2 import linearmodel as lm

weights = np.full(A.shape[1], 1.0 / A.shape[1])
params = lm.WeightedBCRRegressorParamd(weights, delta=0.6, beta=0.7)
result = lm.WeightedBCRRegressord(params).fit(A, b)
ridge = lm.PCGL2Regressord(beta=0.7, hasIntercept=True).fit(A, b)
```

CCD parameters expose `hasIntercept`, `strategy`, `tolerance`,
`maximumNumberOfIterations`, `innerEpsilon`, and `innerMaximumNumberOfIterations`.
Parameter fields are read-only. Weighted BCR owns its validated simplex weights;
reading `params.weights` returns a copy. Solver exceptions translate to Python
`ValueError`, `OverflowError`, or `RuntimeError` as appropriate.

Build requirements:
- A C++23 compiler: recent MSVC on Windows, GCC/Clang on Linux, or Apple Clang on macOS.
- CMake 3.20 or newer and Eigen 3.4 or newer.
- Python and pybind11 for the optional Python extension. NumPy is required to call its fitting methods.
- OpenMP is optional. `std::async` coordinate descent works without it; no external thread-pool library is required.

For C++ only, on Windows, Linux, or macOS:
```sh
cmake -S . -B build -DL0L2_BUILD_PYTHON=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 2
ctest --test-dir build -C Release --output-on-failure
```
CMake finds an installed Eigen package. For a downloaded copy, pass
`-DEIGEN3_INCLUDE_DIR=/path/to/eigen` (the directory containing `Eigen/Core`),
or set the `EIGEN3_INCLUDE_DIR` environment variable. Both Unix and Windows
paths are supported. CMake consumers can link the `l0l2::headers` interface target
to inherit the include paths, C++ standard, and thread libraries.

Use `-DL0L2_USE_OPENMP=OFF` for a build without OpenMP. When enabled, CMake
uses it if available and otherwise falls back to serial path loops. Apple Clang
does not normally bundle an OpenMP runtime; the fallback requires no extra setup.
Disable example executables with `-DL0L2_BUILD_EXAMPLES=OFF` if needed.

For the CMake Python build, install `pybind11` and `numpy` into the chosen Python
environment, then configure with `-DL0L2_BUILD_PYTHON=ON`. Use
`-DPython3_EXECUTABLE=/path/to/python` to select that environment. CTest locates
the extension automatically for both single-configuration and Visual Studio builds.

Python packages can also be built with `python -m build`, after installing Eigen
and the Python `build` package. Source distributions include the C++ headers.
Setuptools builds default to no OpenMP for portability. To enable it, set
`L0L2_USE_OPENMP=ON`. On macOS this also requires `OPENMP_PREFIX` pointing to a
libomp installation; on Linux install the compiler's OpenMP runtime. Python
packages require Python 3.13 or newer.

The CI workflow builds examples, the Python extension, C++ tests, and Python
source/wheel distributions on Windows, Linux (GCC and Clang), and macOS. It
covers builds with and without OpenMP. Native results are available after the
workflow runs; a local Windows build alone does not validate the other systems.

API documentation can be generated with Doxygen installed:
```sh
cmake -S . -B build
cmake --build build --target l0l2_docs
```
Open `build/docs/html/index.html` for library, private-helper, Python-registration,
and example-helper documentation. Doxygen warnings fail this target. When a
Python interpreter is available, a second check validates the emitted XML for
method briefs, named parameters, and return descriptions, including negative
tests that ensure omissions are detected. This avoids false parameter warnings
observed with Doxygen 1.10 while still enforcing the rendered contracts.

OTR curvature optimization is available through `OTROptimizer`, with CCD and
continuation inner adapters. See [the OTR guide](l0l2/leastsquares/otr.md) for
bound scopes, contraction controls and current boundary capabilities.

The corrected BCR/WBCR/OTR branch-and-bound engine and its numerical/strict
reliability modes are described in the [branch-and-bound guide](l0l2/leastsquares/branchandbound/branchandbound.md).

Sparse PCA with BCR/WBCR/OTR loading solvers, explicit raw/Gram/factor input
semantics, and verified numerical envelope recovery is described in the
[SPCA guide](l0l2/pca/spca.md).
Python exposes these through `linearmodel.SPCAf`/`SPCAd` with explicit
`fit_raw`, `fit_gram`, and `fit_factor` input methods.
All least-squares solver families, continuation/path queries, OTR optimization,
and detailed branch-and-bound results are described in the
[Python solver guide](python/solvers.md).

Optional Cppcheck analysis and native line/branch coverage are configured through
CMake and a dedicated CI workflow. See the [quality tooling guide](tools/quality.md)
for commands, reports, configurable gates and template-coverage limits.

Benchmarks details: WIP

The [solver documentation index](docs/solvers.md) lists API coverage and
Doxygen generation commands. CI generates and validates the documentation;
`-DL0L2_BUILD_DOCS=ON` also enables it in the default local build.
See the [changelog](CHANGELOG.md) for changes pending release.
