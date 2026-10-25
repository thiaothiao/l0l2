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

Dependencies:
- Eigen c++ library, https://libeigen.gitlab.io/
- thread-pool c++ libary, https://github.com/ptsouchlos/thread-pool
- pybind11 used for python interfaces, https://github.com/pybind/pybind11
- openMP

Builds: WIP
- windows with visual studio
- ubuntu

Benchmarks details: WIP
