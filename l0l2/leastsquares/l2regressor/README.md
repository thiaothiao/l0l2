# Ridge regression without a feature Gram

`LDLTL2Regressor` and `QRL2Regressor` accept a third constructor argument,
`avoidGram`, defaulting to false. Both solve

```text
min_x ||A*x-b||^2 + beta*||x||^2, beta > 0
```

without changing the objective's scaling. The default factors
`A.transpose()*A+beta*I`. With `avoidGram=true`, the same LDLT or QR backend
instead solves

```text
(A*A.transpose() + beta*I)*y = b
x = A.transpose()*y
```

```cpp
#include <l0l2/leastsquares/l2regressor/solver.hpp>
using l0l2::linearmodel::leastsquares::LDLTL2Regressor;
auto point = LDLTL2Regressor<double>(0.7, false, true).fit(A, b);
```

The option always selects sample space; it does not switch automatically based
on shape. It is intended for wide designs with many more features than samples.
The square factorization workspace changes from O(features^2) to O(samples^2).
It still forms `A*A.transpose()` and uses a dense factorization, so it is not a
fully matrix-free method. QR still factors a regularized Gram system, rather
than the augmented design. Very small ridge values can be lost to rounding;
sample-space solves have the same floating-point conditioning limitations as
other normal-equation methods. Failed/nonfinite computations raise errors;
the option never falls back to a feature Gram.

Uncentered designs and responses are borrowed during the call, with no owned
design copy. The sample-space right-hand side also borrows the response.
Factorizations own their numerical workspaces and results own their vectors.
For `hasIntercept=true`, the existing centering path creates a centered design
and response, applies the chosen solve to them, then recovers
`intercept=mean(b)-mean(A).dot(x)`. Inputs are never modified or retained.
Coordinate states keep their existing ridge semantics: they are validated,
but do not impose coordinate constraints.

`PCGL2Regressor` already uses `A.transpose()*(A*x)+beta*x` and column norms
for preconditioning. It avoids both feature and sample Gram matrices and needs
no `avoidGram` flag. Its existing intercept path still materializes centered
data. No outer or continuation caller is opted into the new direct mode.

Custom `L2RegressorDirect` implementation policies retain their original
three-argument `fitNoIntercept(data,targets,states)` contract by default.
To support the flag, a policy must additionally accept a fourth boolean
`avoidGram`. Requesting the option on an unsupported policy throws from `fit`.

Python exposes the option for both `f` and `d` direct ridge classes:

```python
ridge = lm.LDLTL2Regressord(beta=0.7, hasIntercept=True, avoidGram=True)
point = ridge.fit(A, b)
```

Regression tests compare feature-space, sample-space and PCG solutions against
augmented least squares, including intercepts, singular and zero designs,
zero responses, tall/square/wide shapes, input ownership, numerical overflow
and a 100,000-feature analytic case that cannot practically form a feature Gram.
