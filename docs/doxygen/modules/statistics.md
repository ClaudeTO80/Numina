Statistics: Descriptive Statistics and Regression {#statistics_module}
======================================================================

The module `numina::statistics` is header-only. It computes descriptive statistics of a
sample, covariance and Pearson correlation of two paired samples, a simple least squares
line with standard errors, and the normal distribution. Every function takes the sample as
`std::span<const double>`, leaves it unchanged, and returns `std::expected<T, numina::Error>`.

## Descriptive statistics (`descriptive.hpp`)

- `mean`, `variance` and `standard_deviation`. `Normalization::sample` divides the sum of
  squared deviations by \f$n-1\f$ (needs \f$n\ge 2\f$); `Normalization::population` divides by \f$n\f$.
- `quantile(x, p)`: linear interpolation between order statistics (NumPy "linear", R type 7).
  With \f$h=(n-1)p\f$, the value is \f$x_{(\lfloor h\rfloor)} + (h-\lfloor h\rfloor)\,(x_{(\lfloor h\rfloor+1)}-x_{(\lfloor h\rfloor)})\f$.
- `median`, the 0.5 quantile.
- `skewness` and `excess_kurtosis`, moment estimators with central moments divided by \f$n\f$:
  \f$g_1 = m_3 / m_2^{3/2}\f$ and \f$g_2 = m_4 / m_2^2 - 3\f$. The `bias_corrected` flag gives
  \f$G_1 = g_1\sqrt{n(n-1)}/(n-2)\f$ and \f$G_2 = \big((n+1)g_2+6\big)(n-1)/\big((n-2)(n-3)\big)\f$.
- `describe(x)`: count, mean, sample variance, sample standard deviation, min, max, median.

## Covariance and correlation (`correlation.hpp`)

`covariance(x, y, norm)` and `pearson_correlation(x, y)`:
\f$r = \sum (x_i-\bar x)(y_i-\bar y) \big/ \sqrt{\sum (x_i-\bar x)^2 \sum (y_i-\bar y)^2}\f$,
clamped to \f$[-1,1]\f$. Zero variance in either sample gives `Error::degenerate_sample`.

## Linear regression (`regression.hpp`)

`linear_fit(x, y)` returns a `LinearFit` with the slope \f$b=S_{xy}/S_{xx}\f$, the intercept
\f$a=\bar y - b\bar x\f$, \f$R^2 = 1 - \mathrm{SSE}/S_{yy}\f$, and with \f$s^2=\mathrm{SSE}/(n-2)\f$:
\f$\mathrm{SE}(b)=\sqrt{s^2/S_{xx}}\f$ and \f$\mathrm{SE}(a)=\sqrt{s^2(1/n+\bar x^2/S_{xx})}\f$.
The residuals are formed explicitly, so SSE is not obtained by subtraction. The standard
errors assume independent errors with constant variance. The module gives no p-values and
no confidence intervals.

## Normal distribution (`distribution.hpp`)

`normal_pdf`, `normal_cdf` (built on `std::erfc`, so the lower tail keeps relative accuracy)
and `normal_quantile`, which inverts the cumulative function by bisection on doubles.

## Errors

| Code | Meaning |
|---|---|
| `empty_sample` | the sample has no values |
| `insufficient_samples` | fewer values than the statistic needs |
| `degenerate_sample` | zero variance, so a correlation or a slope is undefined |
| `non_finite_input` | a NaN or infinite value in the input |
| `dimension_mismatch` | paired samples of different lengths |
| `invalid_option` | a probability outside its range, or a non-positive \f$\sigma\f$ |

The module is tested in `modules/statistics/tests/test_statistics.cpp` against NumPy and
SciPy reference values, with closed-form cases and the error paths.
