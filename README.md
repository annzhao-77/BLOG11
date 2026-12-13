# Blog 11 — Prices and Production After an Unexpected Rate Increase

This project estimates a Bayesian three-variable monthly VAR with a genuine two-block Gibbs sampler. Recursive identification converts its reduced-form errors into structural shocks. The article studies a one-time monetary policy shock scaled to raise the policy rate by 0.25 percentage points on impact, and plots 24-month posterior impulse responses with 95% pointwise credible intervals.

[Project repository](https://github.com/annzhao-77/BLOG11) · [Blog post](index.qmd)

## Reproduce

The saved public FRED CSV files are included, so the analysis runs offline after installing dependencies. From the BLOG11 directory:

```sh
python -m pip install -r requirements.txt
python code/analysis.py
python code/validate_results.py
```

Python 3.14 was used for the saved results. `arviz-stats` computes rank-normalized split R-hat and bulk/tail ESS. The Gibbs updates themselves use NumPy and SciPy. The fixed random seeds are 640011–640014. Numerical libraries can produce tiny floating-point differences across machines.

To download a newer snapshot, run `python code/download_data.py`. This requires internet access and `curl` on PATH (available in modern Windows and commonly on macOS/Linux). The source CSV files and `data/raw/sources.json` will be replaced. Revisions can change historical observations and therefore the results. Keep the supplied snapshot to reproduce this article.

To remake just the plots and diagnostics table after an analysis run, use `python code/make_figures.py`. This reads the saved numerical outputs and posterior draws without refitting.

## Data and sample

| Series | Definition | Original source | Frequency and treatment |
|---|---|---|---|
| [INDPRO](https://fred.stlouisfed.org/series/INDPRO) | Industrial production: manufacturing, mining, utilities | Federal Reserve Board | Monthly, seasonally adjusted; 100 × natural log |
| [CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL) | CPI for all urban consumers, all items | BLS | Monthly, seasonally adjusted; 100 × natural log |
| [FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS) | Effective federal funds rate, monthly average | Federal Reserve Board | Monthly, percent; unchanged |

The files were retrieved December 11, 2026. Download URLs, UTC timestamps, and SHA-256 hashes are in `data/raw/sources.json`. Full downloaded series are stored; the model explicitly selects January 1985–December 2007. It checks for duplicate dates, missing values, positive index levels, and exactly 276 consecutive monthly observations. No interpolation, outlier deletion, or missing-value imputation is used. All three transformed variables are centered by their sample means; an intercept is retained. Centering changes the intercept, not the impulse responses.

This is historical structural estimation, not a forecasting contest: all 276 months are used, and the first six supply lags, leaving 270 regression rows (July 1985–December 2007). There is no train/test split. These are currently revised historical data, not a real-time data vintage. The end date avoids the near-zero policy-rate period; see the [December 2008 FOMC statement](https://www.federalreserve.gov/newsevents/pressreleases/monetary20081216b.htm). No particular historical policy meeting is selected.

## Exact statistical specification

The ordered response is `y_t = (100 log INDPRO_t, 100 log CPIAUCSL_t, FEDFUNDS_t)`, centered. Let `Y = X B + U`, where each row of X contains an intercept followed by the three variables at lags 1 through 6. B is 19 × 3 and the rows of U are independent normal vectors with mean zero and covariance Sigma. The six-lag specification, priors, window, and shock were fixed before examining IRFs.

**Independent normal / inverse-Wishart priors:**

- `vec(B) ~ Normal(vec(B0), H)`, stacking coefficients by equation (column-major order). H is diagonal and independent of Sigma.
- B0 is 1 for each equation's own first lag and 0 elsewhere, including the intercept. This favors persistent levels, without imposing a response sign.
- For equation i and predictor j at lag l, the prior SD is `0.2/l` for own lags, or `(0.1/l)*(s_i/s_j)` for cross-variable lags. The intercept SD is `10*s_i`.
- The `s_i` are residual SDs from separate intercept-plus-AR(1) regressions on the same 276-month sample, using residual degrees of freedom. This is empirical scale calibration; these scales are fixed during sampling.
- `Sigma ~ InverseWishart(nu0=5, S0=diag(s_i^2))`, using SciPy's scale convention. For n=3 its prior mean is `S0/(nu0-n-1) = diag(s_i^2)`.

**Gibbs updates:**

1. Given Sigma, draw beta = vec(B) from a multivariate normal with precision `P = kron(inv(Sigma), X'X) + inv(H)` and mean `solve(P, vec(X'Y inv(Sigma)) + inv(H) vec(B0))`. Draw using a Cholesky factor of P, rather than explicitly inverting this large matrix.
2. Given B, draw Sigma from `InverseWishart(nu0 + T, S0 + (Y-XB)'(Y-XB))`.

This is an independent-normal prior, not a matrix-normal prior conditional on Sigma. Consequently the covariance update does not add a coefficient-prior quadratic or an extra 19 degrees of freedom. The two conditional updates form the MCMC chain; these are not independent direct draws from an analytically integrated posterior. The [Bank of England handbook, Chapter 2](https://www.bankofengland.co.uk/-/media/boe/files/ccbs/resources/applied-bayesian-econometrics-for-central-bankers-updated-2017) provides the Gibbs VAR framework.

There are four chains of 4,000 iterations each, discarding the first 1,000 per chain and retaining every subsequent draw: 12,000 total, no thinning. Initial covariance matrices are the diagonal AR(1) residual covariance multiplied by 0.25, 0.75, 2, and 5. Coefficients are immediately drawn conditional on each starting covariance. No draws are rejected for signs, stability, or whether the results match expectations.

## Identification and impulse responses

Write the reduced-form innovations as `u_t = L epsilon_t`, where `L = cholesky(Sigma)` is lower triangular with positive diagonal, and `epsilon_t` has identity covariance. The order is production, prices, rate. Production cannot respond within the month to price or policy shocks. Prices can respond within the month to production shocks. The rate can respond within the month to both. In particular, the monetary policy shock has zero contemporaneous effect on production and prices. These zeros are imposed, not estimated findings.

For every draw, take column 3 of L and multiply it by `0.25/L[2,2]`. This fixes the impact rate increase to 0.25 percentage points for every draw. Propagate it with the VAR lag matrices; no additional shocks occur and the rate is not held at a fixed elevated level. Responses are deviations from the no-shock path. The model is linear in transformed variables, so these deviations do not require choosing a specific starting month.

For the first two variables convert the response r from 100-log units to `100*(exp(r/100)-1)`, an exact percent level difference. Rate responses stay in percentage points. Report medians and 2.5%/97.5% quantiles separately at every horizon, not a simultaneous band for the whole curve. Do not interpret the CPI response as inflation or the production response as a growth rate.

The level VAR permits persistent or nonstationary dynamics. About 11.53% of retained draws have a companion spectral radius at least one. These draws are retained consistently with the stated unrestricted prior; results concern the finite 24-month horizon, not convergence to a long-run equilibrium. Stability is recorded in `model_settings.json` and the saved draw file.

## Diagnostics, validation, and findings

`diagnostics.csv` checks all 57 coefficients, the six unique covariance entries, and 72 nonconstant IRF coordinates (months 1–24 for each variable): 135 quantities. Horizon-zero effects are deterministic and excluded from R-hat/ESS. Tail ESS uses quantiles 0.025 and 0.975. The largest R-hat is 1.000818; minimum bulk ESS is 10,358 and minimum tail ESS is 10,821. The script stops before presentation if R-hat is at least 1.01 or either minimum ESS is below 400. See [Stan's diagnostic discussion](https://mc-stan.org/docs/reference-manual/analysis.html).

`validate_results.py` independently checks the coefficient conditional density against the likelihood and prior, normal sampling moments, the inverse-Wishart mean, Cholesky reconstruction, IRF recursion against companion-matrix propagation, and selected output quantiles. It also verifies that swapping only production and prices leaves the last-ordered policy shock unchanged. `validation.json` records results.

At month 12, median CPI is 0.150% above the no-shock path (95% interval 0.050% to 0.273%). At month 24, median production is 0.280% below that path (interval −0.733% to +0.148%). The positive price response is discussed as a price puzzle, not as a general finding that rate hikes cause inflation. Missing information available to the central bank is one possible explanation, discussed in [RBA research](https://www.rba.gov.au/publications/rdp/2017/2017-02/full.html). It is not tested here. Good chain convergence does not validate structural identification. Six lags and one prior specification have not been selected by response signs or exhaustively stress-tested.

## Files and website

- `index.qmd`: article source, with three main sections.
- `code/download_data.py`: public data acquisition and provenance.
- `code/analysis.py`: transformations, prior, Gibbs sampler, structural IRFs, diagnostics.
- `code/make_figures.py`: generates two figures and the diagnostics table.
- `code/validate_results.py`: independent numerical verification.
- `code/sync_website.py`: copies the article, diagnostics table, and two figures to the local website.
- `data/raw/`: saved public FRED series and their source metadata.
- `data/processed/monthly_data.csv`: the 276 selected monthly records before log transformation.
- `results/impulse_responses.csv`, `diagnostics.csv`, `model_settings.json`, `validation.json`: inspectable outputs.
- `results/impulse_responses.png`, `mcmc_traces.png`, `_diagnostics.md`: article assets.
- `results/posterior_draws.npz`: retained coefficients, covariances, IRFs, full coefficient traces including warmup, and companion radii. Reproducible and excluded from Git to avoid uploading a large derived file.

## Update the website

If BLOG11 and website1 share a parent folder, run `python code/sync_website.py` from BLOG11. Then run `quarto render blog/posts/post11/index.qmd` from website1. These steps update the local website. If you change the data or model, check the numbers in the article before syncing.
