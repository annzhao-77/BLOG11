"""Bayesian monthly VAR with independent normal/IW priors and Gibbs sampling.

Run from any working directory: python code/analysis.py
Settings are fixed before examining impulse responses. No sign filtering.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.stats import invwishart
import arviz_stats as az

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
NAMES = ['Industrial production', 'Consumer prices', 'Policy rate']
P = 6
CHAINS, WARMUP, DRAWS = 4, 1000, 3000
HORIZON, SHOCK = 24, 0.25
SEED = 640011

def prepare_data():
    series = []
    for name in ['INDPRO', 'CPIAUCSL', 'FEDFUNDS']:
        frame = pd.read_csv(ROOT / f'data/raw/{name}.csv', parse_dates=['observation_date'])
        assert not frame.observation_date.duplicated().any()
        series.append(frame.set_index('observation_date')[[name]])
    frame = pd.concat(series, axis=1).loc['1985-01-01':'2007-12-01']
    expected = pd.date_range('1985-01-01', '2007-12-01', freq='MS')
    assert frame.index.equals(expected), 'Missing or misaligned months'
    assert frame.shape == (276, 3) and not frame.isna().any().any()
    assert (frame[['INDPRO', 'CPIAUCSL']] > 0).all().all()
    frame.index.name = 'date'
    frame.to_csv(ROOT / 'data/processed/monthly_data.csv')
    y = frame.to_numpy().copy()
    y[:, :2] = 100 * np.log(y[:, :2])
    # Centering changes only the intercept; log-level responses remain unchanged.
    center = y.mean(axis=0)
    y -= center
    x = np.column_stack([np.ones(len(y)-P)] + [y[P-lag:-lag] for lag in range(1, P+1)])
    return frame, y, x, y[P:], center

def set_priors(y):
    n, k = 3, 1 + 3*P
    # Empirical scale calibration: residual SD from each separate AR(1).
    scales = []
    for j in range(n):
        x = np.column_stack([np.ones(len(y)-1), y[:-1,j]])
        residual = y[1:,j] - x @ np.linalg.lstsq(x, y[1:,j], rcond=None)[0]
        scales.append(np.sqrt(residual @ residual / (len(residual)-2)))
    scales = np.array(scales)
    mean, sd = np.zeros((k,n)), np.zeros((k,n))
    sd[0] = 10 * scales
    for lag in range(1, P+1):
        for predictor in range(n):
            row = 1 + (lag-1)*n + predictor
            for equation in range(n):
                tightness = .2 if predictor == equation else .1
                sd[row,equation] = tightness / lag * scales[equation] / scales[predictor]
            if lag == 1:
                mean[row,predictor] = 1
    # Prior mean of Sigma is diag(scales**2); df=5 is a weak proper prior.
    nu0 = n + 2
    s0 = np.diag(scales**2) * (nu0-n-1)
    return mean, sd, nu0, s0, scales

def coefficient_conditional(x, y, sigma, mean, sd):
    """Return normal mean and lower Cholesky factor of its precision matrix."""
    sinv = np.linalg.inv(sigma)
    prior_precision = 1 / sd.ravel(order='F')**2
    precision = np.kron(sinv, x.T @ x) + np.diag(prior_precision)
    rhs = (x.T @ y @ sinv).ravel(order='F') + prior_precision * mean.ravel(order='F')
    lower = cholesky(precision, lower=True)
    mu = cho_solve((lower, True), rhs)
    return mu, lower

def impulse_response(b, sigma, order=(0,1,2)):
    """Recursive identification; rate is last. Normalize its impact to +0.25 pp."""
    n = 3
    covariance = sigma[np.ix_(order, order)]
    lower = np.linalg.cholesky(covariance)
    policy_position = list(order).index(2)
    impact_ordered = lower[:,policy_position] * SHOCK / lower[policy_position,policy_position]
    response = np.zeros((HORIZON+1,n))
    response[0,list(order)] = impact_ordered
    matrices = [b[1+lag*n:1+(lag+1)*n].T for lag in range(P)]
    for horizon in range(1,HORIZON+1):
        for lag in range(1,min(P,horizon)+1):
            response[horizon] += matrices[lag-1] @ response[horizon-lag]
    # Exact percentage deviations in levels, not changes in inflation/growth.
    response[:,:2] = 100 * np.expm1(response[:,:2]/100)
    return response

def main():
    OUT.mkdir(exist_ok=True)
    (ROOT/'data/processed').mkdir(parents=True,exist_ok=True)
    frame, full_y, x, y, center = prepare_data()
    mean, sd, nu0, s0, scales = set_priors(full_y)
    n, k = y.shape[1], x.shape[1]
    bs = np.empty((CHAINS,DRAWS,k,n))
    sigmas = np.empty((CHAINS,DRAWS,n,n))
    traces = np.empty((CHAINS,WARMUP+DRAWS,3))
    xtx, xty = x.T @ x, x.T @ y
    prior_precision = 1 / sd.ravel(order='F')**2
    prior_rhs = prior_precision * mean.ravel(order='F')
    for chain in range(CHAINS):
        rng = np.random.default_rng(SEED+chain)
        sigma = np.diag(scales**2) * [.25, .75, 2, 5][chain]
        for iteration in range(WARMUP+DRAWS):
            # 1. Draw all coefficients jointly conditional on current covariance.
            sinv = np.linalg.inv(sigma)
            precision = np.kron(sinv,xtx) + np.diag(prior_precision)
            rhs = (xty @ sinv).ravel(order='F') + prior_rhs
            lower = cholesky(precision,lower=True)
            mu = cho_solve((lower,True),rhs)
            beta = mu + solve_triangular(lower.T,rng.normal(size=k*n),lower=False)
            b = beta.reshape(k,n,order='F')
            # 2. Draw covariance conditional on the new coefficients.
            residual = y-x@b
            sigma = invwishart.rvs(df=nu0+len(y),scale=s0+residual.T@residual,random_state=rng)
            traces[chain,iteration] = [b[1,0],b[2,1],b[3,2]]
            if iteration >= WARMUP:
                index = iteration-WARMUP
                bs[chain,index], sigmas[chain,index] = b,sigma
        print(f'Chain {chain+1}/{CHAINS}: saved {DRAWS} draws',flush=True)

    responses = np.empty((CHAINS,DRAWS,HORIZON+1,n))
    radii = np.empty((CHAINS,DRAWS))
    for chain in range(CHAINS):
        for draw in range(DRAWS):
            b,sigma=bs[chain,draw],sigmas[chain,draw]
            responses[chain,draw] = impulse_response(b,sigma)
            companion = np.zeros((n*P,n*P))
            companion[:n] = b[1:].T
            companion[n:,:-n] = np.eye(n*(P-1))
            radii[chain,draw] = np.max(np.abs(np.linalg.eigvals(companion)))
    assert np.isfinite(responses).all()
    assert np.allclose(responses[:,:,0,:2],0)
    assert np.allclose(responses[:,:,0,2],SHOCK)
    np.savez_compressed(OUT/'posterior_draws.npz',coefficients=bs,covariances=sigmas,
                        responses=responses,traces=traces,companion_radii=radii)
    # Check every estimated coefficient and unique covariance element, plus all
    # nonconstant impulse-response coordinates; deterministic horizon 0 is omitted.
    lower_indices=np.tril_indices(n)
    parameters=np.concatenate([bs.reshape(CHAINS,DRAWS,-1),sigmas[:,:,lower_indices[0],lower_indices[1]],
                               responses[:,:,1:,:].reshape(CHAINS,DRAWS,-1)],axis=2)
    labels=[f'B[{row},{j}]' for row in range(k) for j in range(n)]
    labels += [f'Sigma[{i},{j}]' for i,j in zip(*lower_indices)]
    labels += [f'IRF[{h},{name}]' for h in range(1,HORIZON+1) for name in NAMES]
    diagnostics=pd.DataFrame({'quantity':labels,
        'rhat':az.rhat(parameters,method='rank'),
        'ess_bulk':az.ess(parameters,method='bulk'),
        'ess_tail':az.ess(parameters,method='tail',prob=(.025,.975))})
    diagnostics.to_csv(OUT/'diagnostics.csv',index=False)
    flat=responses.reshape(-1,HORIZON+1,n)
    quantiles=np.quantile(flat,[.025,.5,.975],axis=0)
    rows=[]
    for h in range(HORIZON+1):
        for j,name in enumerate(NAMES):
            rows.append({'month':h,'variable':name,'median':quantiles[1,h,j],
                         'lower_95':quantiles[0,h,j],'upper_95':quantiles[2,h,j],
                         'probability_below_zero':float((flat[:,h,j]<0).mean())})
    irf=pd.DataFrame(rows)
    irf.to_csv(OUT/'impulse_responses.csv',index=False)
    settings={'sample_start':str(frame.index.min().date()),'sample_end':str(frame.index.max().date()),
              'raw_months':len(frame),'estimation_months':len(y),'lags':P,
              'variables':NAMES,'transformation':['100*log(INDPRO)','100*log(CPIAUCSL)','FEDFUNDS'],
              'centering':center.tolist(),'prior_ar1_scales':scales.tolist(),
              'prior_own_lag_sd':.2,'prior_cross_lag_sd':.1,'lag_sd_decay':'1/lag',
              'prior_intercept_sd':'10 * equation AR(1) residual SD','nu0':nu0,
              'S0':s0.tolist(),'prior_B_mean':mean.tolist(),'prior_B_sd':sd.tolist(),
              'chains':CHAINS,'warmup_per_chain':WARMUP,'retained_per_chain':DRAWS,
              'seeds':[SEED+i for i in range(CHAINS)],'shock_pp':SHOCK,'horizon':HORIZON,
              'stability_filter':False,'max_rhat':float(diagnostics.rhat.max()),
              'min_ess_bulk':float(diagnostics.ess_bulk.min()),'min_ess_tail':float(diagnostics.ess_tail.min()),
              'share_companion_radius_at_least_one':float((radii>=1).mean())}
    (OUT/'model_settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    print(diagnostics[['rhat','ess_bulk','ess_tail']].agg(['min','max']).to_string(),flush=True)
    print(irf[irf.month.isin([6,12,24])].to_string(index=False),flush=True)
    if diagnostics.rhat.max() >= 1.01 or min(diagnostics.ess_bulk.min(),diagnostics.ess_tail.min()) < 400:
        raise RuntimeError('MCMC diagnostics require review before writing conclusions.')
    from make_figures import make_figures
    make_figures()

if __name__ == '__main__':
    main()
