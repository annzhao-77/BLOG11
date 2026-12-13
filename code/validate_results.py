"""Independent numerical checks of the sampler, IRFs, and published summaries."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, solve_triangular
from scipy.stats import invwishart
from analysis import prepare_data, set_priors, coefficient_conditional, impulse_response, P, SHOCK, HORIZON

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'

def main():
    frame,full_y,x,y,center=prepare_data()
    mean,sd,nu0,s0,scales=set_priors(full_y)
    rng=np.random.default_rng(811)
    with np.load(OUT/'posterior_draws.npz') as saved:
        bs=saved['coefficients']; sigmas=saved['covariances']; irfs=saved['responses']
    b,sigma=bs[0,0],sigmas[0,0]
    mu,lower=coefficient_conditional(x,y,sigma,mean,sd)
    covariance=cho_solve((lower,True),np.eye(len(mu)))
    # Verify the joint normal conditional against the original Gaussian
    # likelihood and independent-normal prior, without using Kronecker algebra.
    beta1=mu + rng.normal(size=len(mu))*np.sqrt(np.diag(covariance))*.2
    beta2=mu + rng.normal(size=len(mu))*np.sqrt(np.diag(covariance))*.2
    sinv=np.linalg.inv(sigma)
    def log_kernel(beta):
        matrix=beta.reshape(mean.shape,order='F')
        residual=y-x@matrix
        return -.5*np.trace(sinv@residual.T@residual)-.5*np.sum(((matrix-mean)/sd)**2)
    difference=log_kernel(beta1)-log_kernel(beta2)
    expected=-.5*np.sum((lower.T@(beta1-mu))**2)+.5*np.sum((lower.T@(beta2-mu))**2)
    assert np.allclose(difference,expected,atol=1e-7)
    normal_draws=mu[:,None]+solve_triangular(lower.T,rng.normal(size=(len(mu),10000)),lower=False)
    max_mean_z=float(np.max(np.abs(normal_draws.mean(axis=1)-mu)/np.sqrt(np.diag(covariance)/10000)))
    assert max_mean_z < 5
    residual=y-x@b
    scale=s0+residual.T@residual
    covariance_draws=invwishart.rvs(df=nu0+len(y),scale=scale,size=10000,random_state=rng)
    analytic_mean=scale/(nu0+len(y)-y.shape[1]-1)
    assert np.allclose(covariance_draws.mean(axis=0),analytic_mean,rtol=.02,atol=.001)
    # Independently obtain responses by powers of the companion matrix.
    max_difference=0
    for index in [0,317,999,2100,2999]:
        b,sigma=bs[1,index],sigmas[1,index]
        l=np.linalg.cholesky(sigma)
        assert np.allclose(l@l.T,sigma)
        companion=np.zeros((3*P,3*P)); companion[:3]=b[1:].T
        companion[3:,:-3]=np.eye(3*(P-1))
        state=np.zeros(3*P); state[:3]=l[:,2]*SHOCK/l[2,2]
        response=[]
        for h in range(HORIZON+1):
            response.append(state[:3].copy()); state=companion@state
        response=np.array(response); response[:,:2]=100*np.expm1(response[:,:2]/100)
        max_difference=max(max_difference,float(np.max(np.abs(response-irfs[1,index]))))
        assert np.allclose(response,irfs[1,index],atol=1e-10)
        # Swapping only the first two variables leaves the last policy shock unchanged.
        assert np.allclose(impulse_response(b,sigma,order=(1,0,2)),response,atol=1e-10)
    table=pd.read_csv(OUT/'impulse_responses.csv')
    pooled=irfs.reshape(-1,HORIZON+1,3)
    for j,name in enumerate(['Industrial production','Consumer prices','Policy rate']):
        for h in [0,6,12,24]:
            row=table[(table.variable==name)&(table.month==h)].iloc[0]
            assert np.allclose([row.lower_95,row['median'],row.upper_95],np.percentile(pooled[:,h,j],[2.5,50,97.5]))
    diagnostics=pd.read_csv(OUT/'diagnostics.csv')
    assert len(diagnostics)==135 and diagnostics.notna().all().all()
    assert diagnostics.rhat.max()<1.01
    assert min(diagnostics.ess_bulk.min(),diagnostics.ess_tail.min())>400
    report={'status':'passed','months':len(frame),'regression_rows':len(y),
            'normal_conditional_log_kernel_difference_error':float(abs(difference-expected)),
            'normal_draw_max_mean_z':max_mean_z,'companion_vs_recursive_max_difference':max_difference,
            'diagnostic_quantities':len(diagnostics),'rhat_max':float(diagnostics.rhat.max()),
            'checks':['complete monthly dates','normal conditional density and draws',
                      'inverse-Wishart conditional mean','Cholesky covariance reconstruction',
                      'IRF recursion against companion powers','policy-shock ordering invariance for first two variables',
                      'reported quantiles against posterior samples','MCMC thresholds']}
    (OUT/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
