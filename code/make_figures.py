"""Create the two blog figures and a compact diagnostics table from saved draws."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
BLUE, ORANGE, TEAL, PURPLE = '#3585A6','#E8794F','#2B887C','#8B63A6'
INK='#233449'

def make_figures():
    irf=pd.read_csv(OUT/'impulse_responses.csv')
    settings=json.loads((OUT/'model_settings.json').read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'text.color':INK,'axes.labelcolor':INK,
                         'axes.spines.top':False,'axes.spines.right':False})
    names=['Policy rate','Consumer prices','Industrial production']
    colors=[TEAL,ORANGE,BLUE]
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.5))
    for ax,name,color in zip(axes,names,colors):
        d=irf[irf.variable==name]
        ax.fill_between(d.month,d.lower_95,d.upper_95,color=color,alpha=.20,lw=0)
        ax.plot(d.month,d['median'],color=color,lw=2.4)
        ax.axhline(0,color='#647487',lw=.8,ls='--')
        ax.set(title=name,xlim=(0,24),xlabel='Months after the shock')
        ax.set_xticks([0,6,12,18,24])
        ax.set_ylabel('Percentage-point difference' if name=='Policy rate' else '% difference from no-shock path')
        ax.grid(axis='y',color='#E6EAF0',lw=.6); ax.set_axisbelow(True)
    fig.suptitle('What follows an unexpected 0.25-point rate increase?',
                 fontsize=16,weight='bold',x=.025,ha='left',y=.99)
    fig.legend([Line2D([0],[0],color=INK,lw=2),Line2D([0],[0],color='#ADB9C6',lw=8,alpha=.5)],
               ['Posterior median','95% pointwise credible interval'],
               loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
    fig.text(.025,.02,'Monthly U.S. data, 1985–2007 · 12,000 posterior draws · Prices and production: log levels converted to percent.',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.84],w_pad=1.8)
    fig.savefig(OUT/'impulse_responses.png',dpi=200,facecolor='white'); plt.close(fig)

    with np.load(OUT/'posterior_draws.npz') as draws:
        # Display a readable window; the numerical diagnostics use every retained draw.
        traces=draws['traces'][:,settings['warmup_per_chain']:settings['warmup_per_chain']+500]
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.8))
    for j,(ax,name) in enumerate(zip(axes,settings['variables'])):
        for chain,color in enumerate([BLUE,ORANGE,TEAL,PURPLE]):
            ax.plot(np.arange(1,501),traces[chain,:,j],color=color,lw=.65,alpha=.7,label=f'Chain {chain+1}')
        ax.set(title=name,xlabel='Retained draw',ylabel='Own first-lag coefficient',xlim=(1,500))
        ax.grid(axis='y',color='#E6EAF0',lw=.6)
    fig.suptitle('Do the four sampling chains explore similar values?',fontsize=16,weight='bold',x=.025,ha='left',y=.99)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),ncol=4,frameon=False)
    fig.text(.025,.02,'First 500 retained draws per chain shown. Diagnostics use all 3,000 retained draws per chain and all estimated parameters.',fontsize=9)
    fig.tight_layout(rect=[0,.08,1,.82],w_pad=1.5)
    fig.savefig(OUT/'mcmc_traces.png',dpi=200,facecolor='white'); plt.close(fig)
    table=['| Diagnostic | Result |','|---|---:|',
           f"| Largest rank-normalized split R-hat | {settings['max_rhat']:.3f} |",
           f"| Smallest bulk effective sample size | {settings['min_ess_bulk']:,.0f} |",
           f"| Smallest tail effective sample size (2.5% / 97.5%) | {settings['min_ess_tail']:,.0f} |"]
    (OUT/'_diagnostics.md').write_text('\n'.join(table)+'\n',encoding='utf-8')

if __name__=='__main__':
    make_figures()
