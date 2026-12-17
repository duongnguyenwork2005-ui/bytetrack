"""Reproduce the two thesis comparison plots from verified saved scores."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,MaxNLocator

def number(v,dp=0):return f'{v:,.{dp}f}'.replace(',',' ').replace('.',',')
def main():
    root=Path(__file__).resolve().parents[1]
    data=json.loads((root/'tai-lieu/doi-chung-sort.json').read_text(encoding='utf8'))
    keys=['sort','kf_r0','kf','ekf','ukf','pf'];names=['SORT','KF R0\n(0,25)','KF R(c)\n(0,10)','EKF\n(0,10)','UKF\n(0,10)','PF\n(0,10)']
    colors=['#8d6e9c','#a39c90','#555555','#277da8','#d98224','#48966f']
    plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    audit={}
    for metric,stem in [('HOTA','ket-qua-full-common-sort'),('IDSW','ket-qua-full-common-idsw-sort')]:
        fig,axs=plt.subplots(1,2,figsize=(8.2,3.1),layout='constrained');panels=[]
        for ax,ds,title in zip(axs,['bdd','ua'],['BDD test200','UA test40']):
            scores=data['datasets'][ds]['scores'];vals=[float(scores[k][metric])*(100 if metric=='HOTA' else 1) for k in keys]
            upper=70 if metric=='HOTA' else float(np.ceil(max(vals)*1.2/500)*500)
            bars=ax.bar(names,vals,color=colors,width=.65)
            ax.set(title=title,ylabel=metric+(' (%) - cao hơn tốt hơn' if metric=='HOTA' else ' - thấp hơn tốt hơn'),ylim=(0,upper))
            ax.tick_params(axis='x',labelsize=9);ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True));ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:number(v)))
            ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
            for bar,v in zip(bars,vals):
                dp=2 if metric=='HOTA' or not v.is_integer() else 0
                ax.text(bar.get_x()+bar.get_width()/2,v+upper*.025,number(v,dp),ha='center',fontsize=9)
            heights=[float(b.get_height()) for b in bars];assert heights==vals
            panels.append(dict(dataset=ds,metric=metric,keys=keys,values=vals,bar_heights=heights))
        for ext in ['pdf','png']:fig.savefig(root/'hinh'/(stem+'.'+ext),dpi=200,bbox_inches='tight',pad_inches=.025)
        plt.close(fig);audit[metric]=panels
    print(json.dumps(dict(status='PASS',plots=audit)))
if __name__=='__main__':main()
