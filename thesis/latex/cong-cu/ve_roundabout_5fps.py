"""Draw RoundaboutHD HOTA/IDSW from the verified thesis evidence JSON."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,MaxNLocator

def number(v,d=0):return f'{v:,.{d}f}'.replace(',',' ').replace('.',',')

def main():
    root=Path(__file__).resolve().parents[1]
    scores=json.loads((root/'tai-lieu/roundabout-5fps.json').read_text(encoding='utf8'))['scores']
    plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(8.2,2.9),layout='constrained');evidence=[]
    for ax,metric in zip(axs,['HOTA','IDSW']):
        vals=[scores[k][metric]*(100 if metric=='HOTA' else 1) for k in ['kf','ekf','ukf','pf']]
        upper=60 if metric=='HOTA' else 1300
        bars=ax.bar(['KF','EKF','UKF','PF'],vals,color=['#555555','#277da8','#d98224','#48966f'],width=.62)
        ax.set(title=metric+' trên RoundaboutHD',ylabel='HOTA (%) - cao hơn tốt hơn' if metric=='HOTA' else 'IDSW - thấp hơn tốt hơn',ylim=(0,upper))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True));ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:number(v)))
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,v+upper*.022,number(v,2 if metric=='HOTA' else 0),ha='center',fontsize=11)
        heights=[b.get_height() for b in bars];assert vals==heights
        evidence.append(dict(metric=metric,values=vals,bar_heights=heights))
    for ext in ['pdf','png']:fig.savefig(root/'hinh'/f'ket-qua-roundabout-5fps.{ext}',dpi=200,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
    print(json.dumps(dict(status='PASS',panels=evidence)))

if __name__=='__main__':main()
