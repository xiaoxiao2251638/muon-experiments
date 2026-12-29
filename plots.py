"""Recreate Figs. 4, 5, 6, 7 and the supplementary paired plot using the supplied CSVs and polynomial coefficients.
Requires a Chinese font (SimSun, Noto Serif CJK SC, or FandolSong).
Run in a working copy of the source package. The two TikZ figures are in the TeX source.
"""
from pathlib import Path
import os
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator, MultipleLocator, FuncFormatter
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
def face(names):
    for n in names:
        try:
            fm.findfont(n, fallback_to_default=False)
            return n
        except ValueError:
            continue
    raise RuntimeError('Missing font. Install one of ' + ', '.join(names))
LATIN = face(["Times New Roman", "STIXGeneral"])
CJK = face([os.getenv("MUON_CJK","SimSun"),"Noto Serif CJK SC","Source Han Serif SC","FandolSong"])
# Final size on paper is 155.6 mm. Sizes below are in typographic points.
W=155.6/25.4
INK,BLUE,TEAL,RED,GRAY="#19242E","#244F88","#006F64","#A0402D","#575F69"
STYLE={'font.family':[LATIN,CJK],'mathtext.fontset':'stix','font.size':9.3,'pdf.fonttype':42,
       'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#222222',
       'axes.linewidth':.65,'axes.labelsize':9.4,'axes.labelcolor':INK,'text.color':INK,
       'xtick.color':INK,'ytick.color':INK,'xtick.labelsize':8.9,'ytick.labelsize':8.9,
       'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3.0,'ytick.major.size':3.0,
       'xtick.major.pad':3.5,'ytick.major.pad':3.6,'xtick.minor.size':1.7,'ytick.minor.size':1.7,
       'xtick.major.width':.65,'ytick.major.width':.65,'axes.labelpad':3.5,
       'legend.frameon':False,'legend.fontsize':9.0,'lines.solid_capstyle':'round',
       'lines.linewidth':1.18,'axes.unicode_minus':True,'path.simplify':False}
def table(name):
    return pd.read_csv(ROOT/(name+'.csv'))
def save(f,name):
    f.savefig(ROOT/(name+'.pdf'),metadata={'Title':name, 'CreationDate':None},facecolor='white')
    plt.close(f)
def panel(a,letter,t,dx=0,dy=1.065):
    a.text(dx,dy,'('+letter+')  '+t,transform=a.transAxes,va='bottom',ha='left',fontsize=9.55)
def legend(f,handles,y=.992,cols=None,**kw):
    f.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,y),
             ncol=cols or len(handles),columnspacing=1.6,handletextpad=.55,
             handlelength=2.45,borderaxespad=0,borderpad=.24,**kw)
def logx(a,values):
    a.set_xscale('log')
    a.xaxis.set_major_locator(FixedLocator(values))
    a.xaxis.set_major_formatter(LogFormatterMathtext())
    a.xaxis.set_minor_locator(NullLocator())
def axis(f,left,bottom,width,height):
    # Physical positions in points, so panels keep the same height and baselines.
    return f.add_axes([left/(W*72),bottom/(f.get_figheight()*72),width/(W*72),height/(f.get_figheight()*72)])
METHODS=[
 ('NS3',GRAY,(0,(4,2)),'^','经典三次迭代'),
 ('Jordan',RED,(0,(5,1.6,1.1,1.6)),'s','Jordan 五次迭代'),
 ('PE',BLUE,'-','o','Polar Express')]
def polyhandles(markers=True):
    return [Line2D([],[],color=c,ls=ls,marker=s if markers else None,
            markerfacecolor='white',ms=3.5,markeredgewidth=.83,label=name) for _,c,ls,s,name in METHODS]
def transfer():
    # Read only the literal definition of pe, not the benchmark code. No run or CSV changes.
    import ast
    src=ast.parse((ROOT/'spectrum.py').read_text(encoding='utf-8-sig'))
    arr=next(a for a in src.body if isinstance(a,ast.Assign) and getattr(a.targets[0],'id','')=='pe')
    pe=np.array(ast.literal_eval(arr.value.args[0]))
    assert pe.shape==(8,3)
    pe[:-1]/=1.01**np.array([1,3,5])
    f=plt.figure(figsize=(W,178/72))
    axes=[axis(f,35,35,176,103),axis(f,255,35,176,103)]
    s=np.geomspace(1e-4,.1,2400)
    for i,(ax,k) in enumerate(zip(axes,[3,5])):
        ax.axhline(1,ls=(0,(1.1,1.8)),color='#737B83',lw=.7,zorder=0)
        for method,color,style,_,label in METHODS:
            y=s.copy()
            for j in range(k):
                a,b,c={'NS3':(1.5,-.5,0),'Jordan':(3.4445,-4.775,2.0315),'PE':pe[j]}[method]
                y=y*(a+y*y*(b+c*y*y))
            assert np.isfinite(y).all() and y.max()<2.0 and y.min()>=0
            ax.plot(s,y,color=color,ls=style,lw=1.08)
        logx(ax,10.**np.arange(-4,0))
        ax.set(xlim=(1e-4,.1),ylim=(0,2),yticks=[0,.5,1.0,1.5,2.0],xlabel=r'归一化奇异值')
        ax.set_ylabel(r'$s_K$',labelpad=3)
        panel(ax,'ab'[i],r'$K='+str(k)+'$')
    legend(f,polyhandles(False))
    save(f,'transfer')

def precision():
    d=table('matrix')
    assert len(d)==1728
    m=d.query("m==32 and n==32 and spectrum=='log'")
    f=plt.figure(figsize=(W,187/72))
    a=axis(f,39,37,102,107)
    b=axis(f,186,37,102,107)
    c=axis(f,332,37,101,107)
    for method,col,sty,sym,_ in METHODS:
        sub=m[m.method==method]
        z=sub[sub.kappa==10000].sort_values('k')
        w=sub[sub.k==5].sort_values('kappa')
        cost=z[z.products<=30]
        assert z.rel.min()>0 and (z.products==z.k*(2 if method=='NS3' else 3)).all()
        for ax,x,y in ((a,z.k,z.rel),(b,cost.products,cost.rel),(c,w.kappa,w.rel)):
            ax.plot(x,y,marker=sym,color=col,ls=sty,mfc='white',mew=.78,ms=3.0,lw=1.0)
    a.set_yscale('log')
    a.set(xticks=[1,4,8,12,16],xlim=(.25,16.75),ylim=(4e-15,4),xlabel=r'迭代轮数')
    a.yaxis.set_major_locator(FixedLocator(10.**np.array([0,-4,-8,-12])))
    a.yaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_formatter(LogFormatterMathtext())
    b.set(xlim=(0,31.5),xticks=[0,10,20,30],xlabel='主要矩阵乘法次数')
    logx(c,[1e1,1e2,1e3,1e4,1e5,1e6])
    c.set(xlim=(6,1.6e6),xlabel=r'矩阵条件数')
    for ax in [b,c]:
        ax.set(ylim=(-.035,1.00),yticks=[0,.25,.5,.75,1])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
    for ax,lbl,title in [(a,'a',r'$\kappa=10^4$'),(b,'b',r'$\kappa=10^4$'),(c,'c',r'$K=5$')]:
        panel(ax,lbl,title)
        ax.set_ylabel(r'$e_F$',rotation=90,labelpad=1.0,fontsize=10)
    legend(f,polyhandles())
    save(f,'errors')

def learning():
    raw=table('curves')
    df=raw.query('k!=3 and step>0').pivot(index=['step','seed'],columns='method',values='val')
    assert df.shape==(60,4) and not df.isna().any().any()
    f=plt.figure(figsize=(W,198/72))
    a=axis(f,38,34,166,122)
    b=axis(f,261,34,169,122)
    names=[('AdamW',GRAY,(0,(5,2)),'AdamW'),('Muon',BLUE,'-','Muon'),
           ('NorMuon',TEAL,(0,(4,1.3,1,1.3)),'NorMuon'),('Muon2',RED,(0,(1.3,1.2)),r'Muon$^2$')]
    handles=[]
    diffhandles=[]
    b.axhline(0,color='#38414B',lw=.69,zorder=1)
    for key,col,sty,label in names:
        for ax in [a,b] if key in ('NorMuon','Muon2') else [a]:
            z=df[key] if ax==a else df[key]-df.Muon
            t=z.unstack('seed')
            assert t.shape==(12,5)
            x=t.index.to_numpy()
            mean=t.mean(axis=1).to_numpy()
            sd=t.std(axis=1,ddof=1).to_numpy()
            ax.fill_between(x,mean-sd,mean+sd,edgecolor='none',alpha=.13,color=col,zorder=0)
            ln,=ax.plot(x,mean,color=col,ls=sty,label=label,lw=1.35)
            if ax==a:handles.append(ln)
            else:
                marker = 'o' if key=='NorMuon' else 's'
                ax.plot(x[1::2],mean[1::2],color=col,ls='none',marker=marker,mfc='white',ms=3.3,mew=.85)
                diffhandles.append(Line2D([], [], color=col, ls=sty, marker=marker, mfc='white',
                                          ms=3.3, mew=.85, label=label + r' $-$ Muon'))
    for ax in [a,b]: ax.set(xlim=(42,610),xticks=[50,200,400,600],xlabel='参数更新步数')
    a.set(yticks=[2.2,2.4,2.6,2.8],ylabel='交叉熵（nat / 字符）')
    b.set_ylabel(r'交叉熵差（nat / 字符）',labelpad=3)
    b.yaxis.set_major_locator(MultipleLocator(.01))
    panel(a,'a','验证集交叉熵')
    panel(b,'b','相对五轮 Muon 的配对差')
    for pos,items in ((.259,handles),(.769,diffhandles)):
        f.legend(handles=items, ncol=len(items), loc='upper center', bbox_to_anchor=(pos,.997),
                 fontsize=8.6, handlelength=1.65 if items is handles else 2.2,
                 handletextpad=.33, columnspacing=.75, borderpad=.3,borderaxespad=0)
    save(f,'loss')

def diagnostics():
    d=table('diag').query('k==5').copy()
    d['kind']=d.layer%4
    assert len(d)==1440
    z=d[d.method=='NorMuon'].groupby('kind')[['before_cv','after_cv']].mean()
    r=d.groupby(['method','kind','seed']).stable_rank.mean().unstack('seed')
    f=plt.figure(figsize=(W,228/72))
    a=axis(f,59,34,150,153)
    b=axis(f,277,34,151,153)
    yy=np.arange(3,-1,-1)
    for ax in (a,b):
        ax.set(yticks=yy,yticklabels=['QKV 投影','注意力输出','前馈升维','前馈降维'],ylim=(-.50,3.5))
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=6)
        for yi in yy:
            ax.axhline(yi,lw=.45,color='#D4D8DC',zorder=0)
    for i,y in enumerate(yy):
        a.plot(z.loc[i,:].values,[y+.094,y-.094],color='#555E68',lw=1.05,zorder=1)
    for name,symbol,col,fc,scale,key in [('调整前','o',GRAY,'white',4.8,'before_cv'),('调整后','D',TEAL,TEAL,3.8,'after_cv')]:
        a.plot(z[key],yy+(.094 if key=="before_cv" else -.094),ls='none',marker=symbol,mew=1.0,ms=scale,mfc=fc,mec=col,label=name,zorder=3)
    # Each small point is the mean over all sampled steps and both blocks for a single seed.
    for method,col,marker,off,label in [('Muon',BLUE,'o',.227,'Muon'),('Muon2',RED,'s',-.227,r'Muon$^2$')]:
        for i,y in enumerate(yy):
            x=r.loc[(method,i)].values
            assert x.shape==(5,)
            b.scatter(x,y+off+np.linspace(-.18,.18,5),s=7.6,marker=marker,lw=.69,
                edgecolor=col,facecolor='white',zorder=3)
            b.plot([x.mean()],[y+off],marker='|',ms=16.0,mew=1.0,color=col,
                   ls='none',zorder=2,label=label if i==0 else None)
    a.set(ylim=(-.55,3.55),xlim=(0,.202),xticks=[0,.05,.10,.15,.20],xlabel=r'行范数变异系数')
    b.set(ylim=(-.55,3.55),xlim=(3,8.4),xticks=[3,4,5,6,7,8],xlabel=r'稳定秩')
    for ax,letter,title in [(a,'a','NorMuon 行归一化'),(b,'b','正交化输入的稳定秩')]:
        panel(ax,letter,title,dx=-.345,dy=1.17)
    a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.47,1.013),borderpad=0,borderaxespad=0,
             handlelength=1.0,columnspacing=1.7,handletextpad=.45)
    b.legend(handles=[Line2D([],[],marker=sy,color=c,ms=4,ls='none',mfc='white',mew=.86,label=t)
               for c,sy,t in [(BLUE,'o','Muon'),(RED,'s',r'Muon$^2$')]],
             ncol=2,loc='lower center',bbox_to_anchor=(.44,1.013),borderpad=0,borderaxespad=0,
             handlelength=1.0,columnspacing=1.7,handletextpad=.45)
    save(f,'metrics')
def paired():
    raw=table('results')
    u=raw.pivot(index='seed',columns=['method','k'],values='test').sort_index()
    assert list(u.index)==[11,29,47,61,83]
    pairs=[(('NorMuon',5),('Muon',5),r'NorMuon$_5$ $-$ Muon$_5$'),
           (('Muon',3),('Muon',5),r'Muon$_3$ $-$ Muon$_5$'),
           (('Muon2',3),('Muon2',5),r'Muon$^2_3$ $-$ Muon$^2_5$')]
    f=plt.figure(figsize=(W,132/72))
    a=axis(f,98,32,330,79)
    a.spines['left'].set_visible(False)
    a.set(xlim=(-.016,.0315),ylim=(-.48,2.48),yticks=[2,1,0],
          yticklabels=[p[2] for p in pairs],xticks=[-.01,0,.01,.02,.03],
          xlabel=r'测试交叉熵配对差（nat / 字符）')
    a.tick_params(axis='y',length=0,pad=5)
    a.axvline(0,lw=.83,color=INK,ls=(0,(3,1.7)),zorder=1)
    for row,(ka,kb,_) in enumerate(pairs):
        vals=u[ka]-u[kb]
        y=2-row
        a.axhline(y,lw=.45,color='#D8DBDE',zorder=0)
        for sy,dy,(seed,v) in zip(['o','s','^','v','P'],[.14,-.11,.10,-.15,.11],vals.items()):
            a.plot(v,y+dy,ls='none',marker=sy,mec=BLUE,mfc='white',ms=4.3,mew=.89,
                label=str(seed) if row==0 else None,zorder=2)
        a.plot(vals.mean(),y,ls='none',marker='D',color=RED,ms=4.5,mec=RED,
               label='均值' if row==0 else None,zorder=4)
    a.legend(loc='lower center',ncol=6,bbox_to_anchor=(.465,1.04),columnspacing=1.32,
             handlelength=1,handletextpad=.35,borderaxespad=0,borderpad=0)
    a.text(.075,1.108,'随机种子',ha='right',va='center',fontsize=9,transform=a.transAxes)
    save(f,'paired')

if __name__=='__main__':
    with mpl.rc_context(STYLE):
        for draw in (transfer,precision,learning,diagnostics,paired):
            draw()
            print(draw.__name__, 'OK')

