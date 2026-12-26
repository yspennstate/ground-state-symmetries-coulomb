"""Generate all plotted series and ten vector figures. Run with Python 3."""
import os
from pathlib import Path
import math
import csv
root = Path(__file__).resolve().parents[1]
os.chdir(root)
for folder in ('data','figures','build'):
    Path(folder).mkdir(exist_ok=True)
os.environ.update(MPLBACKEND='Agg', MPLCONFIGDIR=str(root/'build'/'mpl'),
                  OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
import numpy as np
from scipy.optimize import brentq, minimize_scalar
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({'font.size':10, 'font.family':'DejaVu Serif',
   'axes.spines.top':False,'axes.spines.right':False, 'axes.linewidth':.65,
   'axes.edgecolor':'#778089','mathtext.fontset':'dejavuserif','axes.labelsize':10,
   'xtick.labelsize':9,'ytick.labelsize':9, 'lines.linewidth':1.9,
   'legend.fontsize':9, 'legend.frameon':False,'pdf.fonttype':42})
navy,red,green,gray='#153f64','#b54920','#00786e','#667381'
def chart():
    f,a=plt.subplots(figsize=(6.25,2.48),layout='constrained')
    a.set_axisbelow(True)
    a.grid(axis='y',lw=.55,color='#d8dde2')
    a.tick_params(width=.5,length=3)
    return a
def save(i,a,x,y):
    a.set_xlabel(x)
    a.set_ylabel(y)
    a.figure.savefig('figures/f%02d.pdf'%i,metadata={'CreationDate':None,'Creator':'Numerical plots'})
    plt.close(a.figure)
def tab(name,header,rows):
    with open('data/'+name+'.csv','w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(header.split())
        writer.writerows(rows)

# Two opposite spins in individually scaled 1s orbitals
def E(Z,z):
    return -(Z-(1-z)*(5-z)/16)**2/(1+z)
def sep(Z):
    return (1+np.sqrt(np.maximum(0,52-48*Z)))/3
def diff(Z):
    return E(Z,sep(Z))-E(Z,0)
zc=brentq(diff,1.001,13/12)
print('Trial crossing',zc)
Z=np.linspace(1.001,13/12,240)
a=chart()
a.axhline(0,c=gray,lw=.85)
a.plot(Z,diff(Z)*1000,c=navy)
a.scatter(zc,0,s=24,c=red,zorder=3)
a.annotate('Trial crossing at %.5f'%zc,(zc,0),xytext=(1.044,-19),
           arrowprops={'arrowstyle':'-','color':red,'shrinkB':4})
save(1,a,'Nuclear charge  '+r'$Z$',r'Energy gap  $\times\,10^3$')
z=np.linspace(0,1,251)
a=chart()
series=[]
for charge,col,style in [(1.052,navy,'-'),(zc,green,'--'),(1.095,red,'-.')]:
    e=(E(charge,z)-E(charge,0))*1000
    series.append(e)
    a.plot(z,e,c=col,ls=style,label=r'$Z=%.5f$'%charge)
a.legend(loc='upper left',ncol=3,columnspacing=1.1)
save(2,a,'Squared exponent contrast  '+r'$z$',r'$10^3$ times excess energy')
tab('atomic_branches','charge contrast_squared equal_energy unequal_energy',
    zip(Z,sep(Z),E(Z,0),E(Z,sep(Z))))
tab('atomic_sections','z Z1.052 crossing_%.11f Z1.095'%zc,zip(z,*series))

# A linear four-level system. Core to upper coupling contributes 1/5.
# W links the first shell vector only to the core, the second only to the upper.
H=np.diag([-2.,0.,0.,3.])
W=np.array([[0.,1.,0.,1.],[1.,0.,0.,0.],[0.,0.,0.,1.],[1.,0.,1.,0.]])
t=np.geomspace(.002,.5,121)
d=np.linalg.eigvalsh(H+t[:,None,None]*W)
gain=(-2-d[:,0]-d[:,1])/t**2
limit=1/2+1/3+1/5
a=chart()
a.axhline(limit,c=red,ls='--',label=r'Shell limit  $31/30$')
a.plot(t,gain,c=navy,label='Two lowest eigenvalues')
a.legend(loc='lower left')
save(3,a,r'Coupling  $t$',r'Energy gain divided by $t^2$')
tab('spectral','t e1 e2 e3 e4 gain_scaled limit',zip(t,*d.T,gain,t*0+limit))
assert abs(gain[0]-limit)<1e-5

# Maximize the relative comparison envelope after rescaling x^2 = b u.
b=np.geomspace(.0001,.7,101)
series=[]
a=chart()
for l,col,ls in [(2,navy,'-'),(4,green,'--'),(6,red,'-.')]:
    def ratio(v):
        def obj(u):
            return u**(l-1)*((1+math.sqrt(1-v*u))/2-u)
        return -minimize_scalar(lambda u:-obj(u),bounds=(0.,1.),method='bounded',
                options={'xatol':1.e-12}).fun / ((l-1)**(l-1)/l**l)
    arr=np.array([ratio(v) for v in b])
    series.append(arr)
    a.plot(b,arr,c=col,ls=ls,label=r'$\ell=%d$'%l)
a.set_ylim(.19,1.04)
a.legend(loc='lower left',ncol=3)
save(4,a,r'Envelope parameter  $b$',r'$-M(b)/(c_\ell b^\ell)$')
tab('envelopes','b ratio2 ratio4 ratio6',zip(b,*series))

# Fourier quadrature on one period; exchange remainder evaluated in symmetric pairs.
cosine=np.cos(2*np.pi*np.arange(1024)/1024)
def exchange(h,N):
    return np.mean(N**(4/3)*np.expm1((4/3)*np.log1p(h/N))-(4/3)*N**(1/3)*h)
def lin(N,m=1):
    return 9*N**(2/3)/(8*m)
A=np.linspace(.005,1,200)
a=chart()
series=[]
for N,col,ls in [(2,navy,'-'),(3,green,'--'),(5,red,'-.')]:
    Bs=np.array([exchange(x*cosine,N) for x in A])
    ratios=A*A/(8*Bs*lin(N))
    series.append(ratios)
    a.plot(A,100*(1-ratios),ls=ls,c=col,label=r'$N=%d$'%N)
a.legend(loc='upper left',ncol=3)
save(5,a,r'Cosine amplitude  $A$',r'Below $\alpha_{\rm lin}$  (%)')
tab('cosine_ratios','A ratio2 ratio3 ratio5',zip(A,*series))
a=chart()
cross=series[0][-1]
print('Cosine ratio to Hessian',cross)
Bs=np.array([exchange(x*cosine,2) for x in A])
out=[]
for frac,col,ls in [(2*cross-1,navy,'-'),(cross,green,'--'),((1+cross)/2,red,'-.')]:
    val=1e3*(A*A/8-frac*lin(2)*Bs)
    a.plot(A,val,ls=ls,c=col,label='%.5f'%frac)
    out.append(val)
a.axhline(0,c=gray,lw=.7)
a.legend(loc='upper left',title=r'$\alpha/\alpha_{\rm lin}$',ncol=2)
save(6,a,r'Cosine amplitude  $A$',r'$10^3(J-\alpha B)$')
tab('cosine_energy','A below_%.10f tie_%.10f above_%.10f'%(2*cross-1,cross,(1+cross)/2),zip(A,*out))

# Tilt the filled constant orbital; the other orbital is sqrt(2) cos(2 pi x).
def bound(t,w):
    a1=1+2**1.5*w/(1+w*w)
    a2=w*w/(1+w*w)
    h=a1*cosine+a2*(2*cosine**2-1)
    return (4*a2/t+a1*a1/8+a2*a2/32)/exchange(h,2)
tt=np.linspace(.025,2,80)
fixed=bound(1,0)
opt=[minimize_scalar(lambda w:bound(v,w),bounds=(0.,.5),method='bounded',
           options={'xatol':1.e-11}) for v in tt]
a=chart()
a.axhline(fixed,ls='--',c=red,label='Bare cosine')
a.plot(tt,[o.fun for o in opt],c=navy,label='Tilted core')
a.legend(loc='lower left')
a.ticklabel_format(axis='y',useOffset=False)
save(7,a,r'Coupling  $t$',r'Upper bound on $\alpha_c(t)$')
tab('trial_bounds','t tilt bare tilted',[(v,o.x,fixed,o.fun) for v,o in zip(tt,opt)])
assert max(o.fun for o in opt)<fixed

# Count all integer triples by convolution; certify every sign by integer bounds.
cap=1100
f=np.zeros(cap+1,dtype=np.int64)
f[np.arange(1,math.isqrt(cap)+1)**2]=2
f[0]=1
mult=np.convolve(np.convolve(f,f)[:cap+1],f)[:cap+1]
m=np.flatnonzero(mult)[1:]
U=mult.cumsum()[m]
L=U-mult[m]
V=(4*np.pi/3)*m**1.5
def witness(k,lo,hi):
    if (3*113*lo)**2>(4*355)**2*k**3:return 'uniform'
    if (3*106*hi)**2<(4*333)**2*k**3:return 'broken'
    return 'undecided'
tags=[witness(int(k),int(lo),int(hi)) for k,lo,hi in zip(m,L,U)]
tab('counts','m L U volume condition',zip(m,L,U,V,tags))
assert list(U[:4])==[7,19,27,33]
assert all((hi-lo)%2==0 for hi,lo in zip(U,L))
print({x:tags.count(x) for x in set(tags)})
a=chart()
sel=m<=45
a.vlines(m[sel],(L-V)[sel],(U-V)[sel],colors=gray,lw=1.4,zorder=2)
a.scatter(m[sel],(U-V)[sel],s=14,marker='o',c=red,label=r'$U_m-V_m$',zorder=3)
a.scatter(m[sel],(L-V)[sel],s=14,marker='s',c=navy,label=r'$L_m-V_m$',zorder=3)
a.axhline(0,c='black',lw=.95)
a.legend(ncol=2,loc='lower left')
a.set_ylim(min((L-V)[sel])-22,max((U-V)[sel])+6)
save(8,a,r'Squared radius  $m$',r'Count minus volume')
a=chart()
for bounds,tag,col,idx in [((480,485),'broken',red,0),((990,996),'uniform',navy,7)]:
    ix=(m>=bounds[0])&(m<=bounds[1])
    assert sum(ix)==6 and all(t==tag for t in np.array(tags)[ix])
    xx=idx+np.arange(6)
    lo=((L-V)/np.sqrt(m))[ix]
    hi=((U-V)/np.sqrt(m))[ix]
    a.vlines(xx,lo,hi,color=col,lw=4)
    a.scatter(xx,hi,marker='_',color=col,s=70)
    a.scatter(xx,lo,marker='_',color=col,s=70)
    a.set_xticks(xx,m[ix]) if idx==0 else a.set_xticks(np.r_[np.arange(6),xx],np.r_[np.arange(480,486),m[ix]])
a.axhline(0,c='black',lw=.9)
save(9,a,r'Consecutive shell indices within each block',r'Excess divided by $\sqrt{m}$')
a=chart()
for tag,style,col,mark,label in [('broken','-',red,'o','Nonuniform'),('uniform','--',navy,'s','Uniform at weak coupling')]:
    vals=np.cumsum(np.array(tags)==tag)
    a.plot(m,vals,c=col,ls=style,label=label,marker=mark,markevery=100,ms=3)
a.legend(loc='upper left')
save(10,a,r'Largest squared radius  $m$',r'Shells classified')
