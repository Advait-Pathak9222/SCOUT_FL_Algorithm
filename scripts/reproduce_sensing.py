"""Run with python reproduce_sensing.py PATH_TO_DOWNLOADED_REVIEW_ZIP [output_directory]. Reads saved data only."""
import sys,io,zipfile,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
out=Path(sys.argv[2] if len(sys.argv)>2 else '.')
out.mkdir(exist_ok=True,parents=True)
a=zipfile.ZipFile(sys.argv[1])
b=zipfile.ZipFile(io.BytesIO(a.read('SCOUT_FL_code_and_data.zip')))
def rows(f):return list(csv.DictReader(io.StringIO(a.read('results/'+f+'.csv').decode())))
phy=[r for r in rows('summaries/physical_layer_results') if not r['sweep_label'].startswith('C_sensing_clutter=')]
camp=rows('summaries/campaign_results')
meta=rows('metadata/configuration_mapping')
keep={r['sweep_label'] for r in meta if r['campaign']=='tccn_phy' and r['is_distinct_representative']=='1' and not r['sweep_label'].startswith('C_sensing_clutter=')}
assert len(keep)==18 and len(phy)==147
def save(n,rs):
 with (out/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rs[0].keys());w.writeheader();w.writerows(rs)
summary=[]
for k in sorted({r['method'] for r in phy}):
 data=[r for r in phy if r['sweep_label'] in keep and r['method']==k]
 assert len(data)==18
 vals=[float(r['acc_final_mean_pct']) for r in data]
 summary.append(dict(method=k,n=len(data),accuracy=np.mean(vals),sd=np.std(vals,ddof=1),mean_mse=np.mean([float(r['mse_mean_pooled']) for r in data])))
 print(k,*[round(v,7) for v in list(summary[-1].values())[2:]])
save('phy_included.csv',[dict(**r,representative=int(r['sweep_label'] in keep)) for r in phy])
save('phy_aggregate.csv',summary)
soft,hard,coll='scout_v2','scout_greedy','collabsensefed'
def raw(path,k=soft):
 runs=[json.loads(b.read(f'results/runs/{path}/{k}__seed{s}.json')) for s in range(5)]
 assert all(t['complete'] and len(t['rounds'])==150 for t in runs)
 return [u for t in runs for u in t['rounds']]
def v(z,key):return np.array([u[key] for u in z])
base=raw('tccn_main/base')
samples=[]
for k in (soft,hard):
 ref=raw('tccn_main/base',k)
 for xi in ['0.0','0.001','0.005','0.01','0.05','0.1']:
  z=raw('tccn_phy/C_sensing_echo_leakage='+xi,k)
  assert all(u['selected']==w['selected'] and u['crb']==w['crb'] for u,w in zip(z,ref))
  ratio=v(z,'crb_coupled')/v(z,'crb')
  samples.append(dict(method=k,xi=xi,n=len(z),coupled_median=np.median(v(z,'crb_coupled')),median_ratio=np.median(ratio),min_ratio=min(ratio),strict_count=int(sum(ratio>1))))
  if xi in ['0.0','0.1']:print(samples[-1])
save('paired_leakage.csv',samples)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':7,'axes.labelsize':7,'axes.titlesize':7.4,'xtick.labelsize':6.2,'ytick.labelsize':6.2,'legend.fontsize':5.6,'axes.linewidth':.65,'pdf.fonttype':42,'axes.axisbelow':True})
labels=['SCOUT-FL','Hard gate','Collab','Asaad','CRB-Only']
def figure(titles):
 fig,axs=plt.subplots(1,4,figsize=(7.2,1.78))
 fig.subplots_adjust(left=.066,right=.994,wspace=.415,top=.855,bottom=.235)
 for i,ax in enumerate(axs):
  ax.set_title('('+chr(97+i)+') '+titles[i],loc='left',weight='bold',pad=4)
  ax.tick_params(length=2,pad=2);ax.grid(axis='y',color='#dde2e7',lw=.45)
 return fig,axs
def line(ax,x,y,i=0,**kw):
 ax.plot(x,y,color=['#075d92','#218779','#7958a2','#d87e07','#b34331'][i],marker=['D','s','o','v','^'][i],ms=3,lw=1.1,label=(['Soft','Hard','Collab'][i]),ls=['-','--','-','-.',':'][i],**kw)
def lab(ax,x,y,leg=False):
 ax.set_xlabel(x,labelpad=1);ax.set_ylabel(y,labelpad=1)
 if leg:ax.legend(loc=leg,framealpha=.92,borderpad=.28,labelspacing=.2,handlelength=1.5)
def series(prefix,k,key):
 field='campaign_label' if prefix=='B_wireless_snr' else 'sweep_label'
 return sorted((r[field].split('=')[1],float(r[key])) for r in (camp if field=='campaign_label' else phy) if r['method']==k and r[field].startswith(prefix+'='))
fig,(aa,ab,ac,ad)=figure(['Dual price','Budget sensitivity','Echo leakage','Power backoff'])
for i,z in enumerate([base,raw('adapt_eps/base')]):
 y=v(z,'dual_mse').reshape(5,150).mean(0)
 aa.plot(range(4,148),np.convolve(y,np.ones(7)/7,'valid'),color=['#075d92','#cf7100'][i],ls=['-','--'][i],lw=1,label=['Fixed','Stepped'][i])
aa.axvline(75.5,color='gray',lw=.6,ls=':');aa.set_ylim(0,.72);lab(aa,'Completed rounds','Price after update','lower right')
for i,k in enumerate([soft,hard]):
 vals=[]
 for e in ['0.000179','0.000358','0.000715','0.00143','0.00286']:
  z=raw('eps_'+e+'/base',k);vals.append(100*np.mean(v(z,'agg_mse')>v(z,'mse_eps')))
 print('budget',vals)
 line(ab,range(5),vals,i)
ab.set_xticks(range(5),['1.79','3.58','7.15','14.3','28.6']);lab(ab,r'Budget ($\times 10^{-4}$)','Violations (%)','upper right')
for i,k in enumerate([soft,hard,coll]):
 data=sorted((float(x),y) for x,y in series('C_sensing_echo_leakage',k,'crb_coup_med_pooled'))
 line(ac,*zip(*data),i)
ac.set_ylim(0,3.6);lab(ac,r'Leakage $\xi$',r'Median CRB (m$^2$)','upper left')
x=v(base,'crb');y=v(base,'crb_coupled')
print('scatter',min(x),max(x),min(y),max(y))
ad.scatter(x,y,s=3,alpha=.45,linewidth=0,color='#075d92')
ad.plot([min(x),max(x)],[min(x),max(x)],'--',color='#b34331',lw=.9,label='Equal CRB')
ad.set_yscale('log');ad.set_xticks([.04,.08,.12,.16]);lab(ad,r'Full-power CRB (m$^2$)',r'Coupled CRB (m$^2$)','upper left')
fig.savefig(out/'scout_control.pdf',metadata={'Creator':'SCOUT-FL','CreationDate':None})
fig,(aa,ab,ac,ad)=figure(['Transmit power','Interference','Bandwidth','Budget violations'])
for i,k in enumerate([soft,hard,coll]):
 data=sorted((float(x),y) for x,y in series('B_wireless_snr',k,'acc_final_mean_pct'))
 line(aa,*zip(*data),i)
aa.set_xticks([-35,-25,-15,-5,0]);aa.set_ylim(24,58);lab(aa,r'Power cap (dBm)','Accuracy (%)')
aa.legend(framealpha=.95,loc='lower center',ncol=3,columnspacing=.45,handlelength=1.3,borderpad=.2,labelspacing=.1)
for i,k in enumerate([soft,hard,coll]):
 data=dict(series('B_wireless_interference',k,'acc_final_mean_pct'))
 line(ab,range(6),[data[s] for s in ['None','-120','-115','-110','-105','-100']],i)
 for ax,key in [(ac,'acc_final_mean_pct'),(ad,'viol_pct')]:
  data=sorted((float(x)/1e6,y) for x,y in series('B_wireless_bandwidth',k,key))
  print(k,key,data)
  line(ax,range(5),[y for x,y in data],i)
  ax.set_xticks(range(5),['0.25','0.5','1','2','4'])
ab.set_xticks(range(6),['Off','−13','−8','−3','2','7']);lab(ab,'INR (dB)','Accuracy (%)')
lab(ac,'Bandwidth (MHz)','Accuracy (%)','lower left')
lab(ad,'Bandwidth (MHz)','Violations (%)'); ad.set_ylim(-3,105)
fig.savefig(out/'scout_radio.pdf',metadata={'Creator':'SCOUT-FL','CreationDate':None})
