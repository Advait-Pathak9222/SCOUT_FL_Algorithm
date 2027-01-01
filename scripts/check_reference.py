import numpy as np,sys,io,zipfile,json
a=zipfile.ZipFile(sys.argv[1])
b=zipfile.ZipFile(io.BytesIO(a.read('SCOUT_FL_code_and_data.zip')))
def geometric(seed,m=3,k=.05,p=-15,clutter=0):
 rng=np.random.default_rng(seed)
 angles=2*np.pi*np.arange(5)/5
 radii=np.linspace(.12,.45,5)*100
 centers=50+np.stack([radii*np.cos(angles),radii*np.sin(angles)],axis=1)
 c=np.clip(centers[np.arange(100)%5]+3*rng.standard_normal((100,2)),0,100)
 t=np.clip(50+8*rng.standard_normal((m,2)),0,100)
 rcs=rng.normal(1,.3,size=m).clip(1e-3)
 delta=t[None,:,:]-c[:,None,:];d=np.linalg.norm(delta,axis=2)
 u=delta/d[...,None];v=np.stack([-u[:,:,1],u[:,:,0]],axis=2)
 snr=10**((20+p+15)/10)*rcs*(10/d.clip(10))**2/(1+clutter)
 return snr[:,:,None,None]*(u[:,:,:,None]*u[:,:,None,:]+(k/d**2)[:,:,None,None]*v[:,:,:,None]*v[:,:,None,:])
import csv
records=[]
for f in b.namelist():
 if not f.startswith(('results/runs/tccn_main/','results/runs/tccn_phy/','results/runs/tccn_campaign/')) or not f.endswith('.json'):continue
 _,_,campaign,label,name=f.split('/')
 seed=int(name.split('__seed')[1].split('.')[0])
 def val(key,default):return float(label.split('=')[1]) if label.startswith(key+'=') else default
 fim=geometric(seed,m=int(val('C_sensing_targets',3)),k=val('C_sensing_kangle',.05),p=val('B_wireless_snr',-15),clutter=val('C_sensing_clutter',0))
 z=json.loads(b.read(f))['rounds']
 J=.001*np.eye(2)+fim[[u['selected'] for u in z]].sum(1)
 crb=np.trace(np.linalg.inv(J),axis1=-1,axis2=-2).sum(1)
 e=abs(crb-[u['crb'] for u in z])
 records.append([campaign,label,name,len(z),max(e),sum(e<5.001e-6),sum(crb<=np.array([u['crb_coupled'] for u in z])+5.001e-6)])
with open('reference_audit.csv','w') as fp:
 w=csv.writer(fp);w.writerow(['group','label','file','rounds','max_abs_error','matched','coupled_ge_reference']);w.writerows(records)
for g in ['tccn_main','tccn_campaign','tccn_phy']:
 sub=[r for r in records if r[0]==g and 'clutter' not in r[1]]
 print(g,len(sub),sum(r[3] for r in sub),sum(r[5] for r in sub),sum(r[6] for r in sub),max(r[4] for r in sub))
print([r[:3] for r in records if r[5]!=150][:3])
