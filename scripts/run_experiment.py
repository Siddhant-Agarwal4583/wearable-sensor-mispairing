from pathlib import Path
import json,zipfile,io,hashlib,platform
import numpy as np,pandas as pd,sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score,balanced_accuracy_score,accuracy_score
ROOT=Path(__file__).resolve().parents[1]
LABELS=np.arange(1,13);BLOCKS={'acc':[0,1,2,5,6,7,14,15,16],'gyro':[8,9,10,17,18,19],'ecg':[3,4]}
def summarize(a):
 return np.concatenate([a.mean(0),a.std(0),a.min(0),a.max(0),np.quantile(a,.25,axis=0),np.median(a,axis=0),np.quantile(a,.75,axis=0),np.sqrt((a*a).mean(0)),np.abs(np.diff(a,axis=0)).mean(0)])
def extract():
 cache=ROOT/'data/features.npz'
 if cache.exists():
  a=np.load(cache);return {k:a[k] for k in BLOCKS},a['y'],a['subject'],a['start']
 zz=zipfile.ZipFile(ROOT/'data/mhealth.zip');X={k:[] for k in BLOCKS};ys=[];subjects=[];starts=[];counts=[]
 for subject in range(1,11):
  a=np.loadtxt(io.BytesIO(zz.read(f'MHEALTHDATASET/mHealth_subject{subject}.log')));assert a.shape[1]==24 and np.isfinite(a).all();y=a[:,-1].astype(int);bounds=np.r_[0,np.where(y[1:]!=y[:-1])[0]+1,len(y)];n=0
  for lo,hi in zip(bounds[:-1],bounds[1:]):
   if y[lo]==0:continue
   for start in range(lo,hi-127,128):
    w=a[start:start+128];assert np.all(w[:,-1]==y[lo])
    for k,cols in BLOCKS.items():X[k].append(summarize(w[:,cols]))
    ys.append(y[lo]);subjects.append(subject);starts.append(start);n+=1
  counts.append(dict(subject=subject,raw_rows=len(a),labeled_rows=int((y>0).sum()),windows=n));print('features',subject,n,flush=True)
 X={k:np.array(v) for k,v in X.items()};ys=np.array(ys);subjects=np.array(subjects);starts=np.array(starts);np.savez_compressed(cache,**X,y=ys,subject=subjects,start=starts);pd.DataFrame(counts).to_csv(ROOT/'results/cohorts.csv',index=False)
 return X,ys,subjects,starts
def score(y,p):return dict(macro_f1=float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),balanced_accuracy=float(balanced_accuracy_score(y,p)),accuracy=float(accuracy_score(y,p)))
def main():
 X,y,ss,start=extract();rows=[];stress=[];cleanpred=[];same=[];cm=[]
 for subject in range(1,11):
  te=ss==subject;tr=~te;yy=y[te];local={k:v[te] for k,v in X.items()};mods={};ps={}
  for k,blocks in [('acc',['acc']),('gyro',['gyro']),('ecg',['ecg']),('earlyAG',['acc','gyro']),('earlyAGE',['acc','gyro','ecg'])]:
   m=RandomForestClassifier(n_estimators=200,min_samples_leaf=2,max_features='sqrt',class_weight='balanced',random_state=0,n_jobs=2);m.fit(np.concatenate([X[b][tr] for b in blocks],axis=1),y[tr]);mods[k]=m;assert np.array_equal(m.classes_,LABELS);ps[k]=m.predict_proba(np.concatenate([local[b] for b in blocks],axis=1))
  ps['lateAG']=(ps['acc']+ps['gyro'])/2;ps['lateAGE']=(ps['acc']+ps['gyro']+ps['ecg'])/3
  for k,p in ps.items():
   pred=LABELS[p.argmax(1)];rows.append(dict(subject=subject,model=k,**score(yy,pred)))
   for j,pr in enumerate(pred):cleanpred.append(dict(subject=subject,start=int(start[te][j]),y=int(yy[j]),model=k,pred=int(pr),confidence=float(p[j].max())))
  np.savez_compressed(ROOT/f'results/probabilities_subject{subject}.npz',y=yy,start=start[te],**ps)
  for rate in [0,.25,.5,.75,1.]:
   for seed in range(10):
    rng=np.random.default_rng(10000+100*subject+seed);perm=rng.permutation(len(yy));selected=rng.random(len(yy))<rate;donor=np.arange(len(yy));donor[selected]=perm[selected];bad=yy[donor]!=yy;pg=ps['gyro'][donor];pa=ps['acc'];pe=ps['ecg'];stressps={'acc':pa,'gyro':pg,'lateAG':(pa+pg)/2,'lateAGE':(pa+pg+pe)/3}
    for k,blocks in [('earlyAG',['acc','gyro']),('earlyAGE',['acc','gyro','ecg'])]:
     xx=np.concatenate([local[b][donor] if b=='gyro' else local[b] for b in blocks],axis=1);stressps[k]=mods[k].predict_proba(xx)
    ap=LABELS[pa.argmax(1)];gp=LABELS[pg.argmax(1)];agree=ap==gp
    for k,p in stressps.items():
     pred=LABELS[p.argmax(1)];stress.append(dict(subject=subject,rate=rate,seed=seed,model=k,selected_rate=float(selected.mean()),label_mismatch_rate=float(bad.mean()),prediction_change=float((pred!=LABELS[ps[k].argmax(1)]).mean()),probability_l1_change=float(np.abs(p-ps[k]).sum(1).mean()),**score(yy,pred),coverage=float(agree.mean()),accepted_error=float((pred[agree]!=yy[agree]).mean()) if agree.any() else np.nan,mismatch_detection_recall=float((~agree)[bad].mean()) if bad.any() else np.nan,mismatch_detection_fpr=float((~agree)[~bad].mean()) if (~bad).any() else np.nan))
  # Oracle-label donor control is diagnostic only: it preserves activity labels but breaks exact window correspondence.
  for seed in range(10):
   rng=np.random.default_rng(20000+100*subject+seed);donor=np.arange(len(yy))
   for label in LABELS:
    ix=np.where(yy==label)[0];donor[ix]=rng.permutation(ix)
   for k,blocks in [('earlyAG',['acc','gyro']),('earlyAGE',['acc','gyro','ecg'])]:
    p=mods[k].predict(np.concatenate([local[b][donor] if b=='gyro' else local[b] for b in blocks],axis=1));same.append(dict(subject=subject,seed=seed,model=k,**score(yy,p)))
  print('evaluated subject',subject,flush=True)
 pd.DataFrame(rows).to_csv(ROOT/'results/clean_metrics.csv',index=False);pd.DataFrame(stress).to_csv(ROOT/'results/stress.csv',index=False);pd.DataFrame(same).to_csv(ROOT/'results/same_label_control.csv',index=False);pd.DataFrame(cleanpred).to_csv(ROOT/'results/clean_predictions.csv',index=False)
 # Bootstrap subject means, not correlated sensor windows.
 a=pd.DataFrame(rows).pivot(index='subject',columns='model',values='macro_f1');rng=np.random.default_rng(12016);diff=a['earlyAG'].to_numpy()-a['acc'].to_numpy();b=np.array([diff[rng.integers(0,10,10)].mean() for _ in range(2000)]);ci=np.quantile(b,[.025,.975])
 meta=dict(n_windows=len(y),window_samples=128,feature_dimensions={k:v.shape[1] for k,v in X.items()},activity_counts={str(k):int((y==k).sum()) for k in LABELS},clean_earlyAG_minus_acc=dict(mean=float(diff.mean()),low=float(ci[0]),high=float(ci[1])),dataset_sha256=hashlib.sha256((ROOT/'data/mhealth.zip').read_bytes()).hexdigest(),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
 (ROOT/'results/metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)
if __name__=='__main__':main()
