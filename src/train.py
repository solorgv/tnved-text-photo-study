"""Train-only preprocessing, validation checkpointing, untouched grouped test."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
from pathlib import Path
import csv,json,copy,time,warnings
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score,f1_score,log_loss,confusion_matrix
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def metrics(y,p,classes):
 yi=np.searchsorted(classes,y);pred=classes[p.argmax(1)]
 return {'n':len(y),'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,labels=classes,average='macro',zero_division=0)),
 'top3':float(np.mean([i in v for i,v in zip(yi,np.argsort(p,axis=1)[:,-3:])])),'log_loss':float(log_loss(y,p,labels=classes))}

def main():
 start=time.time();rows=list(csv.DictReader((ROOT/'data/benchmark.csv').open(encoding='utf-8-sig')))
 text=[r['normalized'] for r in rows];y=np.array([r['code'] for r in rows]);classes=np.unique(y)
 ix={s:np.array([i for i,r in enumerate(rows) if r['split']==s]) for s in ['train','validation','test']};tr,va,te=[ix[s] for s in ix]
 tf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=10000,min_df=2,sublinear_tf=True,dtype=np.float64)
 xt=tf.fit_transform([text[i] for i in tr]);svd=TruncatedSVD(64,random_state=42);svd.fit(xt)
 X=normalize(svd.transform(tf.transform(text))).astype(np.float64)
 sw=np.array([len(tr)/(len(classes)*sum(y[tr]==v)) for v in y[tr]])
 model=MLPClassifier(hidden_layer_sizes=(32,),activation='tanh',solver='adam',alpha=.001,batch_size=128,learning_rate_init=.003,max_iter=1,random_state=42)
 history=[];best=None;bestloss=float('inf');stale=0
 for epoch in range(1,151):
  model.partial_fit(X[tr],y[tr],classes=classes,sample_weight=sw)
  pt,pv=model.predict_proba(X[tr]),model.predict_proba(X[va]);loss=log_loss(y[va],pv,labels=classes)
  history.append({'epoch':epoch,'train_loss':float(log_loss(y[tr],pt,labels=classes)),'validation_loss':float(loss),'validation_accuracy':float(accuracy_score(y[va],classes[pv.argmax(1)]))})
  if loss<bestloss-1e-5:best=copy.deepcopy(model);bestloss=loss;bestepoch=epoch;stale=0
  else:stale+=1
  if epoch%20==0:print(epoch,round(loss,4),flush=True)
  if stale>=20:break
 model=best
 # Distinct RBF architecture; width and C selected using validation only.
 km=KMeans(n_clusters=128,n_init=3,random_state=42).fit(X[tr]);D=cdist(X,km.cluster_centers_,'sqeuclidean');base=float(np.median(D[tr]))
 selected=None
 for factor in [.5,1.,2.]:
  phi=np.exp(-D/(base*factor+1e-12))
  for C in [1.,10.,100.]:
   lr=LogisticRegression(C=C,max_iter=1200,class_weight='balanced').fit(phi[tr],y[tr]);score=log_loss(y[va],lr.predict_proba(phi[va]),labels=classes)
   if selected is None or score<selected[0]:selected=(score,factor,C,lr,phi)
 _,factor,C,rbf,phi=selected
 linear=LogisticRegression(C=10.,max_iter=1500,class_weight='balanced').fit(X[tr],y[tr])
 results={'classes':classes.tolist(),'dimensions':64,'hidden':32,'best_epoch':bestepoch,'epochs_run':len(history),'svd_variance':float(svd.explained_variance_ratio_.sum()),'models':{},'rbf':{'centers':128,'width_squared':base*factor,'C':C},'protocol':'Only train fits TF-IDF, SVD, weights and RBF centers; validation selects checkpoint/hyperparameters. Grouped test used once for final metrics.'}
 for name,m,features in [('mlp',model,X),('rbf',rbf,phi),('linear',linear,X)]:
  results['models'][name]={s:metrics(y[idx],m.predict_proba(features[idx]),classes) for s,idx in ix.items()}
 p=model.predict_proba(X[te]);results['ablation']=[]
 for block in range(4):
  z=X[te].copy();z[:,block*16:(block+1)*16]=0
  results['ablation'].append({'components':f'{block*16+1}–{(block+1)*16}','accuracy':float(accuracy_score(y[te],model.predict(z)))})
 np.savez_compressed(ROOT/'models/text_model.npz',idf=tf.idf_,components=svd.components_,W0=model.coefs_[0],b0=model.intercepts_[0],W1=model.coefs_[1],b1=model.intercepts_[1],classes=classes)
 (ROOT/'models/vocabulary.json').write_text(json.dumps({k:int(v) for k,v in tf.vocabulary_.items()},ensure_ascii=False),encoding='utf-8')
 np.savez_compressed(ROOT/'data/arrays.npz',X=X,y=y,classes=classes,**ix)
 (ROOT/'results/metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
 (ROOT/'results/history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
 with (ROOT/'results/test_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['id','reference','prediction','score']);w.writerows((rows[i]['id'],y[i],classes[v.argmax()],float(v.max())) for i,v in zip(te,p))
 fig,ax=plt.subplots(1,2,figsize=(10,3.2));ax[0].plot([h['epoch'] for h in history],[h['train_loss'] for h in history],label='Обучение');ax[0].plot([h['epoch'] for h in history],[h['validation_loss'] for h in history],label='Валидация');ax[0].axvline(bestepoch,color='gray',linestyle=':');ax[0].set(xlabel='Эпоха',ylabel='Кросс-энтропия');ax[0].legend()
 baseacc=results['models']['mlp']['test']['accuracy'];ax[1].bar(['Все']+[r['components'] for r in results['ablation']],[baseacc]+[r['accuracy'] for r in results['ablation']],color=['#29435d']+['#7c9cb5']*4);ax[1].set(xlabel='Обнулённые SVD-компоненты',ylabel='Accuracy',ylim=(0,1));fig.tight_layout();fig.savefig(ROOT/'figures/training_ablation.png',dpi=190);plt.close(fig)
 results['seconds']=time.time()-start;(ROOT/'results/metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
