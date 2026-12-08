from pathlib import Path
import json,csv,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':12})
from predict import ROOT,Predictor
def main():
 model=Predictor();a=np.load(ROOT/'data/arrays.npz');X=a['X'];te=a['test'];y=a['y'];classes=a['classes'];rows=list(csv.DictReader((ROOT/'data/benchmark.csv').open(encoding='utf-8-sig')))
 lens=np.array([len(r['text']) for r in rows]);m=json.loads((ROOT/'results/metrics.json').read_text(encoding='utf-8'));h=json.loads((ROOT/'results/history.json').read_text(encoding='utf-8'))
 def proba(z):
  q=np.tanh(z@model.a['W0']+model.a['b0'])@model.a['W1']+model.a['b1'];q=np.exp(q-q.max(axis=1,keepdims=True));return q/q.sum(axis=1,keepdims=True)
 fig,ax=plt.subplots(2,2,figsize=(10,6));ax[0,0].plot([r['epoch'] for r in h],[r['train_loss'] for r in h],label='Обучение');ax[0,0].plot([r['epoch'] for r in h],[r['validation_loss'] for r in h],label='Валидация');ax[0,0].axvline(m['best_epoch'],color='gray',linestyle=':');ax[0,0].set(xlabel='Эпоха',ylabel='Кросс-энтропия');ax[0,0].legend(fontsize=11)
 ab=m['ablation'];ax[0,1].bar(['Все']+[r['components'] for r in ab],[m['models']['mlp']['test']['accuracy']]+[r['accuracy'] for r in ab],color=['#29435d']+['#7c9cb5']*4);ax[0,1].set(xlabel='Обнулённые SVD-компоненты',ylabel='Accuracy',ylim=(0,1))
 sensitivity=[]
 for panel,component,target in [(ax[1,0],0,'6109100000'),(ax[1,1],1,'9102110000')]:
  i=next(int(i) for i in te if y[i]==target);base=X[i].copy();values=np.linspace(-1,1,101);z=np.tile(base,(101,1));z[:,component]=values;p=proba(z);order=np.argsort(p.max(axis=0))[-3:]
  for j in order:panel.plot(values,p[:,j],label=str(classes[j]))
  panel.axvline(base[component],color='gray',linestyle=':');panel.set(xlabel=f'Вход SVD {component+1}',ylabel='Оценка softmax',ylim=(0,1));panel.legend(fontsize=11)
  sensitivity.append({'case_id':rows[i]['id'],'component':component+1,'other_inputs':'63 fixed at actual test object values; no renormalization on sweep','base_input':float(base[component]),'target':target,'target_output_at_minus1':float(p[0,np.searchsorted(classes,target)]),'target_output_at_plus1':float(p[-1,np.searchsorted(classes,target)])})
 fig.tight_layout();fig.savefig(ROOT/'figures/experiments.png',dpi=200);plt.close(fig)
 p=m['models']['mlp']['test']['accuracy'];n=len(te);z=1.96;center=(p+z*z/(2*n))/(1+z*z/n);half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
 analysis={'text_lengths':{'min':int(lens.min()),'median':float(np.median(lens)),'p95':float(np.quantile(lens,.95)),'max':int(lens.max())},'wilson95_accuracy':[center-half,center+half],'correct_test':round(p*n),'sensitivity':sensitivity,'note':'Sensitivity outside observed feature combinations is numerical behavior, not a physical change in product characteristics; test diagnostics do not retune the model.'}
 (ROOT/'results/analysis.json').write_text(json.dumps(analysis,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(analysis,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
