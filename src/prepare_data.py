from pathlib import Path
import csv,io,zipfile,re,json,hashlib,collections,argparse,urllib.request
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
ROOT=Path(__file__).resolve().parents[1]
def norm(t):return ' '.join(re.findall(r'[а-яa-z0-9]+',re.sub(r'(?<!\d)\d{10}(?!\d)',' ',t.lower().replace('ё','е'))))
def group(t):return hashlib.sha256(' '.join(re.findall('[а-я]{2,}',t.lower().replace('ё','е'))[:15]).encode()).hexdigest()[:20]
def main():
 exclusions=json.loads((ROOT/'data/external_exclusions.json').read_text(encoding='utf-8'))
 old=['6104620000','6109100000','6109902000','6110209100','6110209900','6110309100','6110309900','6203423100','6204623100','6205200000','6206300000','6206400000']
 # Scope chosen by product kinds, independently of any unverified user cells.
 requested=set(old)|{'3924900009','3926200000','4304000000','4823908596','6402993900','7117900000','8467292000','8507600090','8509800000','9102110000','9403890000'}
 external=set(exclusions['normalized_sha256']);external_groups=set(exclusions['groups'])
 parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path);args=parser.parse_args()
 source=args.source or ROOT/'data/raw/TNVED_1Mil_DclTovar200_22_12_2023.zip'
 if not source.exists():
  source.parent.mkdir(parents=True,exist_ok=True)
  urllib.request.urlretrieve('https://huggingface.co/datasets/f64k/tnved/resolve/7b2069ee4d392f970fbed35f51716ed3ebfff043/TNVED_1Mil_DclTovar200_22_12_2023.zip',source)
 assert hashlib.sha256(source.read_bytes()).hexdigest()=='946786dd0c015fcaacac1190ad4696d9e33a4243f877b373008700e62672e6bc','Source archive checksum differs'
 stats=collections.Counter();records={};labels=collections.defaultdict(set);rawcounts=collections.Counter()
 with zipfile.ZipFile(source) as z:
  with io.TextIOWrapper(z.open(z.namelist()[0]),encoding='utf-8-sig') as f:
   for rownum,r in enumerate(csv.DictReader(f,delimiter=';'),2):
    stats['raw_rows']+=1;code=r.get('tnved_g33','').strip();text=r.get('text_g31_1','').strip()
    if code not in requested:continue
    rawcounts[code]+=1;n=norm(text);g=group(text)
    if len(n)<8:stats['short']+=1;continue
    if hashlib.sha256(n.encode()).hexdigest() in external or g in external_groups:stats['excluded_external_overlap']+=1;continue
    labels[n].add(code)
    if n in records:stats['duplicate_rows']+=1
    else:records[n]={'id':hashlib.sha256((n+'|'+code).encode()).hexdigest()[:20],'source_row':rownum,'text':text,'normalized':n,'code':code,'group':g}
 bad={n for n,c in labels.items() if len(c)>1};stats['conflicting_texts']=len(bad)
 rng=np.random.default_rng(42);values=[r for n,r in records.items() if n not in bad];rng.shuffle(values)
 pools=collections.defaultdict(list);seen=set()
 for r in values:
  pair=r['code'],r['group']
  if pair not in seen:pools[r['code']].append(r);seen.add(pair)
 available={c:len(pools[c]) for c in sorted(requested)}
 classes=sorted(c for c,n in available.items() if n>=30)
 selected=[r for c in classes for r in pools[c][:300]];rng.shuffle(selected)
 y=np.array([r['code'] for r in selected]);g=np.array([r['group'] for r in selected])
 rest,test=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y,g))
 a,b=next(StratifiedGroupKFold(4,shuffle=True,random_state=43).split(np.zeros(len(rest)),y[rest],g[rest]));train,val=rest[a],rest[b]
 split={i:s for s,indices in [('train',train),('validation',val),('test',test)] for i in indices}
 for i,r in enumerate(selected):r['split']=split[i]
 for ix in [train,val,test]:assert len(set(y[ix]))==len(classes)
 assert not(set(g[train])&set(g[val]) or set(g[train])&set(g[test]) or set(g[val])&set(g[test]))
 with (ROOT/'data/benchmark.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['id','source_row','text','normalized','code','group','split']);w.writeheader();w.writerows(selected)
 manifest={'source':'https://huggingface.co/datasets/f64k/tnved','revision':'7b2069ee4d392f970fbed35f51716ed3ebfff043','file':'TNVED_1Mil_DclTovar200_22_12_2023.zip',
 'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'date':'2026-12-02','statistics':dict(stats),'requested_classes':sorted(requested),'raw_counts':dict(rawcounts),
 'available_templates':available,'classes':classes,'class_counts':dict(collections.Counter(y)),
 'splits':{s:dict(collections.Counter(r['code'] for r in selected if r['split']==s)) for s in ['train','validation','test']},
 'rows':len(selected),'train':len(train),'validation':len(val),'test':len(test),'unsupported_requested_codes':[c for c in sorted(requested) if c not in classes],
 'labels':'Historical publisher-provided labels; no independent normative audit. User case descriptions and matching template groups excluded from public benchmark.'}
 (ROOT/'data/manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
