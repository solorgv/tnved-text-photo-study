"""Inference without sklearn; trained text MLP plus pretrained CLIP and explicit fusion."""
from pathlib import Path
import json,re,argparse
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def norm(t):return ' '.join(re.findall(r'[а-яa-z0-9]+',re.sub(r'(?<!\d)\d{10}(?!\d)',' ',t.lower().replace('ё','е'))))

class Predictor:
 def __init__(self,backend='python'):
  with np.load(ROOT/'models/text_model.npz') as archive:self.a={k:archive[k] for k in archive.files}
  self.vocab=json.loads((ROOT/'models/vocabulary.json').read_text(encoding='utf-8'));self.classes=self.a['classes'];self.vision=None;self.backend=backend
  if backend=='ns':self.native=np.load(ROOT/'models/ns_weights.npz')['weights']
 def features(self,text):
  t=re.sub(r'\s\s+',' ',norm(text));counts=Counter(t[i:i+n] for n in range(3,6) for i in range(len(t)-n+1))
  positions=[];values=[]
  for gram,n in counts.items():
   j=self.vocab.get(gram)
   if j is not None:positions.append(j);values.append((1+np.log(n))*self.a['idf'][j])
  if not positions:return np.zeros(64),0
  values=np.array(values);values/=np.linalg.norm(values);x=self.a['components'][:,positions]@values;n=np.linalg.norm(x)
  return x/n if n else x,len(positions)
 def text(self,text):
  x,count=self.features(text)
  if self.backend=='ns':
   h=np.tanh(np.r_[x,1.]@self.native[660:].reshape(32,65).T);raw=np.tanh(np.r_[h,1.]@self.native[:660].reshape(20,33).T)
   # Reverse monotone output transform to recover transferred Python logits.
   z=np.arctanh(np.clip(raw,-1+1e-14,1-1e-14))*10.
  else:h=np.tanh(x@self.a['W0']+self.a['b0']);z=h@self.a['W1']+self.a['b1']
  p=np.exp(z-z.max());return p/p.sum(),count
 def predict(self,text='',images=None):
  images=images or [];p,count=self.text(text) if text.strip() else (None,0);visual=[];warnings=[]
  if images:
   if self.vision is None:
    from vision import Vision
    self.vision=Vision()
   visual=self.vision.predict(images)
  if p is None and not visual:raise ValueError('Введите наименование или добавьте фотографию.')
  if p is not None and count<5:warnings.append('Мало знакомых текстовых признаков; описание недостаточно.')
  # Semantic guards are explicit rules, not part of the neural accuracy benchmark.
  rules=[(r'куртк|искусственн.{0,6}мех','Куртки и изделия из меха вне 20 классов.'),(r'брел','Брелоки не имеют подтверждённого соответствия классам модели.'),(r'(ролик|рулон).{0,80}(одежд|чист|бумаг)|сменн.{0,12}ролик','Ролики для чистки одежды вне 20 классов.'),(r'ламп|светильник|светодиодн.{0,15}лент','Осветительные изделия вне 20 классов.'),(r'сумк|электростанц|lifepo4|alton|ролик для фитнес','Этот вид товара вне 20 классов.')]
  outside=[message for pattern,message in rules if re.search(pattern,norm(text))]
  candidates=[];rank=p.copy() if p is not None else np.zeros(len(self.classes))
  if visual:
   top=visual[0];compat=top['codes'];q=np.array([1. if c in compat else 0. for c in self.classes]);
   if q.sum():q/=q.sum()
   if p is None:
    rank=q;warnings.append('По фото материал и конструкция не подтверждены; коды условные.')
   elif q.sum() and not outside:
    if str(self.classes[p.argmax()]) not in compat:warnings.append('Текст и фото указывают на разные классы. Проверьте соответствие строки и снимка.')
    rank=.75*p+.25*q
   if not compat: warnings.append('Наиболее похожий вид изделия вне обученных классов ТН ВЭД.')
   if top['similarity']<.20 or top['similarity']-visual[1]['similarity']<.015:warnings.append('Низкое различие визуальных кандидатов; нужен другой ракурс или описание.')
  warnings+=outside
  if not outside and rank.sum() and (p is not None or (visual and visual[0]['codes'])):
   for i in np.argsort(rank)[::-1][:3]:
    if rank[i]>0:candidates.append({'code':str(self.classes[i]),'ranking_score':float(rank[i])})
  if 'драгоцен' in norm(text):warnings.append('Указан драгоценный металл: проверьте товарную позицию отдельно; фото этого не устанавливает.')
  return {'text':text,'backend':self.backend,'image_count':len(images),'mode':'text+photo' if p is not None and visual else 'photo' if visual else 'text','visual':visual,'text_top3':[] if p is None else [{'code':str(self.classes[i]),'score':float(p[i])} for i in np.argsort(p)[::-1][:3]],'candidates':candidates,'warnings':warnings,'questions':visual[0]['questions'] if visual else 'Уточните материал, конструкцию, назначение и технические характеристики.','status':'Требуется уточнение' if warnings or not candidates else 'Кандидаты для проверки','notice':'Ранжирование внутри 20 исторических классов. Оценки не являются вероятностью юридически верного кода. Фото определяется среди 26 заданных категорий.'}

def main():
 a=argparse.ArgumentParser();a.add_argument('--text',default='');a.add_argument('--photo',action='append',default=[]);a.add_argument('--out');a.add_argument('--backend',choices=['python','ns'],default='python');args=a.parse_args();result=Predictor(args.backend).predict(args.text,args.photo);s=json.dumps(result,ensure_ascii=False,indent=2);print(s)
 if args.out:Path(args.out).write_text(s,encoding='utf-8')
if __name__=='__main__':main()
