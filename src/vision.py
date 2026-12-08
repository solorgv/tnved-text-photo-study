"""Local CLIP image embeddings and cached English category prototypes."""
from pathlib import Path
import json,gc
import numpy as np
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
def model_path(kind):
 p=ROOT/f'models/{kind}_model.onnx'
 return p if p.exists() and p.stat().st_size>1000000 else ROOT/f'models/{kind}_model_int8.onnx'
CATEGORIES=[
 ('jacket','Куртка',['leather jacket','winter jacket'],[],'Уточните материал верха, наличие меха и назначение; куртки вне 20 классов.'),
 ('sandals','Сандалии',['sandals','open toe sandals'],['6402993900'],'Материал верха и подошвы, пол, длина стельки, конструкция.'),
 ('lint_roller','Ролик для чистки одежды',['lint roller refills','adhesive lint roller'],[],'Уточните материал и комплектность; бумажные сменные ролики вне 20 классов.'),
 ('belt','Поясной ремень',['waist belt','leather belt'],['3926200000'],'Уточните материал ремня: пластмасса, натуральная кожа или текстиль.'),
 ('keychain','Брелок',['keychain','key ring with pendant'],[],'Материал и назначение брелока; код в обученной области не подтверждён.'),
 ('trimmer','Ручной электроинструмент',['cordless grass trimmer','handheld electric grass shear'],['8467292000'],'Тип инструмента, наличие электродвигателя и автономного питания.'),
 ('holder','Держатель для полотенец',['suction cup towel holder','plastic towel hook'],['3924900009'],'Материал, назначение, способ крепления.'),
 ('table','Стол',['marble top table','dining table'],['9403890000'],'Материалы столешницы и каркаса, назначение и комплектность.'),
 ('watch','Наручные часы',['wristwatch','analog wrist watch'],['9102110000'],'Материал корпуса, тип механизма, индикация; драгоценный металл меняет классификацию.'),
 ('toothbrush','Электрическая зубная щётка',['electric toothbrush','rechargeable toothbrush'],['8509800000'],'Назначение, электрический привод, комплектность. Исторический класс корпуса требует проверки.'),
 ('fitness_roller','Ролик для фитнеса',['abdominal exercise roller','fitness foam roller'],[],'Спортивное назначение, конструкция и материал; вне 20 классов.'),
 ('stage_light','Сценический светильник',['moving head stage light','stage lighting fixture'],[],'Тип источника света, назначение и питание; вне 20 классов.'),
 ('lamp','Лампа',['desk lamp','light bulb'],[],'Тип изделия и источника света; вне 20 классов.'),
 ('led_strip','Светодиодная лента',['LED strip light','LED light strips in a package'],[],'Комплектность, источник питания и конструкция; вне 20 классов.'),
 ('bag','Сумка',['shoulder bag','handbag'],[],'Материал лицевой поверхности и назначение; вне 20 классов.'),
 ('power_station','Портативная электростанция',['portable power station','portable battery energy storage'],[],'Тип аккумуляторов, преобразователей и состав устройства; вне 20 классов.'),
 ('smartwatch','Смарт часы или фитнес браслет',['smartwatch','fitness tracker wristband'],[],'Функции связи, измерения и конструкция; вне 20 классов.'),
 ('tshirt','Футболка',['t shirt','short sleeve t-shirt'],['6109100000','6109902000'],'Состав волокон и способ изготовления: трикотаж или ткань.'),
 ('sweater','Свитер или джемпер',['sweater','knitted pullover'],['6110209100','6110209900','6110309100','6110309900'],'Состав волокон, пол, трикотажная конструкция.'),
 ('trousers','Брюки',['trousers','pants'],['6104620000','6203423100','6204623100'],'Пол, состав, трикотаж или ткань, тип изделия.'),
 ('shirt','Рубашка или блузка',['button up shirt','blouse'],['6205200000','6206300000','6206400000'],'Пол, материал, ткань или трикотаж.'),
 ('shoes','Закрытая обувь',['sneakers','closed toe shoes'],[],'Материал, конструкция и назначение; вне 20 классов.'),
 ('phone','Телефон',['smartphone','mobile phone'],[],'Функции и технические характеристики; вне 20 классов.'),
 ('bottle','Бутылка',['water bottle','plastic bottle'],[],'Материал, назначение и ёмкость; вне 20 классов.'),
 ('toy','Игрушка',['toy','plastic toy figure'],[],'Материал, возраст и функции; вне 20 классов.'),
 ('other','Другой предмет',['an unidentified object','a miscellaneous product'],[],'Опишите товар и его характеристики; область распознавания ограничена.')]

def session(path):
 import onnxruntime as ort
 options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
 return ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])

def build_prototypes():
 from tokenizers import Tokenizer
 tokenizer=Tokenizer.from_file(str(ROOT/'models/tokenizer.json'))
 tokenizer.enable_truncation(max_length=77);tokenizer.enable_padding(length=77,pad_id=49407,pad_token='<|endoftext|>')
 model=session(model_path('text'));vectors=[]
 for key,ru,names,codes,questions in CATEGORIES:
  prompts=[t.format(name) for name in names for t in ['a photo of a {}.','a product photo of a {}.','a close-up photo of a {}.']]
  tokens=np.array([e.ids for e in tokenizer.encode_batch(prompts)],dtype=np.int64)
  v=model.run(None,{'input_ids':tokens})[0];v/=np.linalg.norm(v,axis=1,keepdims=True)
  v=v.mean(0);vectors.append(v/np.linalg.norm(v));print(key,flush=True)
 np.savez_compressed(ROOT/'models/clip_categories.npz',vectors=np.array(vectors))
 (ROOT/'models/categories.json').write_text(json.dumps(CATEGORIES,ensure_ascii=False,indent=2),encoding='utf-8')
 del model;gc.collect()

class Vision:
 def __init__(self):
  self.model=session(model_path('vision'))
  self.vectors=np.load(ROOT/'models/clip_categories.npz')['vectors']
  self.categories=json.loads((ROOT/'models/categories.json').read_text(encoding='utf-8'))
 def encode(self,path):
  with Image.open(path) as raw:
   im=ImageOps.exif_transpose(raw).convert('RGB');w,h=im.size
   if min(w,h)<1:raise ValueError('Пустое изображение')
   if w<=h:nw,nh=224,int(224*h/w)
   else:nw,nh=int(224*w/h),224
   im=im.resize((nw,nh),Image.Resampling.BICUBIC);left=(nw-224)//2;top=(nh-224)//2;im=im.crop((left,top,left+224,top+224))
   a=np.array(im,dtype=np.float32)/255.;a=(a-np.array([.48145466,.4578275,.40821073],dtype=np.float32))/np.array([.26862954,.26130258,.27577711],dtype=np.float32)
   a=np.transpose(a,(2,0,1))[None].copy()
  v=self.model.run(None,{'pixel_values':a})[0][0];return v/np.linalg.norm(v)
 def predict(self,paths):
  vectors=[self.encode(p) for p in paths];v=np.mean(vectors,axis=0);v/=np.linalg.norm(v)
  scores=self.vectors@v;order=np.argsort(scores)[::-1]
  return [{'category':self.categories[i][0],'name':self.categories[i][1],'similarity':float(scores[i]),'codes':self.categories[i][3],'questions':self.categories[i][4]} for i in order[:3]]

if __name__=='__main__':build_prototypes()
