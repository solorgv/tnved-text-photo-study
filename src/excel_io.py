"""Read OOXML and standard embedded drawings without starting Excel or running macros."""
from pathlib import Path
import zipfile,xml.etree.ElementTree as ET,re,posixpath,hashlib
N={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main','xdr':'http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
def resolve(part,target):return target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(part),target))
def rels(z,part):
 p=posixpath.join(posixpath.dirname(part),'_rels',posixpath.basename(part)+'.rels')
 return {e.get('Id'):resolve(part,e.get('Target')) for e in ET.fromstring(z.read(p)) if e.get('TargetMode')!='External'} if p in z.namelist() else {}
def read_book(path,media):
 path=Path(path);media=Path(media);media.mkdir(parents=True,exist_ok=True)
 if path.suffix.lower() not in ['.xlsx','.xlsm']:raise ValueError('Нужен .xlsx. Старый .xls сохраните в Excel как .xlsx.')
 with zipfile.ZipFile(path) as z:
  ss=[''.join(t.text or '' for t in s.iter('{'+N['s']+'}t')) for s in ET.fromstring(z.read('xl/sharedStrings.xml'))] if 'xl/sharedStrings.xml' in z.namelist() else []
  book=ET.fromstring(z.read('xl/workbook.xml'));br=rels(z,'xl/workbook.xml');result=[]
  for sh in book.find('s:sheets',N):
   part=br.get(sh.get('{'+R+'}id'))
   if not part or part not in z.namelist() or '/worksheets/' not in part:continue
   root=ET.fromstring(z.read(part));rows={}
   for row in root.findall('s:sheetData/s:row',N):
    values={}
    for cell in row.findall('s:c',N):
     v=cell.find('s:v',N);text=v.text if v is not None else ''
     if cell.get('t')=='s':text=ss[int(text)] if text else ''
     elif cell.get('t')=='inlineStr':text=''.join(t.text or '' for t in cell.findall('.//s:t',N))
     if text:values[re.match('[A-Z]+',cell.get('r')).group()]=text
    rows[int(row.get('r'))]={'values':values,'images':[]}
   sr=rels(z,part)
   for drawing in root.findall('s:drawing',N):
    dp=sr.get(drawing.get('{'+R+'}id'))
    if not dp:continue
    dr=rels(z,dp)
    for anchor in ET.fromstring(z.read(dp)):
     fr=anchor.find('xdr:from',N)
     if fr is None:continue
     rownum=int(fr.find('xdr:row',N).text)+1
     for blip in anchor.findall('.//a:blip',N):
      target=dr.get(blip.get('{'+R+'}embed'))
      if not target:continue
      data=z.read(target);dest=media/(hashlib.sha256(data).hexdigest()[:20]+Path(target).suffix.lower());dest.write_bytes(data)
      rows.setdefault(rownum,{'values':{},'images':[]})['images'].append(str(dest.resolve()))
   result.append({'sheet':sh.get('name'),'rows':rows})
 return result

def extract_cases(path,media,text_column=None,start_row=None):
 path=Path(path);out=[]
 for sheet in read_book(path,media):
  if sheet['sheet'].lower() in ['инструкция','классы','как читать','что означают поля']:continue
  rows=sheet['rows'];col=text_column;header=0;photo_col=None
  for num,row in list(rows.items())[:20]:
   for c,t in row['values'].items():
    s=t.lower().strip()
    if s in ['фото','фотография','путь к фото','photo','image','image_path']:photo_col=c;header=max(header,num)
    if col is None and (s in ['наименование','описание','наименование товара','description','product description','text'] or ('наименован' in s and len(s)<100)):col=c;header=num
  for num,row in rows.items():
   if num<(start_row or header+1):continue
   vals=row['values'];images=row['images'].copy()
   if col:text=vals.get(col,'').strip()
   elif 'итог 4 строки' in path.name:text=vals.get('J','')
   elif path.name.startswith('Packing List') and 'ALTON' in vals.get('A',''):text=vals.get('A','')+' '+vals.get('C','')
   elif 'тест коды' in path.name:text=vals.get('A','')
   else:text=max((v for v in vals.values() if re.search('[а-яА-Яa-zA-Z]',v) and len(v)>3),key=len,default='')
   if photo_col and vals.get(photo_col):
    photo=Path(vals[photo_col]);photo=photo if photo.is_absolute() else path.parent/photo;images.append(str(photo.resolve()))
   if not text and not images:continue
   if not col and not images and not re.search('[а-яА-Я]',text):continue
   if num==1 and not images and not col:continue
   if text.strip().lower().startswith(('итого','total','сумма','примечание')) and not images:continue
   out.append({'id':f'{sheet["sheet"]}:{num}','source_sheet':sheet['sheet'],'source_row':num,'text':text,'images':images})
 return out
