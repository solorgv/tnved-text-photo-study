"""Convert descriptions to numeric CalcData for the native NS5 project."""
from pathlib import Path
import argparse,xml.etree.ElementTree as ET,csv
from predict import Predictor,ROOT
from excel_io import extract_cases
def export(cases,out):
 model=Predictor();root=ET.parse(ROOT/'neurosimulator/tnved_64_32_20_python_weights.np4').getroot()
 for ds in root.findall('DataSet'):ds.clear()
 # Restore names after Element.clear removes attributes.
 for ds,name in zip(root.findall('DataSet'),['TrainData','TestData','CheckData','CalcData']):ds.set('Name',name)
 ds=root.find("DataSet[@Name='CalcData']");mapping=[]
 for i,c in enumerate(cases,1):
  if not c.get('text','').strip():continue
  x,_=model.features(c['text']);row=ET.SubElement(ds,'DataRow')
  for field,values in [('Input',x),('Ideal',[0]*20),('Calced',[0]*20),('Error',[0]*20)]:
   arr=ET.SubElement(row,'Array',Name=field)
   for j,v in enumerate(values):ET.SubElement(arr,'Data',Index=str(j),Value=format(float(v),'.17g'))
  mapping.append([len(mapping)+1,c['id'],c['text']])
 out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);ET.ElementTree(root).write(out,encoding='utf-8',xml_declaration=True)
 with out.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(['CalcData row','source ID','text']);w.writerows(mapping)
 return len(mapping)
def main():
 a=argparse.ArgumentParser();a.add_argument('input');a.add_argument('--out',default=str(ROOT/'results/свои_товары_NS5.np4'));a.add_argument('--text-column');a.add_argument('--start-row',type=int);args=a.parse_args();cases=extract_cases(args.input,ROOT/'results/export_media',args.text_column,args.start_row);print(export(cases,args.out),'строк →',args.out)
if __name__=='__main__':main()
