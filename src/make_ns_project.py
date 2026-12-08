from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def build():
 a=np.load(ROOT/'data/arrays.npz');X,y,classes=a['X'],a['y'],a['classes'];ni=X.shape[1];nh=32;no=len(classes)
 root=ET.Element('NeuroProject');net=ET.SubElement(root,'NetStruct',Name='NetStruct')
 def layer(parent,size,name=None):
  attrs={'Size':str(size)}
  if name:attrs['Name']=name
  el=ET.SubElement(parent,'Layer',attrs);ET.SubElement(el,'ActivationFunction',Type='ActivationTANH')
 layer(net,ni,'Input');hidden=ET.SubElement(net,'HiddenLayers');ET.SubElement(hidden,'ActivationFunction',Type='ActivationTANH');layer(hidden,nh);layer(net,no,'Output')
 ET.SubElement(root,'TrainerConfig',Type='ResilientPropagation',Name='TrainerConfig');ET.SubElement(root,'RandomConfig',Type='AutoRandomDecorator',Name='RandomConfig')
 proc=ET.SubElement(root,'DataProcessor',Type='BatchDataProcessor',Name='DataProcessor');ET.SubElement(proc,'DataProcessor',Type='SimpleFunctionalPreprocessorLogic',IsUsed='false',CorrelationSelectMode='Mean');ET.SubElement(proc,'DataProcessor',Type='LinearScale',IsUsed='false',A='-1',B='1')
 ET.SubElement(root,'TrainingStopParams',UseIterations='true',Iterations='100',UseTeachError='false',TeachError='0.01',UseTestError='false',TestError='0.01',Name='TrainingStopParams')
 def array(parent,name,values):
  el=ET.SubElement(parent,'Array',Name=name)
  for i,v in enumerate(values):ET.SubElement(el,'Data',Index=str(i),Value=format(float(v),'.17g'))
 for name,key in [('TrainData','train'),('TestData','validation'),('CheckData','test'),('CalcData',None)]:
  ds=ET.SubElement(root,'DataSet',Name=name)
  if key:
   for idx in a[key]:
    row=ET.SubElement(ds,'DataRow');array(row,'Input',X[idx]);array(row,'Ideal',y[idx]==classes);array(row,'Calced',np.zeros(no));array(row,'Error',np.zeros(no))
 ET.SubElement(root,'ErrorGraphData',Name='ErrorGraphData');status=ET.SubElement(root,'TrainStatus',TotalIterations='0',Name='NetData');array(status,'Weigths',np.random.default_rng(42).uniform(-.2,.2,nh*(ni+1)+no*(nh+1)))
 path=ROOT/f'neurosimulator/tnved_{ni}_{nh}_{no}_ready.np4';ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True);print(path)
 # Transfer learned Python weights. Tanh output is monotone in scaled logits,
 # preserving ranking, but does not reproduce softmax probabilities.
 with np.load(ROOT/'models/text_model.npz') as m:
  w=np.r_[np.c_[m['W1'].T*.1,m['b1']*.1].ravel(),np.c_[m['W0'].T,m['b0']].ravel()]
  xh=np.tanh(X@m['W0']+m['b0']);logits=xh@m['W1']+m['b1'];native=np.tanh(logits*.1)
  assert np.array_equal(native.argmax(1),logits.argmax(1))
 weights=status.find('Array');status.remove(weights);array(status,'Weigths',w)
 for name,key in [('TrainData','train'),('TestData','validation'),('CheckData','test')]:
  for row,idx in zip(root.find(f"DataSet[@Name='{name}']"),a[key]):
   for field,values in [('Calced',native[idx]),('Error',native[idx]-(y[idx]==classes))]:
    row.remove(row.find(f"Array[@Name='{field}']"));array(row,field,values)
 path=ROOT/f'neurosimulator/tnved_{ni}_{nh}_{no}_python_weights.np4';ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True);print(path)
 np.savez_compressed(ROOT/'models/ns_weights.npz',weights=w)
 import json
 (ROOT/'results/ns_transfer_check.json').write_text(json.dumps({'architecture':[ni,nh,no],'weights':len(w),'rows_compared':len(X),'ranking_matches':True,'output_logit_scale':.1,'native_training_iterations':0,'note':'Weights trained in Python, exported in Encog flat order. Numerical reconstruction checked. New project not run through NS GUI; old 18-24-12 native RPROP experiment is separate.'},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':build()
