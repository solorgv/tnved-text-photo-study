"""Optional pinned downloads for restoring models or rebuilding CLIP prototypes."""
from pathlib import Path
from urllib.request import urlopen
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
BASE='https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/'
FILES={'vision_model.onnx':('onnx/vision_model.onnx','fd6e1402a588279d1723c7534d4bcba5bc0b14b47dfab0e46f8c47b8270d7d40'),
'text_model.onnx':('onnx/text_model.onnx','3f6571f5bad13a97c469c1622e1cfc4d9aef78b79fdbfcff804ca357bfada8cc')}
def main():
 p=argparse.ArgumentParser();p.add_argument('--rebuild-prototypes',action='store_true');args=p.parse_args()
 for name in ['vision_model.onnx']+(['text_model.onnx'] if args.rebuild_prototypes else []):
  remote,digest=FILES[name];path=ROOT/'models'/name
  if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==digest:continue
  tmp=path.with_suffix('.download')
  with urlopen(BASE+remote,timeout=180) as r,tmp.open('wb') as f:
   while data:=r.read(1024*1024):f.write(data)
  assert hashlib.sha256(tmp.read_bytes()).hexdigest()==digest,'Downloaded model checksum differs';tmp.replace(path);print(name,flush=True)
 if args.rebuild_prototypes:
  from vision import build_prototypes
  build_prototypes()
if __name__=='__main__':main()
