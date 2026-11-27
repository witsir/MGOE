"""Run one frozen synthetic suite through the existing OCCAM model loader."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image
import torch

REPO=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(REPO),str(REPO/'training')]
from eval.runner import load_for_eval
from protocol import FILL
from prediction_io import save_npz_atomic


def sha256_file(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda: f.read(1<<20), b''):
   h.update(chunk)
 return h.hexdigest()


def git_identity():
 try:
  head=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],
                               text=True,stderr=subprocess.DEVNULL).strip()
  dirty=bool(subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],
                                     text=True,stderr=subprocess.DEVNULL).strip())
  return dict(head=head,dirty=dirty)
 except Exception:
  return dict(head=None,dirty=None)

p=argparse.ArgumentParser()
p.add_argument('--suite',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--ablation',required=True)
p.add_argument('--ckpt',required=True)
p.add_argument('--cases',type=int,default=None,help='只跑前 N 个 case 的全部条件 (冒烟)')
p.add_argument('--conditions',nargs='+',default=None,
               choices=('clean','supported','unsupported','sham'),
               help='只跑指定条件；默认保持旧行为，跑 manifest 中的全部条件')
p.add_argument('--require-bf16',action='store_true',
               help='要求 bf16；GPU 不支持时直接失败，不回退 fp16')
p.add_argument('--overwrite',action='store_true',
               help='允许替换已有预测；默认拒绝，且绝不写穿 symlink')
a=p.parse_args()
m=json.loads((a.suite/'manifest.json').read_text())
manifest_sha=hashlib.sha256((a.suite/'manifest.json').read_bytes()).hexdigest()
if a.conditions:
 selected=set(a.conditions)
 m['rows']=[r for r in m['rows'] if r['condition'] in selected]
if a.cases:
 keep=list(dict.fromkeys(r['case'] for r in m['rows']))[:a.cases]
 m['rows']=[r for r in m['rows'] if r['case'] in keep]
if not m['rows']:
 raise SystemExit('no rows selected')
identity=dict(
 identity_scope='runtime',
 ckpt_path=str(a.ckpt),
 ckpt_sha256=sha256_file(a.ckpt),
 ckpt_size=int(Path(a.ckpt).stat().st_size),
 ckpt_mtime_ns=int(Path(a.ckpt).stat().st_mtime_ns),
 code_sha256={name:sha256_file(Path(__file__).resolve().parent/name)
              for name in ('infer.py','protocol.py')},
 repo_git=git_identity(),
 computed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
)
wrapped,_,passes_mask=load_for_eval(a.ckpt,a.ablation,device='cuda')
model=wrapped.model.eval()
if torch.cuda.is_bf16_supported():
 dtype=torch.bfloat16
elif a.require_bf16:
 raise SystemExit('bf16 required but this GPU does not support it')
else:
 dtype=torch.float16
for row in m['rows']:
 case,condition=row['case'],row['condition']
 source=a.suite/case/condition
 images=np.stack([np.asarray(Image.open(f).convert('RGB')) for f in sorted((source/'images').glob('*.png'))])
 mask=np.stack([np.asarray(Image.open(f))>0 for f in sorted((source/'masks').glob('*.png'))])
 images=images.astype(np.float32)/255; images[mask]=FILL
 x=torch.from_numpy(images).permute(0,3,1,2)[None].cuda()
 pm=torch.from_numpy(mask.astype(np.float32))[None,:,None].cuda() if passes_mask else None
 with torch.inference_mode(),torch.autocast('cuda',dtype=dtype):
  pred=model(images=x,pixel_mask=pm)
 depth=pred['depth'][0].float().cpu().numpy()
 dest=a.out/case;dest.mkdir(parents=True,exist_ok=True)
 save_npz_atomic(dest/(condition+'.npz'),overwrite=a.overwrite,depth=depth)
 print(case,condition,'saved',flush=True)
 del pred,x,pm
conditions=sorted({r['condition'] for r in m['rows']})
run=dict(ckpt=a.ckpt,ablation=a.ablation,suite=str(a.suite),
         suite_manifest_sha256=manifest_sha,protocol=m.get('protocol'),
         dtype=str(dtype),passes_mask=passes_mask,
         conditions=conditions,rows=len(m['rows']),
         condition_rows={c:sum(1 for r in m['rows'] if r['condition']==c)
                         for c in conditions},
         identity=identity,
         slurm_job_id=os.environ.get('SLURM_JOB_ID'),pid=os.getpid())
tmp=a.out/'run.json.tmp'
tmp.write_text(json.dumps(run,indent=2))
os.replace(tmp,a.out/'run.json')
