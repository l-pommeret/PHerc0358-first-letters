# d2_infer_rectina.py M... : Rectina m1-m4 (evilaliv3/rectina, CC BY-NC 4.0, never trained on 0358/0841/1447) on the whole geom chart, read + reversed-order control (same pipeline as Reader V3)
import os, sys, json, time, numpy as np
T='/dev/shm/pommeret_deroule_inkfond'; O='/workdir/pommeret/ink0306/prix_out/deroule_inkfond'
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='4'
for k in ['XDG_CACHE_HOME','TORCH_HOME','HF_HOME']: os.environ[k]=T+'/cache'
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,'/workdir/pommeret/ink0306/prix_out/modeles_zone/scripts'); sys.dont_write_bytecode=True
import torch, cv2
from fastink_local import VillaFast
from safetensors.torch import load_file
from dataclasses import replace
torch.cuda.set_per_process_memory_fraction(9*2**30/torch.cuda.get_device_properties(0).total_memory)
os.makedirs(O,exist_ok=True)
full=np.load(T+'/stack.npy',mmap_mode='r'); valid=np.load(T+'/chart.npz')['valid']; h,w=valid.shape
target=9.362; depth=17
c=full.shape[0]//2; z=(np.arange(depth)-depth//2)*target/9.362+c; lo=np.floor(z).astype(int); fr=z-lo
nh,nw=round(h*9.362/target),round(w*9.362/target); win=np.empty((depth,nh,nw),np.uint8)
for k in range(depth):
    q=full[lo[k]].astype(np.float32)*(1-fr[k])+full[lo[k]+1].astype(np.float32)*fr[k]
    win[k]=np.clip(cv2.resize(q,(nw,nh),interpolation=cv2.INTER_LINEAR)+.5,0,255).astype(np.uint8)
print('window',win.shape,flush=True)
CK=dict(m1='m1/ckpt_130001.pth',m2='m2/ckpt_020000.pth',m3='m3/ckpt_040000.pth',m4='m4/ckpt_020000.pth')
allinfo={}
for m in sys.argv[1:]:
  runner=VillaFast('/dev/shm/pommeret_rectina/'+CK[m],amp='fp16',channels_last=True)
  print('MODEL',m,'patch',runner.cfg.patch_size,'depth',runner.cfg.input_depth,flush=True)
  info={}
  for face in ['read','reversed']:
      t0=time.time(); vol=np.ascontiguousarray(win[::-1] if face=='read' else win)  # same convention as run_one: 'read' = reversed plane index
      mp,nt=runner.predict(None,0,window=(vol,vol),batch=4,tta='mirror4',overlap=.5); mp=mp.astype(np.float32)/255
      mp=cv2.resize(mp,(w,h),interpolation=cv2.INTER_LINEAR); mp[~valid]=np.nan
      np.savez_compressed(f'{O}/rectina_{m}_geom_{face}.npz',array=mp.astype(np.float16))
      info[face]=dict(seconds=time.time()-t0,tiles=int(nt),mean=float(np.nanmean(mp)),p99=float(np.nanpercentile(mp,99)))
      print('MAP_DONE',face,info[face],flush=True)
  allinfo[m]=info; del runner; torch.cuda.empty_cache()
json.dump(dict(model='rectina '+' '.join(sys.argv[1:]),surface='fable0358_geom PHerc0358_siteB_X5b_geom_tout_y_compris_non_soutenu.tifxyz',chart_shape=[h,w],target_um=target,depth=depth,tta='mirror4',passes=allinfo,
  note='Rectina checkpoints from huggingface.co/evilaliv3/rectina (sha256 in /dev/shm/pommeret_rectina/sha.txt); single centred 17-plane window (the card averages 7 starts); chart = mesh nodes x4 bilinear (1 px = 1 voxel), normals from mesh derivatives, oriented like the X5c chart (median dot 0.9997 on the overlap); read = same plane convention as modeles_zone run_one'),open(O+'/LISEZ_MOI_rectina.json','w'),indent=1)
print('DONE',flush=True)
