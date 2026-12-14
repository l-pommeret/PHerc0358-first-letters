# d2_infer.py : inkfond_held0841_A (Reader V3 fine-tuned on 1447 w058/w060, no 0358) on the whole geom chart, read + reversed-order control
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
target=8.64; depth=17
c=full.shape[0]//2; z=(np.arange(depth)-depth//2)*target/9.362+c; lo=np.floor(z).astype(int); fr=z-lo
nh,nw=round(h*9.362/target),round(w*9.362/target); win=np.empty((depth,nh,nw),np.uint8)
for k in range(depth):
    q=full[lo[k]].astype(np.float32)*(1-fr[k])+full[lo[k]+1].astype(np.float32)*fr[k]
    win[k]=np.clip(cv2.resize(q,(nw,nh),interpolation=cv2.INTER_LINEAR)+.5,0,255).astype(np.uint8)
print('window',win.shape,flush=True)
runner=VillaFast('/people/pommeret/vesuvius/models/reader-v3/reader-v3.pth',amp='fp16',channels_last=True)
state=load_file('/workdir/pommeret/ink0306/prix_out/inkfond_sol/models/held0841_A.safetensors'); state=state.get('state',state) if isinstance(state,dict) and 'state' in state else state
res=runner.model.load_state_dict(state,strict=False); assert not res.unexpected_keys and all('.all_modules.' in k for k in res.missing_keys),res
info={}
for face in ['read','reversed']:
    t0=time.time(); vol=np.ascontiguousarray(win[::-1] if face=='read' else win)  # same convention as run_one: 'read' = reversed plane index
    mp,nt=runner.predict(None,0,window=(vol,vol),batch=4,tta='mirror4',overlap=.5); mp=mp.astype(np.float32)/255
    mp=cv2.resize(mp,(w,h),interpolation=cv2.INTER_LINEAR); mp[~valid]=np.nan
    np.savez_compressed(f'{O}/inkfond_held0841_A_geom_{face}.npz',array=mp.astype(np.float16))
    info[face]=dict(seconds=time.time()-t0,tiles=int(nt),mean=float(np.nanmean(mp)),p99=float(np.nanpercentile(mp,99)))
    print('MAP_DONE',face,info[face],flush=True)
json.dump(dict(model='inkfond_held0841_A',surface='fable0358_geom PHerc0358_siteB_X5b_geom_tout_y_compris_non_soutenu.tifxyz',chart_shape=[h,w],target_um=target,depth=depth,tta='mirror4',passes=info,
  note='chart = mesh nodes x4 bilinear (1 px = 1 voxel), normals from mesh derivatives, oriented like the X5c chart (median dot 0.9997 on the overlap); read = same plane convention as modeles_zone run_one'),open(O+'/LISEZ_MOI.json','w'),indent=1)
print('DONE',flush=True)
