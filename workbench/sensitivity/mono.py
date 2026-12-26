from pathlib import Path
import numpy as np, wave, torch, os
from scipy.signal import resample_poly
from transformers import AutoModel
D=Path(__file__).resolve().parent; W=D.parent
base=Path(os.environ["EDAIC_ROOT"])/'data'
cache=W/'ext_cache'
wt=W.parent/'hf_cache/models--facebook--wav2vec2-base-960h/snapshots/22aad52d435eb6dbaf354bdad9b0da84ce7d6156'
p=np.load(cache/'edaic_w2v.npz'); ids=p['pids']; X=p['w2v'].copy()
assert np.array_equal(ids,np.load(cache/'edaic_m3.npz')['pids'])
torch.set_num_threads(2)
mdl=AutoModel.from_pretrained(str(wt),local_files_only=True,dtype=torch.float16).eval().cuda()
@torch.inference_mode()
def encode(w):
    n=0;s=np.zeros(768);ss=np.zeros(768)
    for i in range(0,len(w),320000):
        x=w[i:i+320000]
        if len(x)<16000:continue
        y=mdl(torch.from_numpy(x).cuda().half()[None]).last_hidden_state[0].float().cpu().numpy()
        n+=len(y);s+=y.sum(0);ss+=(y*y).sum(0)
    assert n>0
    return np.r_[s/n,np.sqrt(np.maximum(ss/n-(s/n)**2,0))]
count=0
for i,j in enumerate(ids):
    f=base/f'{j}_P'/f'{j}_AUDIO.wav'
    with wave.open(str(f),'rb') as a:
        ch,hz=a.getnchannels(),a.getframerate()
        if (ch,hz)==(1,16000):continue
        assert (ch,hz,a.getsampwidth())==(2,48000,2)
        count+=1
        fn=D/f'mono_{i}.npy'
        if not fn.exists():
            raw=np.frombuffer(a.readframes(a.getnframes()),np.int16).astype('f').reshape(-1,2)
            mono=resample_poly(raw.mean(1)/32768.,1,3)
            np.save(fn,encode(mono))
        X[i]=np.load(fn)
        print(count,flush=True)
assert count==34 and np.isfinite(X).all()
np.savez(D/'uniform.npz',w2v=X,pids=ids)

