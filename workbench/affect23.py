"""Offline, transcript-indexed acoustic embeddings and three emotion proxies.
The Chinese unit is an answer recording. These are model outputs, not patient labels."""
from pathlib import Path
import os,re,sys,math,warnings
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
from scipy.io import wavfile
from scipy.signal import resample_poly
import numpy as np,pandas as pd
W=Path(__file__).resolve().parent
C=W/'renew23_local'
C.mkdir(exist_ok=True)
D=Path('F:/dataset')
RATE=16000
def cn_folder(pid):
    dirs=[p/str(pid) for p in (D/'CMDC').glob('part*') if re.fullmatch(r'part\d+',p.name) and (p/str(pid)).is_dir()]
    assert len(dirs)==1
    return dirs[0]
def groups(side):
    if side=='source':
        with np.load(W/'person20_local/source.npz') as a:return a['ids']
    with np.load(W/'cmdc_residual_cache_local.npz') as f:return np.r_[f['ids'],f['refs']]
def read(p):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',wavfile.WavFileWarning)
        rate,x=wavfile.read(p,mmap=True)
    assert rate in (RATE,3*RATE) and x.dtype==np.int16
    return x,rate
def windows(x,rate,a,b,cap):
    lo,hi=np.clip(np.rint(np.array([a,b])*rate).astype(int),0,len(x))
    width=min(3*rate,hi-lo)
    if width<rate*.66:return
    count=min(cap,max(1,(hi-lo)//width))
    for t in range(count):
        start=int(lo+(hi-lo)*(t+.5)/count-width*.5)
        seg=x[start:start+width].astype(np.float32)/32768.
        if seg.ndim==2:seg=seg.mean(1)
        if rate!=RATE:seg=resample_poly(seg,1,3)
        if seg.std()<=1.e-5:continue
        yield np.ascontiguousarray(seg,dtype=np.float32)
def person(side,pid):
    if side=='source':
        folder=D/'AVEC2019-EDAIC/data'/f'{pid}_P'
        df=pd.read_csv(folder/f'{pid}_Transcript.csv')
        t=df[df.Text.astype(str).str.strip().ne('')][['Start_Time','End_Time']].to_numpy()
        x,rate=read(folder/f'{pid}_AUDIO.wav')
        for a,b in t:yield b-a,list(windows(x,rate,a,b,3))
    else:
        folder=cn_folder(pid)
        audio={int(re.fullmatch(r'Q(\d+)-?',f.stem)[1]):f for f in folder.glob('Q*.wav')}
        for f in sorted(folder.glob('Q*.txt')):
            p=audio.get(int(f.stem[1:]))
            if p is None:yield 0.,[];continue
            x,rate=read(p);length=len(x)/rate
            yield length,list(windows(x,rate,0,length,7))
class Encoder:
    def __init__(self):
        MOD=next((W.parent/'hf_cache/hub').glob('models--audeering*/snapshots/6eba34a*'), None)
        if MOD is None:
            raise FileNotFoundError("Expected audeering snapshot 6eba34a* under hf_cache/hub")
        import torch
        from transformers import Wav2Vec2FeatureExtractor,Wav2Vec2Model
        from safetensors.torch import load_file
        from transformers.utils import logging
        logging.set_verbosity_error()
        torch.set_num_threads(2)
        self.t=torch
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.dtype=torch.bfloat16 if self.device=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
        self.net=Wav2Vec2Model.from_pretrained(MOD,local_files_only=True,dtype=self.dtype).eval().to(self.device)
        assert [self.net.config.id2label[i] for i in range(3)]==['arousal','dominance','valence']
        self.extract=Wav2Vec2FeatureExtractor.from_pretrained(MOD,local_files_only=True)
        raw=load_file(MOD/'model.safetensors')
        self.w={k.split('classifier.')[1]:v.to(self.device) for k,v in raw.items() if k.startswith('classifier.')}
        print('speech encoder',self.device,self.dtype,flush=True)
    def encode(self,x):
        torch=self.t
        with torch.inference_mode():
            t=self.extract(x,sampling_rate=RATE,padding=True,return_attention_mask=True,return_tensors='pt')
            mask=t.attention_mask.to(self.device)
            h=self.net(input_values=t.input_values.to(device=self.device,dtype=self.dtype),attention_mask=mask,output_hidden_states=True)
            m=self.net._get_feature_vector_attention_mask(h.last_hidden_state.shape[1],mask)
            w=m[:,:,None].float()
            def avg(v):return (v.float()*w).sum(1)/w.sum(1).clamp_min(1)
            final=avg(h.last_hidden_state);early=avg(h.hidden_states[4])
            def linear(z,k):return torch.nn.functional.linear(z,self.w[k+'.weight'],self.w[k+'.bias'])
            scores=linear(torch.tanh(linear(final,'dense')),'out_proj')
            result=torch.cat((scores,early,final),1).cpu().numpy()
            assert np.isfinite(result).all()
            return result
def path(side,i):return C/f'{side}_vad_{i:03d}.npz'
def run(side,net,batch=30,part=6,limit=None):
    ids=groups(side)
    todo=[i for i in range(len(ids)) if not path(side,i).exists()][:limit]
    for offset in range(0,len(todo),part):
        batch_ids=todo[offset:offset+part]
        arr=[];wav=[]
        for i in batch_ids:
            lens=[];turn=[0];start=len(wav)
            for length,a in person(side,ids[i]):
                lens.append(length);turn.append(turn[-1]+len(a));wav.extend(a)
            arr.append((i,start,np.array(lens),np.array(turn)))
        fn=np.empty((len(wav),2051),np.float32)
        ranks=np.argsort(list(map(len,wav)),kind='stable')
        for a in range(0,len(wav),batch):
            ix=ranks[a:a+batch]
            fn[ix]=net.encode([wav[i] for i in ix])
        for i,start,lens,turn in arr:
            tmp=path(side,i).with_suffix('.new.npz')
            f=fn[start:start+turn[-1]]
            np.savez_compressed(tmp,uid=ids[i],length=lens,offset=turn,vad=f[:,:3],emb=f[:,3:].astype(np.float16))
            tmp.replace(path(side,i))
        print(side,offset+len(batch_ids),'/',len(todo),len(wav),'clips',flush=True)
if __name__=='__main__':
    net=Encoder()
    for s in sys.argv[1:] or ['source','target']:run(s,net)

