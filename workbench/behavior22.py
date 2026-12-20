"""Language-conditioned changes in speech relative to the same interview.
No role-label or questionnaire columns are loaded from the low-level caches."""
from focus22_features import OUT,W,CACHE,FOCUS,TARGET,J,centered,softmax
from safe22 import np,pd,save,load_folds,get_inputs,threadpool_limits,unit_gram,solve
from seven21_results import read
from seven21_model import pr
from focus22_study import evaluate,complete,centers

def measurements(pid):
    def pull(view,*keys):
        with np.load(W/'ext_cache'/('edaic_'+view+'.npz')) as f:
            lut={str(k):j for j,k in enumerate(f['pids'])}
            idx=[lut[str(i)] for i in pid]
            return [np.nan_to_num(f[k][idx].astype(float)) for k in keys]
    a,v=pull('win_av','winA','winV')
    static=pull('av','audio','visual')
    seq=np.linspace(-1,1,8)
    def across(x):
        avg=x.mean(1)
        trend=np.einsum('ntd,t->nd',x,seq)/np.sum(seq**2)
        scale=x.std(1)
        rough=np.diff(x,axis=1).std(1)
        return np.column_stack([trend,scale,rough])
    with np.load(W/'edaic_audio_text_role_detector/local_turn_audio_with_retrospective.npz') as f, np.load(CACHE/'source.npz') as old,np.load(OUT/'source.npz') as g:
        np.testing.assert_array_equal(f['pids'],old['ids']);np.testing.assert_array_equal(f['pids'],g['ids'])
        np.testing.assert_array_equal(f['offsets'],old['offset'])
        lookup={str(k):i for i,k in enumerate(f['pids'])}
        off=f['offsets'];voice=f['acoustic'].astype(float);timing=f['timing'].astype(float)
        sim=g['sim'].astype(float);qual=g['qual']
    valid=voice[:,-1]>0;voice=voice[:,:-1]
    dynamics=[];contrast=[];rhythm=[];permuted=[];aligned=[]
    for i in pid:
        k=lookup[str(i)];s=slice(off[k],off[k+1])
        raw=voice[s];t=timing[s]
        # Turn duration and bounded inter-turn offsets are only timing proxies.
        w=(qual[s]*valid[s]);w=w/w.sum()
        center=lambda x:(x-w@x)
        def norm(x):
            u=center(x)
            return np.clip(u/np.sqrt(w@(u*u)).clip(1e-5),-4,4)
        z=norm(np.column_stack((raw,t[:,1:])))
        x=sim[s]
        pos=.5*(x[:,:,0]+x[:,:,3]);neg=.5*(x[:,:,1]+x[:,:,4])
        topic=norm(centered(.5*(pos+neg)))
        alpha=softmax(1.5*topic+np.log(w[:,None]+1.e-12),axis=0)
        signed=norm(pos-neg)
        scaled=alpha*signed
        aligned.append(centered((alpha.T@z)[None])[0])
        contrast.append(centered((scaled.T@z)[None])[0])
        permuted.append(centered((scaled.T@np.roll(z,len(z)//2,axis=0))[None])[0])
        dynamics.append(np.r_[norm(t[:,:1]).ravel()@(z*w[:,None]),np.diff(z,axis=0).std(0)])
        rhythm.append(np.r_[w@t[:,1:],(w@center(t[:,1:])**2)**.5,np.quantile(t[:,1:],[.2,.5,.8],axis=0).ravel(),np.diff(t[:,1:],axis=0).std(0)])
    views=dict(sound=static[0],face=static[1],voice_change=across(a),face_change=across(v),time=np.stack(rhythm),
       within=np.stack(dynamics),speech_topic=np.stack(aligned),speech_sign=np.stack(contrast),sham=np.stack(permuted))
    assert all(np.isfinite(d).all() for d in views.values())
    return views
def grams(data,tr,te):
    kernels={k:unit_gram(x.reshape(len(x),-1),tr,te) for k,x in data.items()}
    def avg(*names):return np.mean([kernels[k] for k in names],axis=0)
    kernels['av_static']=avg('sound','face')
    kernels['av_changes']=avg('voice_change','face_change','within','time')
    kernels['av']=avg('av_static','av_changes','speech_sign','speech_topic')
    return kernels

def head(data,tr,te,m,y):
    y=y[:,FOCUS];r=centered(y-pr(centers(y),y.sum(1)))
    kernels=grams(data,tr,te);n=len(tr);out={}
    for k,K in kernels.items():
        w=K[n:]@solve(K[:n]+16*np.eye(n),r,assume_a='pos')
        out[k]=pr(m+w,m.sum(1))
    for k in ('speech_topic','speech_sign','sham'):
        # Shared readout across symptom contrasts.
        x=data[k];p=x[tr].mean(0);a=(x[tr]-p).reshape(n*3,-1)
        sd=a.std(0).clip(1.e-6);z=a/sd;d=z.shape[1]
        beta=solve(z.T@z+64*d*np.eye(d),z.T@r.ravel(),assume_a='pos')
        out[k+'_shared']=pr(m+(x[te]-p)@(beta/sd),m.sum(1))
    return out
def run(stage):
    from safe22 import group_rows
    pid,labels,*_=get_inputs(stage);views=measurements(pid)
    y,_,_,z=read(stage);idx=group_rows(stage,pid)
    reg={k:z[k] for k in ['template','capacity_duet']};rep={}
    for seed,tr,te,_,s,u,q,b,w in load_folds(stage,pid):
        rr=rep.setdefault(seed,len(rep));row=np.searchsorted(idx,te)
        m=z['template'][rr,row];other=z['capacity_duet'][rr,row]
        for k,p in head(views,tr,te,m[:,FOCUS],labels[tr]).items():
            a=reg.setdefault(k,np.full_like(z['template'],np.nan))
            a[rr,row]=complete(m,other,p)
    tab=evaluate(stage,y,reg)
    np.savez_compressed(OUT/('beh_'+stage+'.npz'),**reg)
    return tab
if __name__=='__main__':
    with threadpool_limits(limits=2):
        t=run('original')
        save(t,'表294_非语言动态与话轮内对照_三项开发筛选')
        print(t.sort_values('mse').iloc[:,[1,7,8,9,14,15,16]].round(6).to_string(index=False))

