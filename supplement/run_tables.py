"""Recompute subgroup and paired exchange summaries from authorized inputs. No network access required."""
import argparse
import csv
from pathlib import Path
import numpy as np

def numbers(data,key,shape):
    x=np.asarray(data[key],dtype=float)
    if x.shape!=shape or not np.isfinite(x).all():
        raise ValueError(f"Invalid shape or nonfinite entries in {key}. Expected {shape}.")
    if x.min()< -1e-8 or x.max()>(9 if key.startswith(('a_','b_')) else 24)+1e-8:
        raise ValueError(f"Out-of-range scores or losses in {key}")
    return x

def ccc(y,z):
    u=y-y.mean(-1,keepdims=True)
    v=z-z.mean(-1,keepdims=True)
    return 2*(u*v).mean(-1)/((u*u+v*v).mean(-1)+(y.mean(-1)-z.mean(-1))**2)

def interval(values,tests=1):
    return list(np.quantile(values,[.025/tests,1-.025/tests]))

def exact_p(d):
    # Exact two-sided sign flips, enumerated in two halves for memory efficiency.
    def sums(x):
        a=np.zeros(1)
        for v in x:
            a=np.concatenate([a+v,a-v])
        return a
    a,b=map(sums,np.array_split(d,2))
    b.sort()
    cutoff=abs(d.sum())-1.e-12
    if cutoff<=0:
        return 1.
    return min(1.,2*np.searchsorted(b,-cutoff-a,side='right').sum()/(len(a)*len(b)))

def tables(data):
    s7=[['evaluation','model','mae','mae_0_9','mae_10_14','mae_15_24']]
    s8=[['evaluation','score','mae_reduction','lo','hi','delta_ccc','ccc_lo','ccc_hi']]
    for key,title,r,n,counts in [('original','Original CV',3,218,(153,34,31)),('further','Further CV',10,218,(153,34,31)),
                               ('holdout','Holdout',1,30,(22,4,4)),('official','Official',1,56,(35,9,12))]:
        y=numbers(data,key+'_truth',(n,))
        bands=[y<10,(y>=10)&(y<15),y>=15]
        if tuple(int(mask.sum()) for mask in bands)!=counts:
            raise ValueError('Unexpected subgroup sizes for '+key)
        pred={}
        for model in ['Initial','Primary','Adjusted']:
            v=numbers(data,key+'_'+model.lower(),(r,n))
            pred[model]=v
            e=np.abs(v-y)
            s7.append([title,model,e.mean(),*[e[:,m].mean() for m in bands]])
        primary,adjusted=pred['Primary'],pred['Adjusted']
        diff=(abs(primary-y)-abs(adjusted-y)).mean(0)
        for label,d in [('All',diff),('10–14',diff[bands[1]])]:
            ix=np.random.default_rng(241217).integers(len(d),size=(19999,len(d)))
            row=[title,label,d.mean(),*interval(d[ix].mean(1))]
            if label=='All':
                def delta(i):
                    return (ccc(y[i],adjusted[:,i])-ccc(y[i],primary[:,i])).mean(0)
                boot=np.concatenate([delta(i) for i in np.array_split(ix,64)])
                row.extend([delta(slice(None)),*interval(boot)])
            else:
                row.extend(['—']*3)
            s8.append(row)
    cols=['pairs','own_mse','partner_mse','mse_reduction']
    s9a=[['evaluation',*cols,'bonferroni_lo','bonferroni_hi']]
    for key,n in [('2024',56),('42',54),('7',54),('holdout',6),('official',18)]:
        own,other=numbers(data,'a_'+key,(n,2)).T
        d=other-own
        ix=np.random.default_rng(260615).integers(n,size=(10000,n))
        s9a.append(['CV, seed '+key if key.isdigit() else key.title(),n,own.mean(),other.mean(),d.mean(),*interval(d[ix].mean(1),3)])
    s9b=[['model',*cols,'lo','hi','own_better','partner_better','ties','p_exact']]
    for key,label in [('source','Source only'),('centered','Centered')]:
        rng=np.random.default_rng(20261216)
        own,other=np.vstack([numbers(data,f'b_{key}_{n}',(n,2)) for n in [13,10]]).T
        d=other-own
        ix=np.column_stack([rng.integers(0,13,(30000,13)),rng.integers(13,23,(30000,10))])
        s9b.append([label,23,own.mean(),other.mean(),d.mean(),*interval(d[ix].mean(1)),
                     int((d>1e-10).sum()),int((d< -1e-10).sum()),int((abs(d)<=1e-10).sum()),exact_p(d)])
    return dict(S7=s7,S8=s8,S9A=s9a,S9B=s9b)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--project',type=Path,help='Original analysis workspace with authorized caches')
    inputs.add_argument('--arrays',type=Path,help='Restricted numeric NPZ in the documented order')
    parser.add_argument('--out',type=Path,required=True,help='New directory for aggregate CSVs')
    parser.add_argument('--check',type=Path,help='Compare rounded output with the supplied aggregate CSVs')
    args=parser.parse_args()
    if args.out.exists():
        parser.error('Choose an unused output directory.')
    if args.project:
        from workspace_inputs import collect
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):
            result=tables(collect(args.project))
    else:
        with np.load(args.arrays,allow_pickle=False) as data:
            result=tables(data)
    args.out.mkdir(parents=True)
    for name,rows in result.items():
        path=args.out/(name+'.csv')
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f)
            for row in rows:
                writer.writerow([f'{x:.9f}' if isinstance(x,(float,np.floating)) else x for x in row])
        if args.check:
            with (args.check/path.name).open(encoding='utf-8-sig',newline='') as f:
                ref=list(csv.reader(f))
            decimals=3 if name in ('S7','S8') else 5
            if len(rows)!=len(ref):
                raise ValueError('Row count mismatch in '+name)
            for i,(a,b) in enumerate(zip(rows,ref)):
                if len(a)!=len(b):
                    raise ValueError('Column count mismatch in '+name)
                for j,(x,y) in enumerate(zip(a,b)):
                    k=4 if j==10 else decimals
                    if (round(float(x),k)!=round(float(y),k) if isinstance(x,(float,np.floating)) else str(x)!=y):
                        raise ValueError(f'Mismatch in {name}, row {i+1}, column {j+1}')
        print(name,len(rows)-1,'rows','checked' if args.check else 'written')

if __name__=='__main__':
    main()
