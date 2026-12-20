"""Seven further pre-fixed repetitions to quantify sensitivity to splits; no tuning.
Report them separately as well as all ten additional runs. No new people."""
EXTRA=(11001,11002,11003,11004,11005,11006,11007)
if __name__=='__main__':
    from edaic_midband_retrain import ProcessPoolExecutor,init,job
    with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
        for msg in pool.map(job,[(s,k) for s in EXTRA for k in range(5)]):print(msg,flush=True)
