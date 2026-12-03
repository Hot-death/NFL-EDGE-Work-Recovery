'Temporal consistency from independently fitted half-season posterior draws.'
from pathlib import Path
import argparse, hashlib, json, tempfile, zipfile
import numpy as np
import pandas as pd

SOURCE='f64368ddcbd3bbcd7449d05776269f8fd9ea248597b436793f13a41a0fca64c2'
JOBS=['2021_early','2021_late','2022_early','2022_late']
ORIGINAL=dict(zip(JOBS,['attempt_8exjlfvl','attempt_vw7oca6i','attempt_enniw094','attempt_56ban55c']))

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read_json(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def manifest(folder,name):
    m=pd.read_csv(folder/name); require(len(m)>0 and m.file.is_unique,'Invalid manifest '+str(folder/name))
    for r in m.itertuples():
        require(Path(r.file).name==r.file and sha(folder/r.file)==r.sha256,'Hash mismatch '+str(folder/r.file))
    return m

def load(folder,job):
    manifest(folder,'Output_SHA256.csv'); m=manifest(folder,'Local_Posterior_SHA256.csv')
    q=read_json(folder/(job+'_QA.json')); c=read_json(folder/'Execution_Config.json')
    require(q['model']==job and q['convergence_pass'] and q['chains']==4 and q['draws']==2000 and q['tune']==2000 and q['divergences']==0 and q['max_rhat']<=1.01 and min(q['min_bulk_ess'],q['min_tail_ess'])>=400,'Convergence failed '+str(folder))
    require(c['job']==job and c['source_archive_sha256']==SOURCE and c['prior_sd']==0.1,'Config mismatch '+str(folder))
    name=job+'_Slope_Draws.npz'; require(name in set(m.file),'Draw file not in manifest')
    s=pd.read_csv(folder/(job+'_Player_Slopes.csv')); require(s.nflId.is_unique,'Duplicate player')
    with np.load(folder/name,allow_pickle=False) as f:
        ids=f['nflId'].astype('int64'); require(np.array_equal(ids,s.nflId.to_numpy()),'Player order mismatch')
        d={k:f[k] for k in ['deviation','total','fixed']}
    require(d['fixed'].shape==(4,2000),'Wrong fixed shape')
    for k in ['deviation','total']:
        require(d[k].shape==(4,2000,len(ids)) and np.isfinite(d[k]).all(),'Invalid draws')
        require(np.allclose(d[k].mean((0,1)),s[k+'_mean'],rtol=1e-10,atol=1e-12),'Mean mismatch')
    require(np.allclose(d['total'],d['deviation']+d['fixed'][:,:,None],rtol=1e-10,atol=1e-12),'Total slope mismatch')
    return s,d,dict(job=job,attempt=folder.name,draw_sha256=sha(folder/name),n=len(s),observations=int(s.n_obs.sum()))

def measures(x,y):
    x=np.asarray(x);y=np.asarray(y);xc=x-x.mean(axis=-1,keepdims=True);yc=y-y.mean(axis=-1,keepdims=True)
    cross=(xc*yc).sum(-1);xx=(xc**2).sum(-1);yy=(yc**2).sum(-1)
    with np.errstate(invalid='ignore',divide='ignore'):
        return np.stack([cross/np.sqrt(xx*yy),2*cross/(xx+yy),(np.sign(x)==np.sign(y)).mean(-1)],axis=-1)

def compute(s1,d1,s2,d2,season,label):
    j=s1.merge(s2,on='nflId',suffixes=('_early','_late'),validate='one_to_one');j=j[(j.n_obs_early>=20)&(j.n_obs_late>=20)].sort_values('nflId')
    require(len(j)=={2021:93,2022:89}[season],'Eligibility mismatch')
    a=pd.Index(s1.nflId).get_indexer(j.nflId); b=pd.Index(s2.nflId).get_indexer(j.nflId)
    rng=np.random.default_rng(20261201+season);boot=rng.integers(0,len(j),(2000,len(j)));perm=rng.permutation(8000)
    rows=[]
    for k in ['deviation','total']:
        x=j[k+'_mean_early'].to_numpy(); y=j[k+'_mean_late'].to_numpy(); point=measures(x,y);bt=measures(x[boot],y[boot])
        # Separate fits: pair independent posterior draws, preserving within-half joint player uncertainty.
        post=measures(d1[k].reshape(8000,-1)[:,a],d2[k].reshape(8000,-1)[perm][:,b])
        require(np.isfinite(bt).all() and np.isfinite(post).all(),'Undefined reliability')
        for i,m in enumerate(['Pearson_r','ICC3_1_consistency','sign_concordance']):
            lo,hi=np.quantile(bt[:,i],[.025,.975]);pl,pm,ph=np.quantile(post[:,i],[.025,.5,.975])
            rows.append(dict(likelihood=label,season=season,n_players=len(j),contrast=k,metric=m,point_estimate=point[i],conditional_player_bootstrap_lo=lo,conditional_player_bootstrap_hi=hi,posterior_mean=post[:,i].mean(),posterior_median=pm,posterior_lo=pl,posterior_hi=ph))
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);args=ap.parse_args();base=args.base
    rows=[];sources=[]
    for label,root in [('Student_t','Phase2E_Production_v2'),('Two_piece_Student_t','Phase2E_SkewT')]:
        data={}
        for job in JOBS:
            p=base/root/job
            if label=='Student_t': folders=[p/ORIGINAL[job]]
            else: folders=sorted(p.glob('attempt_*')); folders=[f for f in folders if f.is_dir() and (f/(job+'_QA.json')).is_file() and read_json(f/(job+'_QA.json')).get('convergence_pass')]
            require(len(folders)==1,'Expected exactly one qualifying attempt for '+str(p))
            s,d,src=load(folders[0],job);data[job]=(s,d);sources.append(dict(likelihood=label,**src))
        for season in [2021,2022]:rows+=compute(*data[f'{season}_early'],*data[f'{season}_late'],season,label)
    out=Path(tempfile.mkdtemp(prefix='Phase2E_Reliability_',dir=base));pd.DataFrame(rows).to_csv(out/'Reliability.csv',index=False);pd.DataFrame(sources).to_csv(out/'Sources.csv',index=False)
    (out/'Interpretation.txt').write_text('Point estimates compare posterior means. Bootstrap intervals are conditional on those means; posterior intervals propagate joint within-half draws across independent fits, conditional on the observed eligible players. Neither is a population latent reliability model. Direction concordance of total slopes may be inflated by the shared fixed effect. Negative ICC is retained. Diagnostics read from saved summaries, not recomputed from NetCDF.\n',encoding='utf-8')
    (out/'temporal_consistency.py').write_bytes(Path(__file__).read_bytes())
    pd.DataFrame([dict(file=p.name,sha256=sha(p)) for p in sorted(out.iterdir())]).to_csv(out/'Output_SHA256.csv',index=False)
    dest=out.with_suffix('.zip');
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):z.write(p,p.name)
    print('Output archive:',dest)
if __name__=='__main__':main()
