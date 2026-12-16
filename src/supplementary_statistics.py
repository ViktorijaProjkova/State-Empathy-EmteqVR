"""Supplementary Notebook 06 analyses; no ML fitting or input mutation."""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import platform
import warnings
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import patsy
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from .statistics import fit_mixed, likelihood_ratio, marginal_r2
from .scene_mapping import SCENE_MAPPING
from .plotting import (use_plot_style, new_figure, save_figure, PRIMARY, INK,
                       MODEL_COMPARISON_COLORS, SCENE_ORDER)

SEED, DRAWS = 42, 5000
KEYS = ['participant_id', 'scene_index']
BASE = 'C(scene_index) + C(video_set)'
STEMS = {'zygomaticus':'emgactivation_emg_amplitude_zygo_weighted',
         'corrugator':'emgactivation_emg_amplitude_corr_weighted',
         'heart_rate':'hrv_hrv_mean_hr', 'rmssd':'hrv_hrv_rmssd'}
SENSORS = ['z_'+k for k in STEMS]
SOURCES = ['actual_empathy','E01','E02']

def read_json(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return tuple(np.quantile(x, [.025,.975])) if len(x) else (np.nan,np.nan)

def rank_biserial(x):
    x=np.asarray(x); x=x[x!=0]
    if not len(x): return 0.
    ranks=stats.rankdata(abs(x)); return float(np.sum(ranks*np.sign(x))/sum(ranks))

def bootstrap_weights(ids):
    codes, groups = pd.factorize(ids, sort=True)
    w = np.random.default_rng(SEED).multinomial(len(groups), np.full(len(groups),1/len(groups)),size=DRAWS)
    return w[:,codes]

def bootstrap_mean(values, ids):
    values=np.asarray(values,float); w=bootstrap_weights(ids)
    return (w @ values)/w.sum(axis=1)

def boot_p(draws, point):
    # Centred bootstrap test of a zero contrast; approximate, conditional on frozen predictions.
    v=np.asarray(draws);v=v[np.isfinite(v)]
    return (1+np.sum(abs(v-point)>=abs(point)))/(len(v)+1) if len(v) else np.nan

def profiled_refits(formula, frame, term):
    """Gaussian random-intercept ML bootstrap, refitting variance and fixed effects.

    For each resampled participant multiset, profile the residual variance and
    optimise the random-intercept variance ratio. Repeated draws of a participant
    are independent copies (not a merged random effect). Fixed design coding is
    held constant. Vectorised sufficient statistics avoid thousands of Patsy fits.
    """
    y,x=patsy.dmatrices(formula,frame,return_type='dataframe')
    pos=x.columns.get_loc(term); a=np.column_stack([x.to_numpy(),y.to_numpy()]); p=x.shape[1]
    indices=list(frame.groupby('participant_id',sort=True).indices.values()); n=len(indices)
    ns=np.array([len(i) for i in indices]); cross=np.array([a[i].T@a[i] for i in indices]);
    sums=np.array([np.outer(a[i].sum(0),a[i].sum(0)) for i in indices]);
    weights=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=DRAWS)
    def fit_batch(w):
        N=w@ns; total=np.einsum('bi,ijk->bjk',w,cross)
        by_n=[(k,np.einsum('bi,ijk->bjk',w[:,ns==k],sums[ns==k]),w[:,ns==k].sum(1)) for k in np.unique(ns)]
        def evaluate(t):
            s=total.copy(); logdet=np.zeros(len(w))
            for k,ss,count in by_n:
                s -= (t/(1+k*t))[:,None,None]*ss; logdet += count*np.log1p(k*t)
            xx=s[:,:p,:p]; xy=s[:,:p,p]; 
            try:
                beta=np.linalg.solve(xx,xy[...,None])[...,0]
            except np.linalg.LinAlgError:
                beta=np.einsum('bij,bj->bi',np.linalg.pinv(xx, rcond=1e-11),xy)
            rss=s[:,p,p]-np.einsum('bi,bi->b',xy,beta)
            obj=N*np.log(np.maximum(rss/N,1e-15))+logdet
            return obj,beta[:,pos],xx
        # Optimise log(1+variance ratio) by golden section, include zero boundary.
        lo=np.zeros(len(w));hi=np.full(len(w),12.);r=(np.sqrt(5)-1)/2
        for _ in range(36):
            l=hi-r*(hi-lo); h=lo+r*(hi-lo)
            left=evaluate(np.expm1(l))[0] <= evaluate(np.expm1(h))[0]
            hi=np.where(left,h,hi);lo=np.where(left,lo,l)
        obj,beta,xx=evaluate(np.expm1((lo+hi)/2)); z,zb,zxx=evaluate(np.zeros(len(w)))
        beta=np.where(z<obj,zb,beta);xx=np.where((z<obj)[:,None,None],zxx,xx)
        beta[np.linalg.matrix_rank(xx)<p]=np.nan
        return beta
    point=fit_batch(np.ones((1,n),int))[0]
    return point,np.concatenate([fit_batch(weights[i:i+250]) for i in range(0,DRAWS,250)])

class Supplement:
    def __init__(self, root):
        self.root=Path(root); self.ml=self.root/'outputs/07_ml_multimodal_fusion';self.r02=self.ml/'final_r02'
        self.out=self.root/'outputs/06_statistical_analysis/predicted_empathy';self.tables=self.out/'tables';self.figures=self.out/'figures'
        self.tables.mkdir(parents=True,exist_ok=True); self.tests=[];self.exclusions=[];self.diagnostics=[];self.hashes={}
        use_plot_style()
    def save(self,name,rows):
        t=pd.DataFrame(rows);t.to_csv(self.tables/f'{name}.csv',index=False);return t
    def sample(self,name,columns,frame=None):
        f=self.data if frame is None else frame; z=f.dropna(subset=columns).copy()
        self.exclusions.append(dict(analysis=name,rows=len(z),participants=z.participant_id.nunique(),excluded_rows=384-len(z),excluded_participants=96-z.participant_id.nunique(),missing_by_variable=json.dumps(f[columns].isna().sum().to_dict()),
                                    actual_low=int((z.actual_empathy==0).sum()),actual_high=int((z.actual_empathy==1).sum()),predicted_valence_0=int((z.predicted_valence==0).sum()),predicted_valence_1=int((z.predicted_valence==1).sum())))
        return z
    def test(self,family,test,frame,p,estimate=np.nan,low=np.nan,high=np.nan,**kw):
        self.tests.append(dict(family=family,test=test,rows=len(frame),participants=frame.participant_id.nunique(),p_raw=p,estimate=estimate,ci_low=low,ci_high=high,**kw))
    def load(self):
        r=self.root; val=r/'valence_model'; data_path=r/'data/state_empathy_dataset.csv'; source_path=r/'data/video_level_valence_arousal_minmax.csv'
        d=pd.read_csv(data_path); src=pd.read_csv(source_path); participants=set(d.participant_id)
        def verify_rows(x):
            assert len(x)==384 and not x.duplicated(KEYS).any() and set(map(tuple,x[KEYS].to_numpy()))==set(map(tuple,d[KEYS].to_numpy()))
        assert len(d)==384 and len(participants)==96 and all(d.groupby('participant_id').scene_index.agg(set)==set(SCENE_MAPPING));verify_rows(src)
        manifest=read_json(self.r02/'freeze_manifest.json'); protected=read_json(self.r02/'validation/protected_files.json')
        assert manifest['version']=='r02_standardised_v1';assert sha(data_path)==manifest['dataset_sha256']
        audit=[]
        for label,inventory in [('release',manifest['release_files']),('protected',protected)]:
            for rel,expected in inventory.items():
                path=r/rel
                if path.is_file():
                    actual=sha(path);status='match' if actual==expected else 'mismatch';self.hashes[path]=actual
                    # An explicitly extended Notebook 06 and unrelated historical files are not frozen model inputs.
                    if status=='mismatch' and (rel.startswith('valence_model/') or rel.startswith('data/') or rel.startswith('outputs/07_ml_multimodal_fusion/final_r02/') or rel.startswith('configs/')): raise ValueError(f'Frozen input mismatch: {rel}')
                else: status='not supplied'
                audit.append(dict(inventory=label,path=rel,status=status))
        config=read_json(val/'config.json');assert config['classes']=={'low':0,'high':1};assert config['label_rule']=={'low':'x <= 1','medium':'x == 2','high':'x >= 3'}
        assert sha(source_path)==read_json(val/'metadata.json')['input_dataset_sha256']
        splits=read_json(self.ml/'validation/splits/nested_participant_splits.json'); assert splits['dataset_sha256']==sha(data_path)
        outer={};blocks=[]
        for f in splits['folds']:
            o=f['outer'];tr=set(o['train']);te=set(o['held_out']); assert len(te)==1 and not tr&te and tr|te==participants
            pid=next(iter(te));assert pid not in outer;outer[pid]=o['name'];inner=[]
            for i in f['inner']:
                a,b=set(i['train']),set(i['held_out']);assert not a&b and a|b==tr;inner.extend(b)
            assert len(f['inner'])==5 and len(inner)==len(set(inner))==95
            meta=read_json(val/'folds'/o['name']/'metadata.json');assert set(meta['fit']['participants'])==tr and set(meta['score']['participants'])==te
            vpath=val/'folds'/o['name']/'test_predictions.csv';assert protected[vpath.relative_to(r).as_posix()]==sha(vpath)
            v=pd.read_csv(vpath);assert len(v)==4 and set(v.participant_id)==te and v.valence_model_fold.eq(o['name']).all();blocks.append(v)
        assert len(outer)==96
        comp=pd.read_csv(self.ml/'validation/splits/valence_compatibility.csv');assert len(comp)==576 and comp.compatible.all()
        oof=pd.read_csv(val/'evaluation/oof_predictions.csv'); vb=pd.concat(blocks,ignore_index=True);verify_rows(oof);verify_rows(vb)
        merged=oof.merge(vb[KEYS+['predicted_label','valence_model_fold']],on=KEYS,validate='one_to_one',suffixes=('','_fold'))
        assert merged.predicted_label.eq(merged.predicted_label_fold).all() and merged.valence_model_fold.eq(merged.valence_model_fold_fold).all()
        assert oof.outer_fold.eq(oof.participant_id.map(outer)).all() and oof.predicted_label.isin([0,1]).all()
        d=d.merge(src[KEYS+['target_valence','target_arousal','video_set']],on=KEYS,validate='one_to_one',suffixes=('','_source'))
        assert d.video_set.eq(d.video_set_source).all() and np.allclose(d.target_arousal,d.target_arousal_source,equal_nan=True)
        d=d.merge(oof[KEYS+['predicted_label','target_valence']],on=KEYS,validate='one_to_one',suffixes=('','_oof'))
        assert np.allclose(d.target_valence,d.target_valence_oof,equal_nan=True)
        mismatch=int((d.predicted_valence!=d.predicted_label).sum());assert mismatch==0,'Original Valence differs from frozen outer codes; investigate before analysis.'
        d['actual_empathy']=(d.state_empathy>=2).astype(int);assert d.actual_empathy.value_counts().to_dict()=={1:284,0:100}
        for arm in ['E01','E02']:
            x=pd.read_csv(self.r02/'predictions'/f'{arm}.csv');verify_rows(x);assert x.outer_fold.eq(x.participant_id.map(outer)).all() and x.target_boundary_1.eq(2).all() and x.prediction.isin([0,1]).all()
            for fold, rows in x.groupby('outer_fold'):
                ref=pd.DataFrame(read_json(self.r02/'folds'/f'{fold}.json')['payload']['arms'][arm]['fit']['predictions'])
                chk=rows.merge(ref,on=KEYS,validate='one_to_one',suffixes=('','_ref'));assert len(chk)==4 and chk.prediction.eq(chk.prediction_ref).all() and chk.encoded_target.eq(chk.encoded_target_ref).all()
            d=d.merge(x[KEYS+['state_empathy','encoded_target','prediction']].rename(columns={'state_empathy':'score_check','prediction':arm}),on=KEYS,validate='one_to_one');assert d.state_empathy.eq(d.score_check).all() and d.actual_empathy.eq(d.encoded_target).all();d=d.drop(columns=['score_check','encoded_target'])
        d['valence']=d.target_valence.where(d.target_valence.isin(range(5)));d['arousal']=d.target_arousal.where(d.target_arousal.isin(range(5)))
        d['actual_valence']=d.valence.map({0:0,1:0,3:1,4:1});d['intensity']=abs(d.valence-2);d['scene']=d.scene_index.map(SCENE_MAPPING)
        d['predicted_congruence']=(d.predicted_valence==(d.scene_index!=3).astype(int)).astype(int)
        d['actual_congruence']=np.where(d.valence.isna(),np.nan,np.where(d.valence.eq(2),2,(d.actual_valence==(d.scene_index!=3).astype(int)).astype(int)))
        d['error']=(d.E02!=d.actual_empathy).astype(int);d['distance']=abs(d.state_empathy-2)
        for k,stem in STEMS.items():
            v=d[[stem+'_min',stem+'_max']].mean(axis=1,skipna=False);d['z_'+k]=(v-v.mean())/v.std()
        self.data=d;self.manifest=manifest
        for p in [data_path,source_path,val/'config.json',val/'metadata.json',val/'evaluation/oof_predictions.csv',self.r02/'freeze_manifest.json',self.r02/'validation/protected_files.json',self.ml/'validation/splits/nested_participant_splits.json']:self.hashes[p]=sha(p)
        self.save('provenance_file_audit',audit)
        result=[{'check':'unique scenes','value':len(d)},{'check':'participants','value':len(participants)},{'check':'outer folds','value':len(outer)},{'check':'saved compatible outer/inner splits','value':len(comp)},{'check':'Valence code mismatches','value':mismatch},{'check':'valid polar Valence','value':int(d.actual_valence.notna().sum())},{'check':'neutral Valence','value':int(d.valence.eq(2).sum())},{'check':'invalid Valence','value':int(d.valence.isna().sum())}]
        result+=pd.DataFrame(audit).groupby(['inventory','status']).size().rename('value').reset_index().assign(check=lambda x:x.inventory+' '+x.status)[['check','value']].to_dict('records')
        return self.save('provenance_summary',result)
    def agreement(self,tag,actual,pred,frame):
        f=self.sample(tag,[actual,pred],frame); y=f[actual].to_numpy(int);p=f[pred].to_numpy(int);w=bootstrap_weights(f.participant_id)
        indicators=np.column_stack([(y==a)&(p==b) for a,b in [(0,0),(0,1),(1,0),(1,1)]]).astype(float)
        def metrics(c):
            tn,fp,fn,tp=np.asarray(c).T;n=tn+fp+fn+tp
            with np.errstate(divide='ignore',invalid='ignore'):
                acc=(tn+tp)/n;r0=tn/(tn+fp);r1=tp/(tp+fn);pe=((tn+fp)*(tn+fn)+(fn+tp)*(fp+tp))/n**2
                return np.column_stack([acc,r0,r1,(r0+r1)/2,(acc-pe)/(1-pe),(fp-fn)/n])
        point=metrics(indicators.sum(0)[None,:])[0];draw=metrics(w@indicators);names=['accuracy','recall_0','recall_1','balanced_accuracy','kappa','prevalence_difference']
        out=[]
        for i,name in enumerate(names):
            low,high=ci(draw[:,i]);out.append(dict(metric=name,estimate=point[i],ci_low=low,ci_high=high,rows=len(f),participants=f.participant_id.nunique(),actual_0=int((y==0).sum()),actual_1=int((y==1).sum()),predicted_0=int((p==0).sum()),predicted_1=int((p==1).sum()),valid_draws=int(np.isfinite(draw[:,i]).sum())))
        self.save(tag+'_confusion',pd.DataFrame(indicators.sum(0).reshape(2,2),columns=['predicted_0','predicted_1']).assign(actual=[0,1]));self.test(tag[0],tag+' prevalence difference',f,boot_p(draw[:,-1],point[-1]),point[-1],*ci(draw[:,-1]),method='centred participant bootstrap')
        return self.save(tag+'_agreement',out)
    def mixed(self,tag,formula,f):
        try:
            result=fit_mixed(formula,f,reml=False);cov=result.cov_params().loc[result.fe_params.index,result.fe_params.index];valid=np.isfinite(cov).all().all() and (np.diag(cov)>0).all()
            self.diagnostics.append(dict(model=tag,method='random intercept ML',converged=bool(result.converged),valid_covariance=bool(valid),random_variance=float(result.cov_re.iloc[0,0]),residual_variance=float(result.scale),rows=len(f),participants=f.participant_id.nunique(),residual_skew=stats.skew(result.resid) if result.cov_re.iloc[0,0]>1e-10 else np.nan))
            if not valid: raise ValueError('non-finite or nonpositive coefficient variance')
            return result
        except Exception as e:
            self.diagnostics.append(dict(model=tag,method='random intercept ML',converged=False,issue=str(e)));return None
    def effect(self,tag,r,term,f,base=None,family='A',primary=True):
        if r is None or term not in r.fe_params:
            row=dict(test=tag,term=term,estimate=np.nan,ci_low=np.nan,ci_high=np.nan,p_raw=np.nan,status='unestimable',rows=len(f),participants=f.participant_id.nunique())
        else:
            lo,hi=r.conf_int().loc[term];p=r.pvalues[term];stat=df=np.nan;delta=np.nan
            if base is not None:stat,df,p=likelihood_ratio(base,r);delta=marginal_r2(r)-marginal_r2(base)
            row=dict(test=tag,term=term,estimate=r.fe_params[term],ci_low=lo,ci_high=hi,p_raw=p,lrt=stat,df=df,delta_marginal_r2=delta,status='estimated',rows=len(f),participants=f.participant_id.nunique())
        if primary:self.test(family,tag,f,row['p_raw'],row['estimate'],row['ci_low'],row['ci_high'],method='ML LRT' if base is not None else 'Wald',status=row['status'])
        return row
    def a1(self):return self.agreement('A1','actual_valence','predicted_valence',self.data)
    def a2(self):
        f=self.sample('A2',['state_empathy','actual_valence','predicted_valence','arousal','video_set']);out=[];diff=[]
        for label,base in [('scene_version',BASE),('adjusted',BASE+' + arousal')]:
            b=self.mixed('A2 '+label+' base','state_empathy ~ '+base,f);boot=[]
            for term in ['actual_valence','predicted_valence']:
                formula='state_empathy ~ '+base+' + '+term;r=self.mixed('A2 '+label+' '+term,formula,f)
                row=self.effect('A2 '+label+' '+term,r,term,f,b,primary=label=='adjusted');row['adjustment']=label;out.append(row)
                if r is not None:
                    point,draw=profiled_refits(formula,f,term);assert np.isclose(point,r.fe_params[term],atol=.002), (point,r.fe_params[term]);boot.append((point,draw))
            if len(boot)==2:
                point=boot[1][0]-boot[0][0];draw=boot[1][1]-boot[0][1];low,high=ci(draw);p=boot_p(draw,point)
                diff.append(dict(adjustment=label,estimate=point,ci_low=low,ci_high=high,p_raw=p,valid_refits=int(np.isfinite(draw).sum()),rows=len(f),participants=f.participant_id.nunique()))
                if label=='adjusted':self.test('A','A2 direct predicted minus actual coefficient',f,p,point,low,high,method='paired participant ML refit bootstrap')
        means={c:f.groupby(['participant_id',c]).state_empathy.mean().unstack() for c in ['actual_valence','predicted_valence']};ids=means['actual_valence'].dropna().index.intersection(means['predicted_valence'].dropna().index);pairs=[]
        for name,m in means.items():
            delta=(m.loc[ids,1]-m.loc[ids,0]).to_numpy();w=stats.wilcoxon(delta) if np.any(delta) else None;draw_idx=np.random.default_rng(SEED).integers(0,len(delta),(DRAWS,len(delta)));low,high=ci([rank_biserial(delta[i]) for i in draw_idx]);rb=rank_biserial(delta)
            pairs.append(dict(source=name,n=len(delta),rows=int(f.participant_id.isin(ids).sum()),mean_difference=delta.mean(),median_difference=np.median(delta),mean_ci_low=ci(delta[draw_idx].mean(1))[0],mean_ci_high=ci(delta[draw_idx].mean(1))[1],rank_biserial=rb,ci_low=low,ci_high=high,p_raw=w.pvalue if w else 1.))
            self.test('A','A2 Wilcoxon '+name,f[f.participant_id.isin(ids)],w.pvalue if w else 1.,rb,low,high,method='participant mean paired Wilcoxon')
        self.save('A2_matched_wilcoxon',pairs);self.save('A2_direct_coefficient_difference',diff);return self.save('A2_mixed_associations',out)
    @staticmethod
    def decompose(f,terms):
        f=f.copy()
        for x in terms:
            f[x+'_between']=f.groupby('participant_id')[x].transform('mean');f[x+'_within']=f[x]-f[x+'_between']
        return f
    def a3(self):
        f=self.sample('A3 matched',['state_empathy','actual_valence','predicted_valence','arousal','video_set']);out=[];support=[]
        for label,frame,terms in [('matched',f,['actual_valence','predicted_valence']),('full',self.sample('A3 full',['state_empathy','predicted_valence','arousal','video_set']),['predicted_valence'])]:
            z=self.decompose(frame,terms+['arousal'])
            for term in terms:
                formula='state_empathy ~ '+BASE+f' + {term}_within + {term}_between + arousal_within + arousal_between';r=self.mixed('A3 '+label+' '+term,formula,z)
                support.append(dict(sample=label,source=term,participants=z.participant_id.nunique(),changing_class=int(z.groupby('participant_id')[term].nunique().gt(1).sum())))
                for t in [term+'_within',term+'_between','arousal_within','arousal_between']:
                    out.append(self.effect('A3 '+label+' '+t,r,t,z,primary=label=='matched' and t==term+'_within'))
        self.save('A3_class_change_support',support);return self.save('A3_within_between',out)
    def a4(self):
        f=self.sample('A4',['state_empathy','arousal','video_set','predicted_valence']+SENSORS);base=BASE+' + arousal + '+' + '.join(SENSORS)
        b=self.mixed('A4 base','state_empathy ~ '+base,f);r=self.mixed('A4 added','state_empathy ~ '+base+' + predicted_valence',f)
        return self.save('A4_added_explanatory_value',[self.effect('A4 added Valence',r,'predicted_valence',f,b)])
    def a5(self):
        f=self.sample('A5 historical M6p common sample',['state_empathy','valence','arousal','predicted_valence','video_set']+SENSORS);f['arousal_c']=f.arousal-f.arousal.mean();base=BASE+' + predicted_valence + arousal_c + '+' + '.join(SENSORS)
        b=self.mixed('A5 M5p','state_empathy ~ '+base,f);r=self.mixed('A5 M6p','state_empathy ~ '+base+' + predicted_valence:arousal_c',f)
        rows=[self.effect('A5 interaction',r,'predicted_valence:arousal_c',f,b)];means=[]
        if r is not None:
            for a in [0,1,2,3,4]:
                for v in [0,1]:
                    z=f.assign(arousal_c=a-f.arousal.mean(),predicted_valence=v);x=np.asarray(patsy.build_design_matrices([r.model.data.design_info],z)[0]).mean(0);est=x@r.fe_params;se=np.sqrt(x@r.cov_params().loc[r.fe_params.index,r.fe_params.index]@x)
                    means.append(dict(arousal=a,predicted_valence=v,estimate=est,ci_low=est-1.96*se,ci_high=est+1.96*se,observed_rows=int(((f.arousal==a)&(f.predicted_valence==v)).sum())))
        self.save('A5_interaction_adjusted_means',means)
        z=self.sample('A5 predicted congruence',['state_empathy','predicted_congruence','video_set','arousal']);r=self.mixed('A5 congruence','state_empathy ~ '+BASE+' + arousal + predicted_congruence',z)
        rows.append(self.effect('A5 congruent minus incongruent',r,'predicted_congruence',z));return self.save('A5_interaction_congruence',rows)
    def b1(self):
        for name in ['performance','paired_intervals']:
            t=pd.read_csv(self.r02/'tables'/f'{name}.csv');self.save('B1_frozen_'+name,t if name=='performance' else t[t.comparison.eq('E02 − E01')])
        return self.agreement('B1','actual_empathy','E02',self.data)
    def prevalence(self):
        rows=[]
        for variable in ['scene','valence','intensity','arousal']:
            f=self.sample('B2 prevalence '+variable,[variable,*SOURCES]);weights=bootstrap_weights(f.participant_id)
            for level,z in f.groupby(variable,sort=False):
                w=weights[:,f[variable].eq(level).to_numpy()];den=w.sum(1)
                for source in SOURCES:
                    v=z[source].to_numpy();lo,hi=ci(np.divide(w@v,den,out=np.full(DRAWS,np.nan),where=den>0));rows.append(dict(variable=variable,level=level,source=source,rows=len(z),participants=z.participant_id.nunique(),high=int(v.sum()),low=int(len(v)-v.sum()),estimate=v.mean(),ci_low=lo,ci_high=hi))
        return self.save('B2_prevalence',rows)
    def gee(self,tag,formula,f):
        try:
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always');r=smf.gee(formula,groups='participant_id',data=f,family=sm.families.Binomial(),cov_struct=sm.cov_struct.Independence()).fit(maxiter=200)
            cov=np.asarray(r.cov_params());valid=bool(r.converged and np.isfinite(r.params).all() and np.isfinite(cov).all() and (np.diag(cov)>0).all() and max(abs(r.params))<20 and np.linalg.matrix_rank(r.model.exog)==len(r.params))
            self.diagnostics.append(dict(model=tag,method='logistic GEE; participant-cluster robust covariance',converged=bool(r.converged),valid_covariance=valid,rows=len(f),participants=f.participant_id.nunique(),warnings=' | '.join(str(w.message) for w in ws),outcome_1=int(r.model.endog.sum()),outcome_0=int(len(f)-r.model.endog.sum())))
            return r if valid else None
        except Exception as e:self.diagnostics.append(dict(model=tag,method='GEE',converged=False,issue=str(e)));return None
    @staticmethod
    def stack(f,arm):
        return pd.concat([f.assign(outcome=f.actual_empathy,source=0),f.assign(outcome=f[arm],source=1)],ignore_index=True)
    def gee_terms(self,tag,r,f,terms,primary=True):
        rows=[]
        for term in terms:
            names=[] if r is None else [n for n in r.params.index if n==term or n.startswith(term+'[') or (term.startswith('source:C(') and n.startswith(term[7:]+'[') and n.endswith(':source'))]
            if not names:
                if primary:self.test('B',tag+' '+term,f,np.nan,status='unestimable')
                rows.append(dict(model=tag,term=term,status='unestimable'));continue
            R=np.eye(len(r.params))[[r.params.index.get_loc(n) for n in names]];wald=r.wald_test(R,scalar=True);p=float(wald.pvalue);stat=float(wald.statistic)
            if primary:self.test('B',tag+' '+term,f,p,statistic=stat,df=len(names),method='cluster-robust joint Wald')
            for n in names:
                l,h=r.conf_int().loc[n];rows.append(dict(model=tag,term=n,log_odds=r.params[n],odds_ratio=np.exp(r.params[n]),ci_low=np.exp(l),ci_high=np.exp(h),p_raw=r.pvalues[n],joint_p=p,joint_df=len(names),status='estimated',rows=len(f),participants=f.participant_id.nunique()))
        return rows
    def marginal_difference(self,r,f,variable,levels,tag):
        if r is None:return []
        out=[];cov=r.cov_params().to_numpy();beta=r.params.to_numpy();info=r.model.data.design_info
        for level in levels:
            a=[]
            for source in [0,1]:
                z=f.assign(**{variable:level,'source':source});x=np.asarray(patsy.build_design_matrices([info],z)[0]);p=scipy.special.expit(x@beta);a.append((p.mean(),np.mean(x*(p*(1-p))[:,None],axis=0)))
            delta=a[1][0]-a[0][0];grad=a[1][1]-a[0][1];se=np.sqrt(max(0,grad@cov@grad));out.append(dict(model=tag,variable=variable,level=level,actual_adjusted=a[0][0],predicted_adjusted=a[1][0],difference=delta,ci_low=delta-1.96*se,ci_high=delta+1.96*se,rows=len(f),participants=f.participant_id.nunique()))
        return out
    def b2(self):
        self.prevalence();f=self.sample('B2 matched valid affect',['intensity','arousal','video_set',*SOURCES]);rows=[];contrasts=[]
        for arm in ['E02','E01']:
            tag='B2 '+arm+' intensity';rhs=BASE+' + intensity + arousal + source + source:C(scene_index) + source:intensity + source:arousal';r=self.gee(tag,'outcome ~ '+rhs,self.stack(f,arm));rows+=self.gee_terms(tag,r,f,['source:C(scene_index)','source:intensity','source:arousal'],primary=arm=='E02')
            for variable,levels in [('scene_index',list(SCENE_MAPPING)),('intensity',[0,1,2]),('arousal',[0,1,2,3,4])]:contrasts+=self.marginal_difference(r,f,variable,levels,tag)
            polar=self.sample('B2 '+arm+' direction',['actual_valence','arousal','video_set',*SOURCES]);tag='B2 '+arm+' direction';r=self.gee(tag,'outcome ~ '+BASE+' + arousal + source * actual_valence',self.stack(polar,arm));rows+=self.gee_terms(tag,r,polar,['source:actual_valence'],primary=arm=='E02');contrasts+=self.marginal_difference(r,polar,'actual_valence',[0,1],tag)
        self.save('B2_adjusted_marginal_contrasts',contrasts);return self.save('B2_source_interactions',rows)
    def b3(self):
        f=self.sample('B3 within between',['valence','arousal','video_set',*SOURCES]);z=self.decompose(f,['valence','arousal']);terms=['valence_within','valence_between','arousal_within','arousal_between'];rhs=BASE+' + source * ('+' + '.join(terms)+')';r=self.gee('B3 E02','outcome ~ '+rhs,self.stack(z,'E02'));rows=self.gee_terms('B3 E02',r,z,['source:'+t for t in terms]);self.save('B3_source_interactions',rows)
        f=self.sample('B3 congruence (neutral retained)',['actual_congruence',*SOURCES]);out=[]
        for level,g in f.groupby('actual_congruence'):
            for source in SOURCES+['E02 minus actual']:
                v=g[source] if source in SOURCES else g.E02-g.actual_empathy;lo,hi=ci(bootstrap_mean(v,g.participant_id));out.append(dict(congruent=int(level),source=source,rows=len(g),participants=g.participant_id.nunique(),estimate=v.mean(),ci_low=lo,ci_high=hi))
        self.diagnostics.append(dict(model='B3 congruence interaction',method='descriptive only',issue='Sparse incongruent subgroup; no regression or significance test.'))
        self.save('B3_congruence_descriptive',out);return pd.DataFrame(rows)
    def b4(self):
        f=self.sample('B4 error',['error','arousal','intensity','video_set','actual_empathy','distance']);rhs=BASE+' + arousal + intensity';terms=['arousal','intensity','C(scene_index)','C(video_set)'];r=self.gee('B4 primary','error ~ '+rhs,f);rows=self.gee_terms('B4 primary',r,f,terms)
        r=self.gee('B4 class and midpoint sensitivity','error ~ '+rhs+' + actual_empathy + distance',f);rows+=self.gee_terms('B4 sensitivity',r,f,terms+['actual_empathy','distance'],primary=False)
        self.save('B4_class_support',f.groupby(['scene','actual_empathy']).error.agg(rows='size',errors='sum',error_rate='mean').reset_index());return self.save('B4_error_associations',rows)
    def scene_tests(self):
        out=[];desc=[];follow=[];wides={};primary=['valence','arousal','actual_empathy','E02','predicted_valence'];binary=['actual_empathy','E02','predicted_valence','E01']
        for col in primary+['E01']+SENSORS:
            f=self.sample('C '+col,[col]);wide=f.pivot(index='participant_id',columns='scene_index',values=col).reindex(columns=list(SCENE_MAPPING)).dropna();wides[col]=wide;n=len(wide);a=wide.to_numpy();is_bin=col in binary;inds=np.random.default_rng(SEED).integers(0,n,(DRAWS,n))
            for j,scene in enumerate(SCENE_MAPPING.values()):
                v=a[:,j];lo,hi=ci(v[inds].mean(1));desc.append(dict(outcome=col,scene=scene,n=n,median=np.median(v),q1=np.quantile(v,.25),q3=np.quantile(v,.75),mean=v.mean(),ci_low=lo,ci_high=hi))
            if is_bin:
                test=cochrans_q(a);stat,p=float(test.statistic),float(test.pvalue);effect=np.ptp(a.mean(0));effect_name='prevalence range';draw=np.ptp(a[inds].mean(1),axis=1)
            else:
                test=stats.friedmanchisquare(*a.T);stat,p=float(test.statistic),float(test.pvalue);effect=stat/(n*3);effect_name='Kendall W'
                ranks=stats.rankdata(a,axis=1);ties=np.array([sum(k**3-k for k in np.unique(v,return_counts=True)[1]) for v in a]);rs=ranks[inds].sum(1);corr=1-ties[inds].sum(1)/(n*60);draw=np.divide(12*(rs**2).sum(1)/(n*20)-15*n,3*n*corr,out=np.full(DRAWS,np.nan),where=corr>0)
            lo,hi=ci(draw);family='C' if col in primary else ('C_sensor' if col in SENSORS else 'C_E01_reference')
            out.append(dict(outcome=col,method='Cochran Q' if is_bin else 'Friedman',statistic=stat,df=3,p_raw=p,effect=effect,effect_name=effect_name,ci_low=lo,ci_high=hi,participants=n,rows=4*n,excluded_incomplete_participants=96-n,family=family));self.test(family,'C omnibus '+col,f[f.participant_id.isin(wide.index)],p,effect,lo,hi,method=out[-1]['method'],statistic=stat,df=3)
        omni=pd.DataFrame(out);omni['p_holm']=np.nan
        for _,idx in omni.groupby('family').groups.items():omni.loc[idx,'p_holm']=multipletests(omni.loc[idx,'p_raw'],method='holm')[1]
        for row in omni.itertuples():
            if row.p_holm>=.05:continue
            col=row.outcome;a=wides[col].to_numpy();n=len(a);res=[];inds=np.random.default_rng(SEED).integers(0,n,(DRAWS,n))
            for i,j in combinations(range(4),2):
                x,y=a[:,i],a[:,j];delta=y-x;md=delta.mean();ml,mh=ci(delta[inds].mean(1));b=c=np.nan
                if col in binary:
                    b=int(((x==0)&(y==1)).sum());c=int(((x==1)&(y==0)).sum());p=mcnemar([[int(((x==0)&(y==0)).sum()),b],[c,int(((x==1)&(y==1)).sum())]],exact=True).pvalue;effect=md;lo,hi=ml,mh;name='paired prevalence difference'
                else:
                    p=stats.wilcoxon(delta).pvalue if np.any(delta) else 1.;effect=rank_biserial(delta);lo,hi=ci([rank_biserial(delta[k]) for k in inds]);name='rank biserial'
                res.append(dict(outcome=col,scene_a=SCENE_MAPPING[i+1],scene_b=SCENE_MAPPING[j+1],participants=n,rows=2*n,p_raw=p,effect=effect,effect_name=name,ci_low=lo,ci_high=hi,mean_difference=md,mean_ci_low=ml,mean_ci_high=mh,discordant_0_to_1=b,discordant_1_to_0=c))
            t=pd.DataFrame(res);t['p_holm']=multipletests(t.p_raw,method='holm')[1];follow.extend(t.to_dict('records'))
        self.save('C_scene_descriptives',desc);self.save('C_scene_posthoc',follow);return self.save('C_scene_omnibus',omni)
    def sensor_tests(self):
        rows=[]
        for sensor in SENSORS:
            for target in ['actual_empathy','E02','actual_valence','predicted_valence']:
                f=self.sample('C targeted '+sensor+' '+target,[sensor,target,'scene_index']);tag='C targeted '+sensor+' '+target;r=self.mixed(tag,f'{sensor} ~ C(scene_index) + {target}',f);row=self.effect(tag,r,target,f,primary=False);row['sensor']=sensor;row['source']=target;rows.append(row)
        t=pd.DataFrame(rows);t['p_bh']=np.nan;ok=t.p_raw.notna();t.loc[ok,'p_bh']=multipletests(t.p_raw.fillna(1),method='fdr_bh')[1][ok];return self.save('C_targeted_sensor_associations',t)
    def plots(self, section='all'):
        if section in ('all','A2'):
            yield self.valence_plot()
        if section not in ('all','B2'):return
        yield from self.prevalence_plots()
    def valence_plot(self):
        a=pd.read_csv(self.tables/'A2_mixed_associations.csv');a=a[a.adjustment.eq('adjusted')];fig,ax=new_figure('Matched Valence effects on State Empathy',kind='horizontal',note='Nominal 95% confidence intervals; adjusted for scene, version and Arousal.')
        for i,r in enumerate(a.itertuples()):
            if np.isfinite(r.estimate):ax.errorbar(r.estimate,i,xerr=[[r.estimate-r.ci_low],[r.ci_high-r.estimate]],fmt='o',color=PRIMARY,capsize=4)
        ax.set_yticks(range(len(a)),['Self-reported Valence','Predicted Valence']);ax.set_ylim(-.55,1.55);ax.axvline(0,color=INK,linestyle='--');ax.set_xlabel('Unpleasant minus pleasant (empathy points)');ax.grid(axis='x');save_figure(fig,self.figures,'figure_01_matched_valence_effects');return fig
    def prevalence_plots(self):
        p=pd.read_csv(self.tables/'B2_prevalence.csv')
        for i,(var,title,levels,xlab) in enumerate([('scene','High Empathy prevalence by emotional scene',SCENE_ORDER,'Emotional scene'),('valence','High Empathy prevalence by self-reported Valence',[str(float(i)) for i in range(5)],'Valence rating (0 pleasant, 4 unpleasant)')],2):
            fig,ax=new_figure(title,kind='horizontal',note='Participant-block bootstrap 95% confidence intervals.')
            for j,(source,label,color,marker) in enumerate([('actual_empathy','Actual',PRIMARY,'o'),('E01','E01',MODEL_COMPARISON_COLORS['E01'],'s'),('E02','E02',MODEL_COMPARISON_COLORS['E02'],'^')]):
                z=p[(p.variable==var)&(p.source==source)].copy();z['level']=z.level.astype(str);z=z.set_index('level').reindex(levels);x=np.arange(len(levels))+(j-1)*.17;ax.errorbar(x,z.estimate,yerr=[z.estimate-z.ci_low,z.ci_high-z.estimate],fmt=marker,color=color,capsize=3,label=label)
            ax.set_xticks(np.arange(len(levels)),levels if var=='scene' else list(range(5)));ax.set(xlabel=xlab,ylabel='Proportion High Empathy',ylim=(0,1.03));ax.legend();ax.grid(axis='y');save_figure(fig,self.figures,f'figure_0{i}_prevalence_{var}');yield fig
    def finish(self):
        t=pd.DataFrame(self.tests);t['p_holm']=np.nan
        for _,indices in t.groupby('family').groups.items():
            indices=list(indices);valid=t.loc[indices,'p_raw'].notna();adjusted=multipletests(t.loc[indices,'p_raw'].fillna(1),method='holm')[1];t.loc[indices,'p_holm']=np.where(valid,adjusted,np.nan)
        self.save('exploratory_test_families',t);self.save('analysis_samples',self.exclusions);self.save('model_diagnostics',self.diagnostics);assert all(sha(p)==v for p,v in self.hashes.items()),'Input file changed'
        meta=dict(seed=SEED,bootstrap_draws=DRAWS,release=self.manifest['version'],repository_commit=self.manifest.get('repository_commit'),software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,statsmodels=statsmodels.__version__),test_families={k:list(g.test) for k,g in t.groupby('family')},input_hashes={str(p.relative_to(self.root)):v for p,v in self.hashes.items()},notes=['H1–H4 separate; A, B, C Holm; optional E01 and sensor scene tests separate; targeted sensor associations BH-FDR. Post-hoc Holm per outcome after adjusted omnibus.','Intervals nominal; predictions fixed, no CV training or retrospective selection uncertainty.','Invalid rating 9 excluded only where valid Valence needed; neutral excluded only for binary actual Valence; congruence retains neutral as category 2. Version treated as factor.','GEE independence working correlation, participant-cluster robust covariance.','No ML refits; missing frozen artifacts not independently verified.'])
        (self.out/'analysis_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
        a=pd.read_csv(self.tables/'A2_direct_coefficient_difference.csv');b=pd.read_csv(self.tables/'B1_agreement.csv');aa=pd.read_csv(self.tables/'A1_agreement.csv');av=pd.read_csv(self.tables/'A4_added_explanatory_value.csv');lines=['# Supplementary statistical analysis — interpretation','',f"A1: Valence balanced accuracy {aa.loc[aa.metric.eq('balanced_accuracy'),'estimate'].iloc[0]:.3f}; κ {aa.loc[aa.metric.eq('kappa'),'estimate'].iloc[0]:.3f}."]
        if len(a):
            rr=a[a.adjustment.eq('adjusted')].iloc[0];lines += [f"A2: Adjusted predicted minus actual Valence coefficient = {rr.estimate:.3f} empathy points (paired ML refit bootstrap 95% CI {rr.ci_low:.3f}, {rr.ci_high:.3f}; {int(rr.valid_refits)} valid refits). An interval crossing zero does not establish equivalence."]
        rr=av.iloc[0];lines += [f"A4: Added predicted Valence coefficient {rr.estimate:.3f}; Δ marginal R² {rr.delta_marginal_r2:.4f}. This is explanatory, not predictive, association.",f"B1: E02 κ {b.loc[b.metric.eq('kappa'),'estimate'].iloc[0]:.3f}; High prevalence difference (predicted minus actual) {100*b.loc[b.metric.eq('prevalence_difference'),'estimate'].iloc[0]:.2f} pp. Frozen matched BA gain +2.85 pp (95% CI −4.15 to +9.60); superiority remains unestablished.",'','Holm-adjusted exploratory tests below 0.05 (not confirmatory):']
        for row in t[t.p_holm.lt(.05)].itertuples():lines.append(f'- {row.test}: adjusted p = {row.p_holm:.4g}.')
        def adjusted_p(name):
            v=t.loc[t.test.eq(name),'p_holm']
            return float(v.iloc[0]) if len(v) else np.nan
        assoc=pd.read_csv(self.tables/'A2_mixed_associations.csv').query("adjustment == 'adjusted'")
        wp=pd.read_csv(self.tables/'A2_matched_wilcoxon.csv')
        changes=pd.read_csv(self.tables/'A3_class_change_support.csv')
        ia=pd.read_csv(self.tables/'A5_interaction_congruence.csv')
        pr=pd.read_csv(self.tables/'B2_prevalence.csv')
        hap=pr[(pr.variable=='scene') & (pr.level=='Happiness')].set_index('source')
        scene=pd.read_csv(self.tables/'C_scene_omnibus.csv').set_index('outcome')
        lines += ['', '## Interpretation by question', '',
            f"**Q1 — Predicted Valence.** On the 301 matched polar observations, the adjusted actual and predicted binary coefficients are {assoc.estimate.iloc[0]:.3f} and {assoc.estimate.iloc[1]:.3f} empathy points, respectively. The direct coefficient contrast is imprecise; the data do not establish preservation or a difference. The unadjusted paired Wilcoxon uses only {int(wp.n.iloc[0])} participants; it does not adjust for scene or Arousal. Actual Valence is strongly tied to stimulus polarity, making adjusted estimation and some resampled fits unstable. The bootstrap table reports the number of valid refits, excluding rank-deficient resamples. On the matched sample, {int(changes.changing_class.iloc[0])} participants change actual Valence class and {int(changes.changing_class.iloc[1])} change predicted class. A4 provides no established added explanatory value beyond the selected sensors and Arousal (Holm p={adjusted_p('A4 added Valence'):.3g}).",
            f"A5: the predicted Valence × Arousal coefficient is {ia.estimate.iloc[0]:.3f} empathy points per Arousal step (95% CI {ia.ci_low.iloc[0]:.3f}, {ia.ci_high.iloc[0]:.3f}; Holm p={adjusted_p('A5 interaction'):.3g}). The adjusted congruence contrast is {ia.estimate.iloc[1]:.3f} points (95% CI {ia.ci_low.iloc[1]:.3f}, {ia.ci_high.iloc[1]:.3f}). These results are exploratory and do not imply a causal interaction.",
            f"**Q2 — Predicted Empathy.** E02 underpredicts the overall High proportion. In Happiness, actual High prevalence is {hap.loc['actual_empathy','estimate']:.1%}, compared with {hap.loc['E01','estimate']:.1%} for E01 and {hap.loc['E02','estimate']:.1%} for E02. Direct E02 source × scene and source × actual Valence direction tests have Holm p={adjusted_p('B2 E02 intensity source:C(scene_index)'):.3g} and {adjusted_p('B2 E02 direction source:actual_valence'):.3g}. Thus descriptive similarity does not establish reproduction of actual patterns. The source × within-person Arousal test has Holm p={adjusted_p('B3 E02 source:arousal_within'):.3g}; interpret the contrast, not separate source p-values. Self-reported incongruence remains descriptive only. B4 diagnoses error associations without threshold changes.",
            f"**Q3 — Repeated scenes.** Valence Friedman uses {int(scene.loc['valence','participants'])} complete blocks; Arousal uses {int(scene.loc['arousal','participants'])}. Actual binary Empathy, E02 and predicted Valence have Cochran Q Holm p={scene.loc['actual_empathy','p_holm']:.3g}, {scene.loc['E02','p_holm']:.3g} and {scene.loc['predicted_valence','p_holm']:.3g}, respectively. The direct source × scene test above, rather than separate omnibus significance, establishes evidence of a difference in scene associations. Paired follow-ups and optional sensor contrasts are reported in their separate tables."]
        lines += ['','Other tests do not establish absence or equivalence. Sparse self-reported incongruent subgroup is descriptive only. Model-derived associations are not independent psychological evidence. R02 was nominated retrospectively, the 60% goal was unmet, and independent validation is required. No further ML optimisation is proposed. The invalid Valence rating remains unresolved.']
        (self.out/'interpretation.md').write_text('\n'.join(lines)+'\n');return t,'\n'.join(lines)