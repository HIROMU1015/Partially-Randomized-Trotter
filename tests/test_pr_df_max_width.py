"""Exercise exact mapper identities and the one-body endpoint with no real signals."""
import json
from pathlib import Path
import subprocess
from copy import deepcopy
from fractions import Fraction
import pytest

from trottertracks import pr_df_max_width as W
from trottertracks import pr_price_rules as prices

ROOT=Path(__file__).resolve().parents[1]
BASE='0defa286c53a1b9acf513be453907bcad83102b3:docs/research/d_pr_df_ld7_v0_results_20261116/generation/CONFIGURATION.json'

@pytest.fixture(scope='module')
def base():return json.loads(subprocess.check_output(['git','show',BASE],cwd=ROOT))

def config(base,ld,width,k=8):
    tail=dict(base['spec']['A_input']['tail_norm']);tail['lambda_R']=.375
    return W.build(ROOT,base,dict(L_D=ld,formula='2nd',K=2,delta_pf=W.encode(Fraction(.1)*width),kappa=str(k)),
                   tail=tail,tail_source={'fixture':'tail'},source='ARTIFICIAL_TEST')

@pytest.mark.parametrize('width',range(1,11))
def test_requested_width_and_round_steps(base,width):
    cfg=config(base,7,width);W.validate(ROOT,cfg)
    assert W.exact(cfg['spec']['delta_pf'])==Fraction(.1)*width
    assert all(W.actual_step_matches(r) for r in cfg['rounds'])
    for r in cfg['rounds']:
        assert prices.point(r)['q']==r['q_PF']
        assert r['physical_candidate']['delta'].hex()==r['mapping']['actual_delta_binary64']
    corrupt=deepcopy(cfg);corrupt['rounds'][0]['mapping']['requested_delta_pf']='1/1'
    with pytest.raises(ValueError):W.validate(ROOT,corrupt)

def test_one_body_endpoint_plan_is_not_pure_rte(base):
    cfg=config(base,0,3);W.validate(ROOT,cfg)
    assert cfg['spec']['split']['one_body_policy']=='DETERMINISTIC'
    assert cfg['spec']['method']=='PR'
    plan=W.jobs(cfg,{r['m']:r['physical_candidate'] for r in cfg['rounds']},b_validate=lambda c:W.validate(ROOT,c),
        b_exact_scalar=W.exact,numerical_recipe=dict(source={'fixture':True},deterministic_PF='DIRECT_EXPM',finite_RTE='FIXTURE',sampling=False))
    assert len(plan['jobs'])==13 and all(j['physical_context']['physical_candidate']['prefix']==0 for j in plan['jobs'])


def test_disjoint_scope_without_legacy_grid_width_uses_saved_base(base, monkeypatch):
    import run_rpe_schedule_search as entry
    from types import SimpleNamespace
    from trottertracks import rpe_schedule_search as schedule

    width=Fraction(.1)*11
    loc={'commit':'SAVED_FIXTURE','path':'configuration.json'}
    key=schedule.width_family_key('PR_DF',7,'2nd',width)
    families={key:dict(method='PR_DF',L_D=7,formula='2nd',K=2,requested_delta_pf=W.encode(width),
                      base_source=loc,status='UNSUPPORTED_MAPPER',reason='Nonintegral PF grid'),
              'missing-split':dict(method='PR_DF',L_D=4,status='FAMILY_PREPARATION_PENDING',
                                   preparation_request={'method':'PR_DF','design':{'L_D':4}})}
    driver=SimpleNamespace(spec={'candidate_completion':dict(df_max_width_source='ARTIFICIAL_TEST',
        df_max_width_code_root=str(ROOT),saved_df_descriptors={'0':None})},state={'families':families},
        admit_generated_family=entry.WidthDriver.admit_generated_family,log=lambda **kw:None,save=lambda:None)
    monkeypatch.setattr(entry.O,'Reader',lambda *_:SimpleNamespace(read=lambda *_:deepcopy(base)))
    entry.WidthDriver.admit_max_width_families(driver)
    assert families[key]['status']=='READY_METADATA'
    assert families[key]['mapper_source']=='ARTIFICIAL_TEST'
    assert W.exact(families[key]['configuration']['spec']['delta_pf'])==width
    assert families['missing-split']['preparation_request']['df_max_width_source']=='ARTIFICIAL_TEST'


def test_step_registry_accepts_explicit_physical_binary64_only(base):
    from trottertracks.pr_step_price_registry import price_api
    cfg=config(base,7,3);row=next(r for r in cfg['rounds'] if W.exact(r['T'])!=r['q_PF']*W.exact(r['actual_delta_pf']))
    assert price_api(str(ROOT))['point'](row)==prices.point(row)
    legacy=deepcopy(row);legacy.pop('mapping')
    with pytest.raises(ValueError):price_api(str(ROOT))['point'](legacy)
    invalid=deepcopy(row);invalid['mapping']['actual_delta_binary64']='0x1.0p+0'
    with pytest.raises(ValueError):price_api(str(ROOT))['point'](invalid)

@pytest.mark.parametrize('ld',[0,7])
def test_price_metadata_reuses_native_contract_for_new_mapper(base,ld):
    from types import SimpleNamespace
    from trottertracks import pr_df_max_width_price as P
    from trottertracks import pf_pr_rpe_pipeline as common
    adapter=SimpleNamespace(p=common,deepcopy=deepcopy,AXES={'X':'cosine','Y':'sine'},
        zz=SimpleNamespace(LOWERING_ID='FIXTURE'),IMPLEMENTATION={'fixture':'unchanged-native'},
        _real=lambda value:float(W.exact(value)),_key=lambda x:W.A.digest(x),
        from_b=lambda *_args,**_kw:'legacy')
    P.install(ROOT,adapter,'ARTIFICIAL_TEST')
    cfg=config(base,ld,3);r=cfg['rounds'][3]
    request=adapter.from_b(cfg,3,r['physical_candidate'],input_source={'fixture':'input'},execution_source={'fixture':'native'})
    assert request['physical_context']['one_body_policy']=='DETERMINISTIC'
    assert request['physical_context']['physical_candidate']==r['physical_candidate']
    assert request['physical_context']['implementation']=={'fixture':'unchanged-native'}
    assert adapter.from_b(base,0,base['rounds'][0]['physical_candidate'])=='legacy'
    bad=deepcopy(cfg);bad['spec']['A_release']='WRONG_SOURCE'
    with pytest.raises(ValueError):adapter.from_b(bad,3,r['physical_candidate'],input_source={'fixture':True},execution_source={'fixture':True})
