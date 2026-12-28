"""Internal consistency tests; these do not certify a quantum implementation."""
import math
import numpy as np
from . import benchmark as bench
from . import estimate as e
def check():
    assert e.rows_needed(2048,12)==22529 and e.rows_needed(2048,1)==1
    assert e.shots(768,.01)==2391765
    assert e.waves(2048,12,2391765,1)==107768147370
    assert e.waves(2048,12,2391765,1000)==107768154
    assert e.waves(2048,12,2391765,10**12)==24
    model=bench.net(16,3,64); ids=np.arange(16)
    for h in [1,4]:
        bench.register(model,h)
        a=bench.run(model,ids,h);b=bench.run(model,ids,h,all_last=True)
        np.testing.assert_allclose(a[1],b[1],atol=1e-6)
        assert a[0]==b[0]
    y=np.array([[.6,-.8],[0.,-1.]])
    out=bench.tomo(y,200000,np.random.default_rng(777))
    assert np.max(np.abs(out-y))<.01
    assert [int(r['lookup_pair_T']) for r in e.read('qrom_extension')]==[17040368,8506320,4327440,1358096,994576,925968]
    for r in e.read('resource_scenarios'):
        assert int(r['peak_lookup'])<=int(r['B'])
        assert float(r['patch_error_proxy'])<=.005 and float(r['magic_error_proxy'])<=.005
        t=sum(float(r[k]) for k in ('S_lookup_T','weight_lookup_T','rot_T','other_T_scenario','ref_state_T'))
        assert math.isclose(t,float(r['T_proxy']))
        assert float(r['T_depth_proxy'])<=t and float(r['scenario_s'])>=float(r['ft_core_s'])
        if r['memory']=='free_lookup': assert float(r['S_lookup_T'])+float(r['weight_lookup_T'])==0
    assert len(e.read('cpu_trials'))==36
    assert len(e.read('crossover'))==192
    assert sum(int(r['trials']) for r in e.read('quality_summary'))==399
    print('Checks passed. Counts, final-row optimization, signed sampling, scenario sums, widths and modeled error budgets.')
if __name__=='__main__':check()
