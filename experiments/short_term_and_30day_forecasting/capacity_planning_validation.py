"""Run actual scenario transformation source against deterministic test inputs."""
import numpy as np
import pandas as pd
from validation_common import root,output,stage,save,plt

def main():
    stage('1. Load current capacity-planning transformation code')
    source=(root()/'optivolt_lstm.py').read_text(encoding='utf-8-sig'); start=source.index('    scenario_y = base_forecast.copy()'); end=source.index('    # Metrics and timing',start)
    import textwrap
    code=compile(textwrap.dedent(source[start:end]),'capacity_planning_source','exec')
    stage('2. Prepare deterministic 15-minute demand fixture (not historical predictions)')
    base=np.tile(np.linspace(2,18,96),2); capacity=20.; warning=16.; defaults=dict(scenario_growth_pct=0,scenario_fixed_load_kw=0,scenario_coincidence_pct=0,scenario_reduction_pct=0,flexible_pct=0,shift_hours=0,stress_enabled=False,stress_uplift_pct=0,stress_start_hour=0,stress_duration_hours=1,cap_enabled=False,scenario_load_cap_kw=12.)
    cases=[('No change',{},base,0,0),('Growth',dict(scenario_growth_pct=25),base*1.25,0,0),('Fixed load',dict(scenario_fixed_load_kw=3),base+3,0,0),('Coincidence',dict(scenario_coincidence_pct=20),base*(1+.2*((base-2)/16)**2),0,0),('Managed charging',dict(scenario_reduction_pct=20),base*.8,0,0),('Shift',dict(flexible_pct=50,shift_hours=1),base*.5+np.r_[np.zeros(4),base[:-4]*.5],base[-4:].sum()*.125,0),('Surge',dict(stress_enabled=True,stress_uplift_pct=50,stress_start_hour=1),base*np.where((np.arange(len(base))>=4)&(np.arange(len(base))<8),1.5,1),0,0),('Cap',dict(cap_enabled=True),np.minimum(base,12),0,np.maximum(base-12,0).sum()*.25),('Combined growth and cap',dict(scenario_growth_pct=25,cap_enabled=True),np.minimum(base*1.25,12),0,np.maximum(base*1.25-12,0).sum()*.25)]
    stage('3. Execute actual transformations and compare independent expected values')
    rows=[]; traces={'baseline':base}
    for name,settings,expected,shift,cap in cases:
        ns={**defaults,**settings}; ns.update(np=np,base_forecast=base,SAMPLING_MINUTES=15); exec(code,ns); y=ns['scenario_y']; traces[name]=y
        passed=np.allclose(y,expected) and np.isclose(ns['shifted_beyond_horizon_kwh'],shift) and np.isclose(ns['capped_energy_kwh'],cap)
        rows.append(dict(case=name,passed=passed,peak_kw=y.max(),headroom_kw=capacity-y.max(),energy_kwh=y.sum()*.25,warning_minutes=int((y>=warning).sum())*15,breach_minutes=int((y>=capacity).sum())*15,shifted_kwh=ns['shifted_beyond_horizon_kwh'],capped_kwh=ns['capped_energy_kwh']))
    stage('4. Export test results and scenario plots')
    out=output('capacity_planning'); d=save(rows,out); pd.DataFrame(traces).to_csv(out/'scenario_intervals.csv',index=False); ax=pd.DataFrame({k:traces[k] for k in ('baseline','Growth','Shift','Combined growth and cap')}).plot(); ax.axhline(capacity,ls='--'); ax.axhline(warning,ls=':'); ax.set(xlabel='15-minute interval',ylabel='kW'); ax.figure.tight_layout(); ax.figure.savefig(out/'scenarios.png'); plt.close(ax.figure)
    print(f'Passed {d.passed.sum()}/{len(d)} transformation cases. Timing and energy summaries calculated independently; UI not tested.')
    if not d.passed.all(): raise AssertionError('Scenario mismatch')
if __name__=='__main__': main()
