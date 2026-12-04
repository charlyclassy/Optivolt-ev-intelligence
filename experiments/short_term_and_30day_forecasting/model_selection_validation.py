"""Exercise the actual automatic-selection decision expressions without starting Streamlit."""
import ast,itertools
from validation_common import root,output,stage,save,plt

def main():
    stage('1. Load current application decision logic')
    source=root()/'depot_updates.py'; tree=ast.parse(source.read_text(encoding='utf-8-sig')); fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='render_fast_forecast')
    nodes=list(ast.walk(fn)); direct=next(n for n in nodes if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='direct' for t in n.targets)); decision=next(n for n in nodes if isinstance(n,ast.If) and ast.unparse(n.test).startswith('direct or (selected_model'))
    # Execute only the two actual source expressions, not the Streamlit UI.
    code=compile(ast.Expression(direct.value),str(source),'eval'); test=compile(ast.Expression(decision.test),str(source),'eval')
    stage('2. Build automatic-selection test matrix')
    rows=[]; choices=['Automatic selection','LSTM 1 / hybrid','LSTM 2 — Long-term forecast']
    for short,long,hours,scenario in itertools.product((False,True),(False,True),(2,24,72,168,336,720),(False,True)):
        ns=dict(selected_model=choices[0],choices=choices,long_term_ready=long,short_ready=short)
        forced=eval(code,ns); effective=720 if forced else hours; future=False if forced else scenario
        ns.update(direct=forced,hours=effective,scenario_selected=future)
        actual='LSTM 2' if eval(test,ns) else ('Hybrid' if effective>72 else 'LSTM 1')
        expected='LSTM 2' if long and (not short or (hours==720 and not scenario)) else ('Hybrid' if hours>72 else 'LSTM 1')
        ready=long if actual=='LSTM 2' else short
        rows.append(dict(short_available=short,long_available=long,requested_hours=hours,future_date=scenario,effective_hours=effective,expected=expected,actual=actual,rule_pass=actual==expected,artifact_ready=ready))
    stage('3. Compare expected and actual rules; distinguish unavailable artifacts')
    out=output('model_selection'); d=save(rows,out); counts=d.groupby(['actual','artifact_ready']).size().unstack(fill_value=0); ax=counts.plot.bar(title='Selection cases by artifact readiness'); ax.figure.tight_layout(); ax.figure.savefig(out/'selection.png'); plt.close(ax.figure)
    print(f'Rule matches: {d.rule_pass.sum()}/{len(d)}; artifact-unavailable cases: {(~d.artifact_ready).sum()}')
    print('Decision-expression validation only; does not test widgets, callbacks, model inference or forecast readiness.')
    if not d.rule_pass.all(): raise AssertionError('Selection rule mismatch; inspect results.csv')
if __name__=='__main__': main()
