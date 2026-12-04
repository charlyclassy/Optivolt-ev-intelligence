"""Read-only experiment helpers. Outputs never overwrite existing evidence."""
from pathlib import Path
from datetime import datetime
import ast
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def root():
    for p in Path(__file__).resolve().parents:
        if (p/'app.py').is_file(): return p
    raise FileNotFoundError('Place experiments inside the Optivolt repository containing app.py.')

def output(name):
    p=root()/'experiment_outputs'/f'{name}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    p.mkdir(parents=True); return p

def stage(s): print('\n'+s,flush=True)

def save(rows,out):
    d=pd.DataFrame(rows); d.to_csv(out/'results.csv',index=False); print(d.to_string(index=False)); print('Saved:',out); return d

def source_function(file,name,namespace):
    tree=ast.parse(file.read_text(encoding='utf-8-sig'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    node.decorator_list=[]
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),namespace)
    return namespace[name]
