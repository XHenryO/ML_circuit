import pytest
import numpy as np
from e2e.e1b06c02a.common import *
def test_contract():
    assert len(CASES)==8 and F['limit']==16 and T=='CTLE-IND'
    assert len({h for v in F['prefixes'].values() for h in v})==16
    assert C['test']==F['test'] and C['confirm']==F['confirm'] and C['sps']==8
def test_refuse_identity_change():
    from e2e.e1b06c02a.audit import selection
    rows=selection()
    assert len(rows)==24
    for j in rows:
        assert legal(params(j)) and param_hash(params(j))==j['candidate']
        if j['method']!='base': assert j['parameter_hash']!=j['candidate']
def test_deck():
    from e2e.e1b06c02a.audit import render
    q=core().loc[CASES[0]]
    _,info=render(vec(params(q)))
    assert info=='02bbd24303e6a9c2a1200684565801cdeb7c8473fbfb0014bb0ef403d340a9db'

