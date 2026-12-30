from e2e.e1a02.common import *
def test_design():
    assert P['dataset']==Q['dataset'] and digest(FREQ)==Q['freq_raw']
    assert len(SLOTS)==4 and C['fd']==Q['thresholds']['fd']
def test_free():
    from e2e.e1a02.free import plant_tf,initial,peak_check
    h=plant_tf(initial())
    u=1j*FREQ/20e9
    D=lambda x:1+np.sqrt(2)*x+x*x
    np.testing.assert_allclose(a.ac(h,FREQ),-D(u)/D(u/2)/D(u/4),atol=1e-13)
    assert peak_check(h)['peak_db']<20
def test_delay():
    from e2e.e1a02.fit import Objective
    w=np.ones(len(FREQ))/len(FREQ)
    o=Objective(FREQ,w,np.ones_like(w,dtype=complex))
    for shift in [.314,-.5,.5,0]:
        x=o.align(np.exp(-2j*np.pi*FREQ*shift/56e9)/3)
        assert abs(x['alpha_fit']-3)<1e-8 and abs(x['delta_ui']-shift)<1e-8 and x['fit_loss']<1e-14


def test_pairing_and_outliers():
    from e2e.e1a02.analysis import paired,audit
    u=np.ones(8)
    assert paired(u,u)['verdict']=='tie'
    assert paired(u,u+0.1)['verdict']=='worse'
    assert paired(u,u-.02)['verdict']=='improved'
    assert paired(u,u+[1,-1,1,-1,1,-1,1,-.9])['verdict']=='uncertain'
    assert paired(u,u,False)['verdict']=='failed'
    t=audit(pd.DataFrame(dict(slot=SLOTS,y=[1,2,20,3])),['y'],'test')
    assert list(t[t.flag].slot)==[5] and np.isclose(t.square_fraction.sum(),1)
def test_weights():
    from e2e.e1a02.target import weights
    z,_=weights(FREQ)
    assert z.weight.min()==0 and np.isclose(z.weight.sum(),1)
    assert z.window.iloc[-1]==0 and z.window.iloc[0]==1

