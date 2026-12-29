from e2e.e1b06c01.autodiff import *
def test_derivatives_and_identity():
    x=params(core().loc['05_006_05']);p=Plant(x,.08)
    b=evaluate(p,'B');c=evaluate(p,'C')
    fair(b,c)
    assert abs(p.vote(c['tau'])[0])<1e-10 and c['slope']<0
    y=p.data(p.d/8)
    np.testing.assert_allclose(y,a.trace(x,CAL)[640+p.d:33408+p.d:8],atol=1e-10)
    v=folded(p.noise,p.tau)
    z=fft.irfft(p.noise*np.exp(J*p.tau))[:,::4]
    np.testing.assert_allclose(v,z,atol=1e-12)
    np.testing.assert_array_equal(c['gradient'],c['timing']+b['gradient'])
def test_centered_branch():
    p=Plant(params(core().loc['05_003_00']),.045,'clean')
    assert p.power==0 and abs(p.root(p.tau)-p.tau)<1e-11
    fair(evaluate(p,'B'),evaluate(p,'C'))

