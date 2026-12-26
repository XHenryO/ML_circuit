import numpy as np
import torch
from scipy import linalg, signal
from .channel import fir_response

METHODS = ('bypass','zf_limited','ls_fir','trainable_fir')


def geometry(c):
    s = c['sps']
    m = int(c['span_ui']*s)+1
    delay = round(s*(c['delay_ui']+c['phase_ui']))
    return m, delay, round(s*c['initial_tap_ui'])


def windows(wave, delay, m):
    # Column 0 is current sample. All intervening samples, stride 1 inside each row.
    start = wave.idx+delay-m+1
    if start.min()<0 or start.max()+m>len(wave.rx):
        raise ValueError("insufficient guard")
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(wave.rx,m)[start,::-1])


def zf(channel, m, cfg, s):
    fs = channel.fs
    hz = np.linspace(0, min(fs/2, cfg['band_ghz']*1e9), 1025)
    delay = int(cfg['delay_ui']*s)
    basis = np.exp(-2j*np.pi*np.outer(hz/fs,np.arange(m)))
    goal = np.exp(-2j*np.pi*hz*delay/fs)
    a = basis*channel.response(hz)[:,None]
    penalty = np.sqrt(cfg['ridge']*len(hz))*np.eye(m)
    w = linalg.lstsq(np.vstack([a.real,a.imag,penalty]),np.r_[goal.real,goal.imag,np.zeros(m)])[0]
    peak = np.abs(signal.freqz(w,worN=16385,include_nyquist=True)[1]).max()
    return w, dict(delay=delay,band_hz=hz[-1],ridge=cfg['ridge'],max_gain=peak,grid=16385)


def least_squares(x, y):
    w, _, rank, sv = linalg.lstsq(x,y,lapack_driver='gelsd')
    residual = x@w-y
    return w, dict(rank=int(rank),condition=float(sv[0]/sv[-1]),sse=float(residual@residual),
                   train_mse=float(np.mean(residual**2)),singular=sv.tolist())


def objective(x,y,w):
    return (x.mv(w)-y).square().mean()


def fit(x,y,v,t,init,c):
    """Direct, differentiable FIR at every chosen sampling instant."""
    opts, device = c['optimizer'], c['device']
    if opts['name'] != 'Adam':
        raise ValueError('unsupported optimizer')
    x,y,v,t = (torch.as_tensor(a,device=device,dtype=torch.float64) for a in (x,y,v,t))
    w = torch.zeros(x.shape[1],device=device,dtype=x.dtype)
    w[init] = 1.
    w.requires_grad_()
    adam = torch.optim.Adam([w],lr=opts['lr'])
    polish = torch.optim.LBFGS([w],max_iter=1,max_eval=24,history_size=30,tolerance_change=1e-15,
                              tolerance_grad=opts['grad_stop'],line_search_fn='strong_wolfe')
    history = []
    best_loss = float('inf')
    batch = opts['batch'] or len(y)
    for epoch in range(opts['epochs']+opts['lbfgs_steps']+1):
        stage = 'init' if not epoch else ('adam' if epoch<=opts['epochs'] else 'lbfgs')
        if stage=='adam':
            for start in range(0,len(y),batch):
                part = slice(start,start+batch)
                adam.zero_grad()
                objective(x[part],y[part],w).backward()
                adam.step()
        elif stage=='lbfgs':
            def closure():
                polish.zero_grad()
                loss = objective(x,y,w)
                loss.backward()
                return loss
            polish.step(closure)
        w.grad = None
        loss = objective(x,y,w)
        loss.backward()
        with torch.no_grad():
            val = objective(v,t,w).item()
            grad = w.grad.norm().item()
            last = w.cpu().numpy().copy()
            if not np.isfinite([val,loss.item(),grad]).all():
                raise FloatingPointError(f'nonfinite training at {epoch}')
            if val < best_loss:
                best_loss, best_epoch, best = val, epoch, last.copy()
            history.append(dict(epoch=epoch,stage=stage,train_mse=loss.item(),val_mse=val,
                          grad_norm=grad,lr=float(polish.state[w].get('t') or 0.) if stage=='lbfgs' else opts['lr'],
                          taps=last.tolist()))
            if grad <= opts['grad_stop']:
                break
    return best, last, best_epoch, history
