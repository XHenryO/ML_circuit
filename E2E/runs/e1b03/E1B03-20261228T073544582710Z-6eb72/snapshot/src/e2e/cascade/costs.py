import gc
import time
import threading
import psutil
import numpy as np
from .physics import PathModel,impulse_response
from .receive import Receiver,timing
from .inputs import data


def benchmark(c):
    cfg = c['cost']
    g = c['guard']
    cal = data(c,cfg['seed'],'cal')[0]
    test = data(c,cfg['seed'],'test')[0]
    proc = psutil.Process()
    result = []
    for s in c['sps']:
        u,v = np.repeat(cal,s),np.repeat(test,s)
        for method in c['methods']:
            timings = []
            for i in range(-cfg['warmup'],cfg['repeats']):
                gc.collect()
                peak = [proc.memory_info().rss]
                start = peak[0]
                stop = threading.Event()
                def observe():
                    while not stop.wait(.001):
                        peak[0] = max(peak[0],proc.memory_info().rss)
                tracker = threading.Thread(target=observe,daemon=True)
                tracker.start()
                begin = time.perf_counter()
                model = PathModel(cfg['fc'],c['eq'][cfg['eq']],s,method,c['kernel_ui'])
                cursor = impulse_response(model)
                t1 = time.perf_counter()
                y0 = model.apply(u)
                y = model.apply(v)
                t2 = time.perf_counter()
                lock = timing(y0,cal[g:-g],g,s,c['rx'])
                rx = Receiver(y,test[g:-g],g,s,cursor,c['rx'])
                t3 = time.perf_counter()
                rx.measure(lock)
                end = time.perf_counter()
                stop.set()
                tracker.join()
                peak[0] = max(peak[0],proc.memory_info().rss)
                if i>=0:
                    timings.append([(t1-begin)*1e3,(t2-t1)*1e3,(t3-t2)*1e3,(end-t3)*1e3,
                                    (end-begin)*1e3,peak[0]/2**20,(peak[0]-start)/2**20])
                del y,y0,rx,model
            vals = np.array(timings)
            result.append(dict(method=method,sps=s,device='CPU',threads=1,dtype='float64',signal='clean',
                       n_cal=len(cal)-2*g,n_test=len(test)-2*g,guard=g,**cfg,
                       **dict(zip(['kernel_ms','wave_ms','receiver_ms','metrics_ms','total_ms'],np.median(vals[:,:5],axis=0))),
                       peak_mib=max(vals[:,5]),increment_mib=max(vals[:,6]),one_test_array_mib=v.nbytes/2**20,
                       total_ms_trials=str(vals[:,4].tolist())))
    return result
