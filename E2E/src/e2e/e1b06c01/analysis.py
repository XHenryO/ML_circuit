from .compare import *
from .case006 import run006
from .bench import cost
def run(r,d):
    t=report_forward(r,d)
    frame,diff,dirs=paired(r,d)
    summary(r,d,t,frame,diff)
    run006(r,d)
    cost(r,d)

