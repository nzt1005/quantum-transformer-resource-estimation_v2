"""Same inputs, other tomography error settings. Run after benchmark.py."""
from .benchmark import net,D,L,V,quality,save
if __name__=='__main__':
    model=net(D,L,V)
    rows=list(quality(model,12,2048,3,[.1,.03]))
    save('readout_extra',rows)
    rows.extend(quality(model,12,128,30,[.1,.03,.01]))
    save('readout_extra',rows)
