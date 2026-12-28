"""Optional row-wise failure budgeting using KLP Thm 9.2 as stated.
This is a local bound relative to the state actually provided, not an
end-to-end guarantee for logits. No re-normalization in the bound.
"""
from math import sqrt,comb
from .estimate import read,save,shots,rows_needed
def budget(d,r,eta):
    p=d**(-.83)
    if p>=.5:raise ValueError("need a one-run bound below 1/2")
    for k in range(1,501,2):
        tail=sum(comb(k,j)*p**j*(1-p)**(k-j) for j in range(k//2+1,k+1))
        if r*tail<=eta:return k,r*tail
    raise ValueError("need more trials")
def main():
    cases=[]
    for row in read('cpu_summary'):
        n,d,l,h=[int(row[x]) for x in ('N','d','L','H')]
        r=rows_needed(n,l)
        for local in [.1,.03,.01,.003]:
            delta=local/(1+sqrt(2))
            k,ub=budget(d,r,.01);m=shots(d,delta)
            calls=2*r*k*m
            cases.append(dict(N=n,d=d,L=l,H=h,target_local_linf=local,delta=delta,per_stage=m,
                 median_repeats=k,row_union_failure_upper=ub,state_calls=calls,
                 required_copies_s=calls/float(row['median_s'])))
    save('confidence',cases)
if __name__=='__main__':main()
