import json, collections, sys, os
def verdict(r):
    if r['verdict'] in ('NOARRIVAL','NOSEED'): return r['verdict']
    a=r.get('locked_arrival_mm2') or 0
    if a<0.3: return 'NOARRIVAL'
    f=r['locked_frac_within2']; m=r['locked_median']
    return 'PASS' if (f>=0.7 and abs(m)<2) else ('FAIL' if (abs(m)>=5 or f<0.3) else 'AMBIGUOUS')
P='/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/'
for tag in sys.argv[1:]:
    for suf in ('_shift','_known','_level2'):
        fn=f'{P}rt_{tag}{suf}.jsonl'
        if not os.path.exists(fn): continue
        R=[json.loads(l) for l in open(fn)]
        for sh in (0,-1,1):
            rr=[r for r in R if r['shift']==sh]
            if not rr: continue
            c=collections.Counter(verdict(r) for r in rr); arr=[r for r in rr if verdict(r) not in ('NOARRIVAL','NOSEED')]
            print(tag, suf, 'shift', sh, dict(c), '| medians of arrivals:', sorted(round(r['locked_median'],1) for r in arr) if sh else '')
