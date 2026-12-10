import sys, re, collections
def blocks(path,start,end):
    out={}
    part=None
    with open(path) as f:
        for i,l in enumerate(f,1):
            if i<start: continue
            if i>end: break
            m=re.search(r'for part: (\S+)',l)
            if m: part=m.group(1); out[part]=[]; continue
            if part is None: continue
            t=l.split()
            if len(t)==6:
                try: out[part].append((int(t[0]),int(t[1]),int(t[2]),float(t[3]),float(t[4]),float(t[5])))
                except: pass
    return out
p=sys.argv[1]; s=int(sys.argv[2]); e=int(sys.argv[3])
b=blocks(p,s,e)
for part,rows in b.items():
    nodes=collections.defaultdict(list)
    for r in rows: nodes[r[2]].append(r[3:])
    avg={n:[sum(x[k] for x in v)/len(v) for k in range(3)] for n,v in nodes.items()}
    inc=[n for n,v in avg.items() if v[0]>1e-6]
    print(part,'rows',len(rows),'nodes',len(avg),'in contact',len(inc))
    if inc:
        pr=[avg[n][0] for n in inc]
        print(' mean CPRESS(contact nodes) kPa',1000*sum(pr)/len(pr),' max',1000*max(pr))
        print(' mean CSHEAR1,2 kPa',1000*sum(avg[n][1] for n in inc)/len(inc),1000*sum(avg[n][2] for n in inc)/len(inc))
        print(' sum CPRESS',sum(pr))
