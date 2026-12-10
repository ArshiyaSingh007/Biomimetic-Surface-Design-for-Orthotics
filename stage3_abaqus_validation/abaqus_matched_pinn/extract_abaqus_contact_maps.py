"""Extract Abaqus skin-surface contact maps (12 x 9 node grid) and skin/separator stress stats
from the .rpt field reports. Node label on the skin contact face = 27*i + j + 1
(i = 0..11 across the 17 mm width, j = 0..8 along the 12 mm height), inferred from the
element/node numbering in the report."""
import sys, re, json, collections, numpy as np
SKIN = 'P2026-10-09-13-41-14-505-1'; SEP = 'P2026-10-09-13-33-31-046-1'

def read_block(path, start, end):
    out = collections.defaultdict(list); part = None
    with open(path) as f:
        for k, l in enumerate(f, 1):
            if k < start: continue
            if k > end: break
            m = re.search(r'for part: (\S+)', l)
            if m: part = m.group(1); continue
            t = l.split()
            if part and t and t[0].isdigit():
                try: out[part].append([float(x) for x in t])
                except ValueError: pass
    return out

def contact_grid(rows):
    nodes = collections.defaultdict(list)
    for r in rows: nodes[int(r[2])].append(r[3:6])
    P = np.full((12, 9), np.nan); S1 = P.copy(); S2 = P.copy()
    for n, v in nodes.items():
        i, j = divmod(n - 1, 27)
        assert j < 9, n
        v = np.mean(v, 0); P[i, j], S1[i, j], S2[i, j] = v
    return P * 1e3, S1 * 1e3, S2 * 1e3   # kPa

def stress_stats(rows):
    # cols: elem node Mises MaxP MaxP(a) MidP MinP Tresca Pressure ThirdInv S11 S22 S33 S12 S13 S23 (MPa)
    a = np.array([r[:16] for r in rows if len(r) >= 16])
    mis = a[:, 2] * 1e3; pr = a[:, 8] * 1e3
    return dict(n=len(a), mises_mean=mis.mean(), mises_p50=np.percentile(mis, 50), mises_p99=np.percentile(mis, 99),
                mises_max=mis.max(), pressure_mean=pr.mean(), pressure_min=pr.min(), pressure_max=pr.max())

def summarise(path, s_start, s_end, c_start, c_end, tag):
    st = read_block(path, s_start, s_end); ct = read_block(path, c_start, c_end)
    P, S1, S2 = contact_grid(ct[SKIN])
    inc = P > 0
    res = dict(tag=tag, contact_nodes=int(inc.sum()), surface_nodes=int(P.size), contact_node_fraction=float(inc.mean()),
               cpress_mean_contact_kPa=float(P[inc].mean()), cpress_max_kPa=float(P.max()),
               cpress_mean_all_kPa=float(P.mean()),
               cshear_mag_mean_contact_kPa=float(np.hypot(S1, S2)[inc].mean()),
               skin_stress_kPa=stress_stats(st[SKIN]), sep_stress_kPa=stress_stats(st[SEP]))
    sep_nodes = collections.defaultdict(list)
    for r in ct[SEP]: sep_nodes[int(r[2])].append(r[3])
    sp = np.array([np.mean(v) for v in sep_nodes.values()]) * 1e3
    res['sep_surface'] = dict(nodes=len(sp), in_contact=int((sp > 0).sum()), cpress_mean_contact_kPa=float(sp[sp > 0].mean()))
    return res, P, S1, S2

if __name__ == '__main__':
    A = '/home/claude/archive/'
    sq, Psq, S1sq, S2sq = summarise(A + 'squeeze_end.rpt', 638553, 662507, 662508, 10**9, 'squeeze_end t=1.0')
    sl, Psl, S1sl, S2sl = summarise(A + 'uploads/hearth/2d013447-621a-4309-8e7e-623460c3ac16', 1, 23978, 23979, 26652, 'slide inc5 t=0.0675')
    np.savez('abq/abaqus_maps.npz', P_sq=Psq, S1_sq=S1sq, S2_sq=S2sq, P_sl=Psl, S1_sl=S1sl, S2_sl=S2sl)
    json.dump(dict(squeeze=sq, slide5=sl), open('abq/abaqus_summary.json', 'w'), indent=1, default=float)
    print(json.dumps(dict(squeeze=sq, slide5=sl), indent=1, default=float))
    np.set_printoptions(linewidth=200, precision=0, suppress=True)
    print('CPRESS kPa squeeze end (rows i = across width, cols j = along height)'); print(Psq)
    print('|CSHEAR| kPa slide inc5'); print(np.hypot(S1sl, S2sl).round(2))
