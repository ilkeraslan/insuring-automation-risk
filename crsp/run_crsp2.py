#!/usr/bin/env python3
"""Second CRSP run: longest available sample, core vs supplemental exposure sorts, and dated AI-release events.
Run:  python run_crsp2.py   Writes crsp2_output.json and crsp2_log.txt next to this file."""
import os, sys, json, traceback, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_crsp as rc
rc.LOG = open(os.path.join(HERE, 'crsp2_log.txt'), 'w'); log = rc.log
EVENTS = {'2022-11-30': 'ChatGPT', '2023-03-14': 'GPT-4', '2023-07-11': 'Claude 2', '2023-11-06': 'GPT-4 Turbo', '2023-12-06': 'Gemini 1.0',
          '2024-03-04': 'Claude 3', '2024-05-13': 'GPT-4o', '2024-06-20': 'Claude 3.5 Sonnet', '2024-09-12': 'o1', '2024-12-20': 'o3 announced',
          '2025-02-24': 'Claude 3.7 Sonnet', '2025-03-25': 'Gemini 2.5 Pro', '2025-05-22': 'Claude 4', '2025-08-07': 'GPT-5',
          '2025-09-29': 'Claude Sonnet 4.5', '2025-11-18': 'Gemini 3'}

def pick_schema(db):
    best = None
    for sch in ['crsp_m_stock', 'crsp_q_stock', 'crsp_a_stock', 'crsp']:
        d = rc.try_sql(db, f"select max(dlycaldt) as m from {sch}.dsf_v2 where dlycaldt >= '2025-06-01'", 'maxdate ' + sch)
        if d is not None and len(d) and pd.notna(d.m.iloc[0]):
            m = pd.Timestamp(d.m.iloc[0]); log(sch, 'ends', m.date())
            if best is None or m > best[1]: best = (sch, m)
    if best is None: raise RuntimeError('no dsf_v2 schema readable')
    return best

def get_daily(db, sch, permnos):
    c2 = rc.cols(db, sch, 'dsf_v2'); filt = ''
    if {'sharetype', 'securitytype', 'securitysubtype', 'usincflg'} <= c2:
        filt = " and sharetype='NS' and securitytype='EQTY' and securitysubtype='COM' and usincflg='Y'"
    out = []; pl = [int(p) for p in permnos]
    for i in range(0, len(pl), 700):
        q = f"""select permno, dlycaldt as date, dlyret as ret, dlycap as cap, abs(dlyprc) as prc from {sch}.dsf_v2
                where dlycaldt >= '{rc.START}' and dlyret is not null and dlyret > -1 and permno in ({','.join(map(str, pl[i:i+700]))}){filt}"""
        d = rc.try_sql(db, q, f'daily chunk {i}')
        if d is None: raise RuntimeError('daily query failed')
        out.append(d)
    d = pd.concat(out); d['date'] = pd.to_datetime(d.date); d['permno'] = d.permno.astype(int)
    for c in ('ret', 'cap', 'prc'): d[c] = d[c].astype(float)
    return d.sort_values(['permno', 'date'])

def weekly_from_daily(d):
    d = d.copy(); d['wk'] = d.date.dt.to_period('W-SUN').dt.start_time; d['l'] = np.log1p(d.ret)
    g = d.groupby(['permno', 'wk']); w = g.agg(l=('l', 'sum'), cap=('cap', 'last'), prc=('prc', 'last'), nd=('ret', 'size')).reset_index()
    w['ret'] = np.expm1(w.l); return w[['permno', 'wk', 'ret', 'cap', 'prc', 'nd']]

def daily_port(d, sc):
    d = d.copy(); d['lcap'] = d.groupby('permno').cap.shift(1); d['lprc'] = d.groupby('permno').prc.shift(1)
    d = d[(d.lcap > 0) & (d.lprc >= 1)].merge(sc[['permno', 'q']], on='permno'); d = d[d.q.isin([1, 5])]
    d['wr'] = d.ret * d.lcap; g = d.groupby(['date', 'q']); v = (g.wr.sum() / g.lcap.sum()).unstack(); e = g.ret.mean().unstack()
    return pd.DataFrame({'amh_vw': v[5] - v[1], 'amh_ew': e[5] - e[1]})

def welch(a, b):
    return float((a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))

def events(D, win, rng):
    """D: daily frame indexed by date with amh_vw, amh_ew, mkt (excess). win: number of trading days from the event day."""
    idx = D.index; ev = np.zeros(len(D), bool); used = []
    for s in EVENTS:
        pos = idx.searchsorted(pd.Timestamp(s))
        if pos < len(idx) and (idx[pos] - pd.Timestamp(s)).days <= 4: ev[pos:pos + win] = True; used.append(s)
    post = idx >= pd.Timestamp('2022-11-30'); o = dict(window_days=win, events_used=len(used), event_days=int(ev.sum()), other_days_post=int((post & ~ev).sum()))
    for c in ('amh_vw', 'amh_ew', 'mkt'):
        a, b = D[c].values[ev], D[c].values[post & ~ev]
        o[c] = dict(mean_event_bp=1e4 * a.mean(), mean_other_bp=1e4 * b.mean(), t_diff=welch(a, b), t_event=float(a.mean() / np.sqrt(a.var(ddof=1) / len(a))))
    f = D.mkt.values[post]; e = ev[post]; b = f.mean() / f.var(ddof=1); m = 1 - b * (f - f.mean()); k = m[e].mean() / m[~e].mean(); ks = []
    n = len(f)
    for _ in range(2000):
        i = rng.integers(0, n, n); ff, ee = f[i], e[i]
        if ee.sum() < 3: continue
        bb = ff.mean() / ff.var(ddof=1); mm = 1 - bb * (ff - ff.mean()); ks.append(mm[ee].mean() / mm[~ee].mean())
    o['kappa_event_market'] = [float(k), float(np.quantile(ks, .025)), float(np.quantile(ks, .975))]
    return o

def ff3(W, db):
    d = rc.try_sql(db, f"select date, mktrf, smb, hml, rf from ff.factors_daily where date >= '{rc.START}'", 'ff3')
    if d is None: return None
    d['date'] = pd.to_datetime(d.date); d['wk'] = d.date.dt.to_period('W-SUN').dt.start_time
    for c in ('mktrf', 'smb', 'hml'): d[c] = np.log1p(d[c].astype(float))
    f = np.expm1(d.groupby('wk')[['mktrf', 'smb', 'hml']].sum()); X = W.set_index('wk').join(f, how='inner'); res = {}
    for tag, mask in (('full', X.index >= '2000-01-01'), ('post', X.index >= '2022-12-05')):
        Z = X[mask]; y = (Z.q5 - Z.q1).values; A = np.column_stack([np.ones(len(Z)), Z.mktrf, Z.smb, Z.hml]); b, *_ = np.linalg.lstsq(A, y, rcond=None)
        e = y - A @ b; s2 = e @ e / (len(y) - 4); se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
        res[tag] = dict(n=int(len(y)), alpha_ann=52 * b[0], t_alpha=b[0] / se[0], beta_mkt=b[1], t_mkt=b[1] / se[1], beta_smb=b[2], t_smb=b[2] / se[2], beta_hml=b[3], t_hml=b[3] / se[3])
    return res

def main():
    import wrds
    db = wrds.Connection(wrds_username=os.environ['WRDS_USER'])
    fs = pd.read_csv(os.path.join(HERE, 'firmscores.csv')); fs['gvkey'] = fs.gvkey.astype(int)
    links, lsrc = rc.get_links(db, set(fs.gvkey)); sc0 = fs.merge(links, on='gvkey').drop_duplicates('permno')
    sch, mx = pick_schema(db); log('using', sch, 'through', mx.date())
    d = get_daily(db, sch, sc0.permno.unique()); log('daily rows', len(d), 'firms', d.permno.nunique(), d.date.min().date(), d.date.max().date())
    sc0 = sc0[sc0.permno.isin(d.permno.unique())].copy(); wk = weekly_from_daily(d)
    mkt, msrc = rc.get_market(db)
    fd = rc.try_sql(db, f"select date, mktrf, rf from ff.factors_daily where date >= '{rc.START}'", 'ff daily'); fd['date'] = pd.to_datetime(fd.date); fd = fd.set_index('date').astype(float)
    out = dict(schema=sch, crsp_end=str(mx.date()), ff_end=str(fd.index.max().date()), firms=int(len(sc0)), events=EVENTS, sorts={})
    rng = np.random.default_rng(7)
    for name, col in (('total', 'firmgenaiexp_estz_total'), ('core', 'firmgenaiexp_estz_core'), ('supplemental', 'firmgenaiexp_estz_supplemental')):
        sc = sc0.copy(); sc['q'] = pd.qcut(sc[col].rank(method='first'), 5, labels=False) + 1
        W = rc.build(wk, sc, mkt); a = rc.analyse(W, {})
        o = dict(first=a['first'], last=a['last'], weeks=a['weeks'], n_firms=a['n_firms'], mkt=a['mkt'])
        for w in ('VW', 'EW'): o[w] = dict(AMH=a[w]['AMH'], kappa=a[w]['kappa'], corr=a[w]['corr_amh_mkt'], cum=a[w]['cum_quarterly'], Q1=a[w]['quintiles']['Q1'], Q5=a[w]['quintiles']['Q5'])
        if name == 'total': o['ff3_vw'] = ff3(W, db); W.round(6).to_csv(os.path.join(HERE, 'crsp2_weekly_portfolios.csv'), index=False)
        P = daily_port(d, sc).join(fd, how='inner'); P['mkt'] = P.mktrf; P['amh_vw'] = P.amh_vw; P = P.dropna(subset=['amh_vw', 'mkt'])
        o['events'] = {f'win{w}': events(P, w, rng) for w in (2, 5)}
        out['sorts'][name] = o; log(name, 'weeks', a['weeks'], 'kappa VW mkt', [round(x, 3) for x in a['VW']['kappa']['mkt_p0.2']], 'post', [round(x, 3) for x in a['VW']['kappa']['mkt_p0.2_post']])
    json.dump(out, open(os.path.join(HERE, 'crsp2_output.json'), 'w'), indent=1, default=float)
    log('DONE 2')

if __name__ == '__main__':
    try: main()
    except Exception:
        log('ERROR'); log(traceback.format_exc()); sys.exit(1)
