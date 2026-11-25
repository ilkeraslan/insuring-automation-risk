#!/usr/bin/env python3
"""Value-weighted exposure-sorted portfolios on CRSP and the price of automation states.
Run:  python run_crsp.py   (needs the 'wrds' package and a WRDS account with CRSP)
Writes crsp_output.json, crsp_weekly_portfolios.csv and crsp_log.txt next to this file."""
import os, sys, json, traceback, datetime as dt
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = open(os.path.join(HERE, 'crsp_log.txt'), 'w')
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.write(s + '\n'); LOG.flush()
START = '2019-12-01'

def cols(db, schema, table):
    try:
        d = db.raw_sql(f"select column_name from information_schema.columns where table_schema='{schema}' and table_name='{table}'")
        return set(d.column_name.str.lower())
    except Exception as e:
        log('cols fail', schema, table, repr(e)[:200]); return set()

def try_sql(db, q, label):
    try:
        d = db.raw_sql(q); log('OK', label, len(d)); return d
    except Exception as e:
        log('FAIL', label, repr(e)[:300])
        try: db.connection.rollback()
        except Exception: pass
        return None

def get_links(db, gv):
    for tab in ['crsp.ccmxpf_lnkhist', 'crsp_a_ccm.ccmxpf_lnkhist', 'crsp_q_ccm.ccmxpf_lnkhist', 'crsp_m_ccm.ccmxpf_lnkhist', 'crsp.ccmxpf_linktable']:
        d = try_sql(db, f"select gvkey, lpermno as permno, linktype, linkprim, linkdt, linkenddt from {tab} where linktype in ('LU','LC') and linkprim in ('P','C') and lpermno is not null", 'link ' + tab)
        if d is not None and len(d):
            d['gvkey'] = d.gvkey.astype(int); d['permno'] = d.permno.astype(int)
            d['linkenddt'] = pd.to_datetime(d.linkenddt).fillna(pd.Timestamp('2099-12-31'))
            d = d[d.linkenddt >= pd.Timestamp('2020-01-01')].sort_values('linkenddt').drop_duplicates('gvkey', keep='last')
            return d[d.gvkey.isin(gv)][['gvkey', 'permno']], tab
    fb = pd.read_csv(os.path.join(HERE, 'gvkey_ticker_fallback.csv'))
    for tab in ['crsp.stocknames_v2', 'crsp.stocknames']:
        c = cols(db, *tab.split('.'))
        end = 'secinfoenddt' if 'secinfoenddt' in c else 'nameenddt'
        d = try_sql(db, f"select permno, ticker, {end} as e from {tab} where ticker is not null", 'names ' + tab)
        if d is not None and len(d):
            d = d.sort_values('e').drop_duplicates('ticker', keep='last')
            m = fb.merge(d, left_on='Ticker', right_on='ticker')
            m['permno'] = m.permno.astype(int)
            return m[['gvkey', 'permno']].drop_duplicates('gvkey'), tab + ' (ticker fallback)'
    raise RuntimeError('No CRSP link or names table readable: CRSP is probably not in this subscription.')

def get_weekly(db, permnos):
    plist = ','.join(str(int(p)) for p in permnos)
    c2 = cols(db, 'crsp', 'dsf_v2')
    if {'dlycaldt', 'dlyret', 'dlycap'} <= c2:
        filt = ''
        if {'sharetype', 'securitytype', 'securitysubtype', 'usincflg'} <= c2:
            filt = " and sharetype='NS' and securitytype='EQTY' and securitysubtype='COM' and usincflg='Y'"
        q = f"""select permno, date_trunc('week', dlycaldt)::date as wk, exp(sum(ln(1+dlyret)))-1 as ret,
                (array_agg(dlycap order by dlycaldt desc))[1] as cap, (array_agg(abs(dlyprc) order by dlycaldt desc))[1] as prc, count(*) as nd
                from crsp.dsf_v2 where dlycaldt >= '{START}' and dlyret is not null and dlyret > -1 and permno in ({plist}){filt}
                group by permno, date_trunc('week', dlycaldt)"""
        d = try_sql(db, q, 'weekly dsf_v2' + (' common-stock filter' if filt else ''))
        if d is not None and len(d): return d, 'crsp.dsf_v2' + (' (common stocks)' if filt else '')
    q = f"""select permno, date_trunc('week', date)::date as wk, exp(sum(ln(1+ret)))-1 as ret,
            (array_agg(abs(prc)*shrout order by date desc))[1] as cap, (array_agg(abs(prc) order by date desc))[1] as prc, count(*) as nd
            from crsp.dsf where date >= '{START}' and ret is not null and ret > -1 and permno in ({plist})
            group by permno, date_trunc('week', date)"""
    d = try_sql(db, q, 'weekly legacy dsf')
    if d is not None and len(d): return d, 'crsp.dsf (legacy, no delisting returns)'
    raise RuntimeError('No CRSP daily stock file readable.')

def get_market(db):
    for tab in ['ff.factors_daily', 'ff_all.factors_daily']:
        d = try_sql(db, f"select date, mktrf, rf from {tab} where date >= '{START}'", 'factors ' + tab)
        if d is not None and len(d):
            d['date'] = pd.to_datetime(d.date); d['wk'] = d.date.dt.to_period('W-SUN').dt.start_time
            g = d.groupby('wk').apply(lambda x: pd.Series({'mkt': np.prod(1 + x.mktrf + x.rf) - 1, 'rf': np.prod(1 + x.rf) - 1, 'ndm': len(x)}))
            return g.reset_index(), tab
    return None, 'value-weighted return of the linked sample, risk-free rate set to zero'

# ---------- statistics ----------
def ols(y, x):
    b = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1); a = y.mean() - b * x.mean(); e = y - a - b * x
    s2 = (e ** 2).sum() / (len(y) - 2); sxx = np.var(x, ddof=1) * (len(x) - 1)
    return a, b, a / np.sqrt(s2 * (1 / len(y) + x.mean() ** 2 / sxx)), b / np.sqrt(s2 / sxx)
def stats(y, x, k=52):
    a, b, ta, tb = ols(y, x)
    return dict(n=int(len(y)), mean_ann=k * y.mean(), t_mean=y.mean() / np.sqrt(np.var(y, ddof=1) / len(y)), sd_ann=np.sqrt(k * np.var(y, ddof=1)), beta=b, t_beta=tb, alpha_ann=k * a, t_alpha=ta)
def kappa(z, f, p):
    b = f.mean() / np.var(f, ddof=1); m = 1 - b * (f - f.mean()); cut = np.sort(z)[int(np.floor((1 - p) * len(z)))]; A = z >= cut
    return m[A].mean() / m[~A].mean()
def boot(z, f, p, rng, B=2000, L=4):
    n = len(z); ks = np.empty(B)
    for i in range(B):
        st = rng.integers(0, n, size=int(np.ceil(n / L))); idx = ((st[:, None] + np.arange(L)[None, :]) % n).ravel()[:n]
        ks[i] = kappa(z[idx], f[idx], p)
    return [float(kappa(z, f, p)), float(np.quantile(ks, .025)), float(np.quantile(ks, .975)), float(ks.std(ddof=1))]
def agg(a, k):
    n = (len(a) // k) * k; return np.prod(1 + a[:n].reshape(-1, k), axis=1) - 1

def analyse(W, src):
    """W: weekly frame with columns wk, mkt (excess), q1..q5 (excess, value weighted), e1..e5 (equal weighted), n1..n5"""
    rng = np.random.default_rng(20261125); out = dict(sources=src, first=str(W.wk.iloc[0].date()), last=str(W.wk.iloc[-1].date()), weeks=int(len(W)))
    mk = W.mkt.values; out['mkt'] = dict(mean_ann=52 * mk.mean(), sd_ann=float(np.sqrt(52 * mk.var(ddof=1))), b=mk.mean() / mk.var(ddof=1))
    out['n_firms'] = {f'q{q}': [int(W[f'n{q}'].min()), float(W[f'n{q}'].mean()), int(W[f'n{q}'].max())] for q in range(1, 6)}
    pre = (W.wk < '2022-11-28').values; post = (W.wk >= '2022-12-05').values
    ev = W[(W.wk >= '2022-11-28') & (W.wk <= '2022-12-12')]
    for tag, pf in (('VW', 'q'), ('EW', 'e')):
        q1, q5 = W[pf + '1'].values, W[pf + '5'].values; amh = q5 - q1; o = {}
        o['quintiles'] = {f'Q{q}': stats(W[f'{pf}{q}'].values, mk) for q in range(1, 6)}
        o['AMH'] = dict(full=stats(amh, mk), pre=stats(amh[pre], mk[pre]), post=stats(amh[post], mk[post]))
        o['event_weeks_2022-11-28_to_2022-12-12'] = [[str(d.date()), float(v)] for d, v in zip(ev.wk, (ev[pf + '5'] - ev[pf + '1']).values)]
        K = {}
        for p in (0.1, 0.2, 0.3): K[f'mkt_p{p}'] = boot(amh, mk, p, rng)
        K['mkt_p0.2_post'] = boot(amh[post], mk[post], 0.2, rng)
        K['artificial_p0.2'] = boot(amh, q5, 0.2, rng); K['human_p0.2'] = boot(amh, q1, 0.2, rng)
        a4, m4, q54, q14 = agg(amh, 4), agg(mk, 4), agg(q5, 4), agg(q1, 4)
        K['mkt_p0.2_4wk'] = boot(a4, m4, 0.2, rng, L=3); K['artificial_p0.2_4wk'] = boot(a4, q54, 0.2, rng, L=3); K['human_p0.2_4wk'] = boot(a4, q14, 0.2, rng, L=3)
        K['mkt_p0.2_4wk_post'] = boot(agg(amh[post], 4), agg(mk[post], 4), 0.2, rng, L=3)
        o['kappa'] = K; o['corr_amh_mkt'] = float(np.corrcoef(amh, mk)[0, 1])
        c = np.cumprod(1 + amh); o['cum_quarterly'] = [[str(W.wk.iloc[i].date()), float(c[i])] for i in range(len(c)) if i % 13 == 12 or i == len(c) - 1]
        out[tag] = o
    return out

def build(wk, sc, mkt):
    wk = wk.copy(); wk['wk'] = pd.to_datetime(wk.wk); wk = wk.sort_values(['permno', 'wk'])
    for c in ('ret', 'cap', 'prc'): wk[c] = wk[c].astype(float)
    wk['lcap'] = wk.groupby('permno').cap.shift(1); wk['lprc'] = wk.groupby('permno').prc.shift(1); wk['lwk'] = wk.groupby('permno').wk.shift(1)
    wk = wk[(wk.lcap > 0) & (wk.lprc >= 1) & ((wk.wk - wk.lwk).dt.days <= 14)]
    wk = wk.merge(sc[['permno', 'q']], on='permno')
    allm = wk.groupby('wk').apply(lambda x: np.average(x.ret, weights=x.lcap)).rename('samplemkt')
    g = wk.groupby(['wk', 'q'])
    vw = g.apply(lambda x: np.average(x.ret, weights=x.lcap)).unstack(); ew = g.ret.mean().unstack(); n = g.size().unstack()
    W = pd.DataFrame({'wk': vw.index}).set_index('wk')
    for q in range(1, 6): W[f'q{q}'] = vw[q]; W[f'e{q}'] = ew[q]; W[f'n{q}'] = n[q]
    W = W.join(allm)
    if mkt is not None:
        m = mkt.set_index('wk'); W = W.join(m, how='inner'); W['mkt'] = W.mkt - W.rf
    else:
        W['rf'] = 0.0; W['mkt'] = W.samplemkt
    for q in range(1, 6): W[f'q{q}'] -= W.rf; W[f'e{q}'] -= W.rf
    W = W.dropna(subset=['q1', 'q5', 'mkt']).reset_index()
    return W[W.wk >= '2020-01-06'].iloc[:-1] if len(W) else W   # drop a possibly incomplete last week

def main():
    import wrds
    user = os.environ['WRDS_USER']
    db = wrds.Connection(wrds_username=user)
    fs = pd.read_csv(os.path.join(HERE, 'firmscores.csv')); fs['gvkey'] = fs.gvkey.astype(int)
    links, lsrc = get_links(db, set(fs.gvkey)); log('linked firms', len(links), 'of', len(fs), 'via', lsrc)
    sc = fs.merge(links, on='gvkey').drop_duplicates('permno')
    wk, rsrc = get_weekly(db, sc.permno.unique()); wk['permno'] = wk.permno.astype(int)
    sc = sc[sc.permno.isin(wk.permno.unique())].copy(); sc['q'] = pd.qcut(sc.firmgenaiexp_estz_total.rank(method='first'), 5, labels=False) + 1
    log('firms with returns', len(sc), 'weekly rows', len(wk), 'from', rsrc)
    mkt, msrc = get_market(db); log('market:', msrc)
    W = build(wk, sc, mkt); log('weeks', len(W), W.wk.min(), W.wk.max())
    W.round(6).to_csv(os.path.join(HERE, 'crsp_weekly_portfolios.csv'), index=False)
    out = analyse(W, dict(link=lsrc, returns=rsrc, market=msrc, firms=int(len(sc)), run=str(dt.datetime.now())[:16],
                          exposure_cutoffs=[float(x) for x in sc.groupby('q').firmgenaiexp_estz_total.max()]))
    json.dump(out, open(os.path.join(HERE, 'crsp_output.json'), 'w'), indent=1, default=float)
    log('DONE. kappa (VW):', json.dumps(out['VW']['kappa'], default=float)[:600])

if __name__ == '__main__':
    try: main()
    except Exception:
        log('ERROR'); log(traceback.format_exc()); sys.exit(1)
