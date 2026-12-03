"""Datacor FPL points predictor: daily update.

Downloads the latest data from the official FPL API, projects every player's points for the next
six gameweeks, and writes games/fpl-points-predictor.html from fpl/predictor-template.html.
Run from the repo root:  python fpl/update.py
Test without the internet:  python fpl/update.py --offline some/folder   (bootstrap-static.json,
fixtures.json and element-summary/<id>.json saved from the API)

If nothing has changed since the last run, the page is left untouched (so no commit, no redeploy).
"""
import argparse, datetime, hashlib, json, math, os, sys, time, urllib.request
import numpy as np, pandas as pd

API = 'https://fantasy.premierleague.com/api/'
HERE = os.path.dirname(os.path.abspath(__file__))
# Works whether the files sit in an fpl/ folder or at the top of the repo.
ROOT = os.path.dirname(HERE) if os.path.basename(HERE) == 'fpl' else HERE
TEMPLATE = next((t for t in (os.path.join(HERE, 'predictor-template.html'),
                             os.path.join(ROOT, 'fpl', 'predictor-template.html'))
                 if os.path.exists(t)), os.path.join(HERE, 'predictor-template.html'))
OUT = os.path.join(ROOT, 'games', 'fpl-points-predictor.html')
NMAX = 6  # gameweeks ahead

GOAL = {'GK': 10, 'DEF': 6, 'MID': 5, 'FWD': 4}
CS = {'GK': 4, 'DEF': 4, 'MID': 1, 'FWD': 0}
DC_T = {'DEF': 10, 'MID': 12, 'FWD': 12}
ET = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}
# fixed from earlier work (see the method note on the page)
FLOOR = {'GK': 4.0, 'DEF': 4.0, 'MID': 4.5, 'FWD': 4.5}  # launch minimum prices
CURVE = {'DEF': [-0.967, 0.8464], 'FWD': [0.022, 0.4383], 'GK': [0.768, 0.5306], 'MID': [0.326, 0.4386]}  # 2025-26 pts per game vs price
REPL = {k: round(CURVE[k][0] + CURVE[k][1] * v, 3) for k, v in FLOOR.items()}
ACC = {'pred': {'mae': 1.143, 'corr': 0.547, 'top50': 4.08, 'captain': 7.17},
       'fplxp': {'mae': 1.193, 'corr': 0.395, 'top50': 2.97, 'captain': 4.5},
       'form5': {'mae': 1.188, 'corr': 0.501, 'top50': 3.85, 'captain': 5.0},
       'seasonavg': {'mae': 1.202, 'corr': 0.503, 'top50': 3.76, 'captain': 4.17}}
LABELS = ['app', 'goals', 'assists', 'cs', 'gc', 'bonus', 'saves', 'dc', 'cards']
PARTS = ['xg', 'xa', 'bonus', 'sv', 'dc', 'cards']


# ---------------------------------------------------------------- download
def get(path, offline=None, tries=4):
    if offline:
        with open(os.path.join(offline, path.strip('/').replace('/', os.sep) + ('.json' if not path.endswith('.json') else ''))) as f:
            return json.load(f)
    for i in range(tries):
        try:
            req = urllib.request.Request(API + path, headers={'User-Agent': 'Mozilla/5.0 (datacor FPL predictor; daily update)'})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def load(offline=None):
    boot = get('bootstrap-static/', offline)
    fixtures = get('fixtures/', offline)
    els = boot['elements']
    rows = []
    for k, e in enumerate(els):
        if e.get('minutes', 0) <= 0 and not offline:
            continue  # never played this season: no history worth fetching
        try:
            h = get(f"element-summary/{e['id']}/", offline)['history']
        except FileNotFoundError:
            continue
        for r in h:
            r['element'] = e['id']
        rows += h
        if not offline:
            time.sleep(0.15)  # be polite to the API
    return boot, fixtures, pd.DataFrame(rows)


# ---------------------------------------------------------------- helpers
def e_half(lam):
    """E[floor(G/2)] for G ~ Poisson(lam): the expected goals-conceded penalty."""
    return sum(math.floor(k / 2) * math.exp(-lam) * lam ** k / math.factorial(k) for k in range(15))


def points_rows(df):
    """FPL scoring applied to expected events (xpts) and, as a check, to actual events (recon)."""
    df = df[df.minutes > 0].copy()
    pos = df.position
    app = np.where(df.minutes >= 60, 2, 1)
    fixed = (df.bonus - df.yellow_cards - 3 * df.red_cards - 2 * df.own_goals - 2 * df.penalties_missed
             + 5 * df.penalties_saved + np.where(pos == 'GK', df.saves // 3, 0)
             + np.where(pos.map(DC_T).notna() & (df.defensive_contribution >= pos.map(DC_T).fillna(99)), 2, 0))
    gk_def = pos.isin(['GK', 'DEF']); full = df.minutes >= 60
    df['recon'] = (app + df.goals_scored * pos.map(GOAL) + 3 * df.assists + np.where(full & (df.goals_conceded == 0), pos.map(CS), 0)
                   - np.where(gk_def, df.goals_conceded // 2, 0) + fixed)
    lam = df.expected_goals_conceded.clip(lower=0)
    df['xpts'] = (app + df.expected_goals * pos.map(GOAL) + 3 * df.expected_assists + np.where(full, np.exp(-lam) * pos.map(CS), 0)
                  - np.where(gk_def, lam.map(e_half), 0) + fixed)
    return df


# ---------------------------------------------------------------- model
def build(boot, fixtures, g):
    teams = {t['id']: [t['name'], t['short_name']] for t in boot['teams']}
    raw = pd.DataFrame(boot['elements']).set_index('id')
    fx = pd.DataFrame(fixtures)
    num = ['expected_goals', 'expected_assists', 'expected_goals_conceded']
    for c in num:
        g[c] = pd.to_numeric(g[c], errors='coerce').fillna(0.0)
    if 'defensive_contribution' not in g:
        g['defensive_contribution'] = 0
    for c in ['minutes', 'goals_scored', 'assists', 'goals_conceded', 'own_goals', 'penalties_saved', 'penalties_missed',
              'yellow_cards', 'red_cards', 'saves', 'bonus', 'starts', 'total_points', 'defensive_contribution', 'round', 'fixture', 'opponent_team']:
        g[c] = pd.to_numeric(g[c], errors='coerce').fillna(0).astype(int)
    g['was_home'] = g.was_home.astype(bool)
    g = g.rename(columns={'round': 'GW'})
    g['position'] = g.element.map(raw.element_type).map(ET)
    fxi = fx.set_index('id')
    g['tid'] = [int(fxi.at[f, 'team_h'] if h else fxi.at[f, 'team_a']) for f, h in zip(g.fixture, g.was_home)]
    done = set(fx[fx.finished == True].id)
    g = g[g.fixture.isin(done)].copy()
    LAST = int(g.GW.max())
    pending = fx[(fx.finished != True) & fx.event.notna()]
    START = int(pending.event.min())

    # team attack / defence: xG for and against per game, pulled towards average by 4 games
    tm = g.groupby(['fixture', 'tid', 'opponent_team', 'was_home']).expected_goals.sum().reset_index()
    avg = tm.expected_goals.mean()
    home_f = tm[tm.was_home].expected_goals.mean() / avg; away_f = tm[~tm.was_home].expected_goals.mean() / avg
    K = 4; att = {}; dfn = {}
    for t in teams:
        f = tm[tm.tid == t]; a = tm[tm.opponent_team == t]
        att[t] = (f.expected_goals.sum() + K * avg) / (len(f) + K) / avg
        dfn[t] = (a.expected_goals.sum() + K * avg) / (len(a) + K) / avg

    # per-90 rates, each part pulled towards the position average by three 90s
    pl = g[g.minutes > 0].copy()
    pl['dc'] = np.where(pl.position.map(DC_T).notna() & (pl.defensive_contribution >= pl.position.map(DC_T).fillna(99)), 2, 0)
    pl['sv'] = np.where(pl.position == 'GK', pl.saves // 3 + 5 * pl.penalties_saved, 0)
    pl['cards'] = -pl.yellow_cards - 3 * pl.red_cards - 2 * pl.own_goals - 2 * pl.penalties_missed
    pl['xg'] = pl.expected_goals; pl['xa'] = pl.expected_assists
    agg = pl.groupby(['element', 'position']).agg(mins=('minutes', 'sum'), **{c: (c, 'sum') for c in PARTS},
                                                   G=('goals_scored', 'sum'), A=('assists', 'sum')).reset_index()
    pos_rate = {}
    for pos, d in agg[agg.mins >= 450].groupby('position'):
        m = d.mins.sum() / 90; pos_rate[pos] = {c: d[c].sum() / m for c in PARTS}
    for c in PARTS:
        agg[c + '90'] = [(r[c] + 3 * pos_rate[r.position][c]) / (r.mins / 90 + 3) for _, r in agg.iterrows()]

    # minutes: last five gameweeks of his team's games; availability from FPL's flags
    rec = g[g.GW > LAST - 5]
    tg = rec.groupby('tid').fixture.nunique()
    m5 = rec.groupby('element').agg(st=('starts', 'sum'), apps=('minutes', lambda x: (x > 0).sum()), tid=('tid', 'last'))
    m5['games'] = m5.tid.map(tg)
    agg = agg.merge(m5[['st', 'apps', 'games']], left_on='element', right_index=True, how='left').fillna({'st': 0, 'apps': 0, 'games': 5})
    agg['tid'] = agg.element.map(raw.team); agg['price'] = agg.element.map(raw.now_cost / 10)
    lastmin = g[g.GW == LAST].groupby('element').minutes.sum()

    def avail(e):
        s = raw.at[e, 'status']; c = raw.at[e, 'chance_of_playing_next_round']
        if s == 'a': return 1.0
        if s == 'u': return 0.0
        if c is not None and not pd.isna(c): return float(c) / 100
        return 0.5 if s == 'd' else 0.0

    def parts(r, pos, st, sub, mult, lam_ag):
        p60, pany, mfrac = 0.88 * st, st + sub, 0.93 * st + 0.22 * sub
        return [p60 * 2 + max(0, pany - p60), mfrac * GOAL[pos] * r.xg90 * mult, mfrac * 3 * r.xa90 * mult,
                p60 * CS[pos] * math.exp(-lam_ag), -p60 * e_half(lam_ag) if pos in ('GK', 'DEF') else 0.0,
                mfrac * r.bonus90, mfrac * r.sv90, mfrac * r.dc90, mfrac * r.cards90]

    up = pending[(pending.event >= START) & (pending.event < START + NMAX)].sort_values('kickoff_time')
    players = {}
    for r in agg.itertuples():
        e = int(r.element); pos = r.position; t = int(r.tid)
        if raw.at[e, 'status'] == 'u':
            continue
        games = max(1, int(r.games)); st0 = min(1.0, r.st / games); sub0 = max(0.0, min(1.0 - st0, (r.apps - r.st) / games))
        av0 = avail(e)
        weeks = {}
        for f in up[(up.team_h == t) | (up.team_a == t)].itertuples():
            home = f.team_h == t; o = int(f.team_a if home else f.team_h); k = int(f.event) - START
            av = av0 + (1 - av0) * min(1.0, k / 4)  # a doubt or injury fades over four gameweeks
            st, sub = st0 * av, sub0 * av
            hf = home_f if home else away_f
            mult = dfn[o] * hf
            lam_ag = avg * att[o] * dfn[t] * (away_f if home else home_f)
            ep = sum(parts(r, pos, st, sub, mult, lam_ag)); es = sum(parts(r, pos, 1.0, 0.0, mult, lam_ag))
            weeks.setdefault(int(f.event), []).append(dict(
                o=o, h=bool(home), fid=int(f.id), st=round(st, 3), sub=round(sub, 3), ep=round(ep, 2), es=round(es, 2),
                opd=round(dfn[o], 4), opa=round(att[o], 3), hf=round(hf, 4), gf=round(avg * att[t] * dfn[o] * hf, 2),
                ga=round(lam_ag, 4), cs=round(math.exp(-lam_ag), 4)))
        if sum(x['ep'] for w in weeks.values() for x in w) < 0.3:
            continue
        players[e] = dict(n=raw.at[e, 'web_name'], fn=f"{raw.at[e, 'first_name']} {raw.at[e, 'second_name']}", pos=pos, t=t,
                          price=float(r.price), own=float(raw.at[e, 'selected_by_percent']), status=raw.at[e, 'status'],
                          news=raw.at[e, 'news'] if isinstance(raw.at[e, 'news'], str) else '', av=round(av0, 2), s5=int(r.st), g5=int(games),
                          lw=int(lastmin[e]) if e in lastmin.index else None, st5=round(st0, 2),
                          mins=int(r.mins), G=int(r.G), A=int(r.A), xg=round(float(r.xg), 2), xa=round(float(r.xa), 2),
                          r90={c: round(float(getattr(r, c + '90')), 3) for c in PARTS}, wk=weeks)

    # season so far: actual vs expected points, game by game, and value for money
    hp = points_rows(g.copy())
    mism = (hp.recon != hp.total_points).mean()
    print(f'scoring check: expected-points rules reproduce actual points in {1 - mism:.1%} of rows')
    for e, d in hp.groupby('element'):
        if e not in players: continue
        rows = []
        for gw in range(1, LAST + 1):
            x = d[d.GW == gw]
            if len(x) == 0: rows.append(None); continue
            rows.append([int(x.total_points.sum()), round(float(x.xpts.sum()), 2), int(x.minutes.sum()), round(float(x.expected_goals.sum()), 2),
                         round(float(x.expected_assists.sum()), 2), int(x.goals_scored.sum()), int(x.assists.sum()), int(x.bonus.sum()),
                         [int(o) for o in x.opponent_team], bool(x.was_home.iloc[0])])
        players[e]['hist'] = rows
    for p in players.values():
        p.setdefault('hist', [None] * LAST)
    pa = hp.groupby(['element', 'position']).agg(apps=('minutes', 'size'), pts=('total_points', 'sum'), xpts=('xpts', 'sum')).reset_index()
    pa = pa[pa.apps >= 4].copy()
    pa['pg'] = pa.pts / pa.apps; pa['xpg'] = pa.xpts / pa.apps
    pm = pa.groupby('position').xpg.transform('mean')
    pa['xps'] = (pa.xpg * pa.apps + 3 * pm) / (pa.apps + 3)
    for r in pa.itertuples():
        e = int(r.element)
        if e not in players: continue
        imp = CURVE[r.position][0] + CURVE[r.position][1] * players[e]['price']
        v = r.xps - imp; l = r.pg - r.xpg
        q = ('Worth it' if l <= 0.75 else 'Worth it, and lucky') if v >= 0 else ('Unlucky' if l < -0.75 else ('Riding his luck' if l > 0.75 else 'Overpriced'))
        players[e]['val'] = dict(apps=int(r.apps), pg=round(r.pg, 2), xpg=round(r.xpg, 2), xps=round(r.xps, 2), imp=round(imp, 2), v=round(v, 2), l=round(l, 2), q=q)

    kos = {int(f.id): f.kickoff_time for f in up.itertuples()}
    return dict(kos=kos, start=START, nmax=NMAX, lastGW=LAST, labels=LABELS, avgxg=round(avg, 3), teams=teams,
                floor=FLOOR, repl=REPL, curve=CURVE, players=players, acc=ACC,
                teamRat={int(t): [round(att[t], 3), round(dfn[t], 3)] for t in teams})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--offline'); ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    boot, fixtures, g = load(a.offline)
    if g.empty:
        sys.exit('no match data downloaded; leaving the page as it is')
    data = build(boot, fixtures, g)
    if len(data['players']) < 200:
        sys.exit(f"only {len(data['players'])} players projected; something looks wrong, leaving the page as it is")
    body = json.dumps(data, separators=(',', ':'), default=lambda x: None if x != x else x)
    digest = hashlib.sha1(body.encode()).hexdigest()[:12]
    if os.path.exists(a.out) and f'data-hash="{digest}"' in open(a.out, encoding='utf8').read():
        print('no change since the last update'); return
    data['updated'] = datetime.datetime.now(datetime.timezone.utc).astimezone().strftime('%-d %b %Y')
    html = open(TEMPLATE, encoding='utf8').read()
    html = html.replace('__DATA__', json.dumps(data, separators=(',', ':'), default=lambda x: None if x != x else x)).replace('__LASTGW__', str(data['lastGW']))
    html = html.replace('<html lang="en">', f'<html lang="en" data-hash="{digest}">', 1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, 'w', encoding='utf8').write(html)
    top = sorted(((sum(x['ep'] for x in p['wk'].get(data['start'], [])), p['n']) for p in data['players'].values()), reverse=True)[:5]
    print(f"wrote {a.out}: GW{data['start']}–{data['start'] + NMAX - 1}, data to GW{data['lastGW']}, {len(data['players'])} players; top: {top}")


if __name__ == '__main__':
    main()
