#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chance Cloud API v1.0
=====================
• עצמאי לחלוטין — ללא תלות בקבצים מקומיים
• נתונים היסטוריים מוטמעים (300 הגרלות)
• מתעדכן אוטומטית ממפעל הפיס בכל בקשה
• מריץ Hungarian Algorithm + כל האסטרטגיות
"""

from flask import Flask, jsonify
from flask_cors import CORS
import requests, gzip, base64, json, os
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
from datetime import datetime
from itertools import combinations

app = Flask(__name__)
CORS(app)

# ════════════════════════════════════════════════════════════════════
# נתונים היסטוריים — 300 הגרלות מוטמעות (מעודכן אוטומטית בקוד)
# ════════════════════════════════════════════════════════════════════
HISTORY_B64 = "H4sIAKS44GkC/4VYu5LjQAj8lS3HG9xFQEg6RMSu/f/fuLJ11kDT0iYu11hGPJqmmefzYY/vr0e8Ptbx8fP99Xzk67uep3mc+uu7vD78+Hif/v1zHufx7X1s53Nv63acxmn4+Fuzsc4ftdiQ08Z/N9b++8dSMRLne1c9ttO/OI63wzmN5OmOl4QETUicf/AS486gFK9juy7UsBXnrOQEDH/ytb3Y6c5iokUDKZXihZ4mFN+3TgtWniXph6erDR8+W4eSlmT4adkxGVHft87jw3I7r9XdSVolU/uFO24rFhZmP7vdwGcVT4fd6OFNhx2xn1ioWiM0wSslFAFWywLlk5IgLcXYJhZgS0qhRi6kt5+Wenj5aZ9mLSykvvJA9tclJlkGwWSFLgCg5r6gu0GuQN9KOrSAAnpKsCYA5qQBTubqEJcbrz+8Ci1YyLFiVLFaBjQVpTCF6W0ceznOTjJZEjIqI7TZdoSGaNwWPunwMpLAZaOG/aaBKmcDk38etjLVdtB2O5akMAKgV3C2LYQSsGW3bJyJEyOvdIS9VdqjcqCPV64+8WSEbiNRzsGUJVIgvMCxubBflI5Y7bO0p2mVfIOaSZwIiVgKCDDp8FZeFsd+E+ToQMPGW1Y6TThN3KI9OJBk6NpoIO0UPXq7CpaC+4U9sWryKI86isMY1G10rAhKlovce2fdQPk2OG3M7uTzw7sXQ7G0h1fXIIGWExEnOGmQYxLleqDLitAKKuIdWEBp9428DTE8Z4EUKU3fF1QhJaazriQIuaGbAkEkkLiqWHQQVMAQXMPpuiyBwKkwGu1ehkHlvuYZDKup4Tlu9VoOLcyddGgMjA96aX0Fgjqxrjq2nDazGRYF3ShR+90kiAuJxPdaAxmTKAoWx6jT7WCGOCZ3dkFryF1j9ufYjYO3itI9Ve7267HQW4+7yUvnskdxogCUBgPqENBjC0OZYFPPtmg2Qw9HLrZjPvynzDVI35SHXKTm6GX7ZUkYVWyhw/LnuKXLnb5RqgITASkoFvgePLcgv5aXQqnbr++GWqkUGq5J1Li4quGXCIEFX70RhY+hpiKc4lQ4whzHutzo6nFZY72yo4KCkQhOMuu6dSFihqYuqGndyX0TVAZ6TWEl6MBAHMk4xlBAOC9EUnBiMyT0oRgUmHtMe8FCjfaRX4RkYOIWnSqCYxoVceB0C0zFFGs4CseulLS3k6/Sep2hxPolnaVCrz2SXx8kvdgxjHoI16B7BweL8itf5xdiqC+TX8K2pVux1fz68ouXdU3L3iWj8O5ZNB9KYet82g0+C2x4suOjtNPRxcJvbZ2y16zMWD+UKo5FLxVANCrdHcciNojVKJQU8cxv/oPu0UKvqZVOUesNMa4OnPrbFAVe4C18X9wwiSKrOk3xp+F//gFeQgE+WBoAAA=="

def load_embedded_history():
    """פורק נתונים היסטוריים מוטמעים"""
    data = gzip.decompress(base64.b64decode(HISTORY_B64))
    rows = json.loads(data.decode())
    return rows   # list of [A, B, C, D]

# ════════════════════════════════════════════════════════════════════
# קבועים
# ════════════════════════════════════════════════════════════════════
CARDS    = ['7','8','9','10','J','Q','K','A']
CARD2IDX = {c:i for i,c in enumerate(CARDS)}
NCARDS   = len(CARDS)
COLS     = ['A','B','C','D']
UNIFORM  = np.ones(NCARDS)/NCARDS
TRAIN_WIN  = 60
POOL_DEPTH = 3

PAIS_URL = "https://www.pais.co.il/chance/lastresults.aspx"

DEFAULT_PARAMS = {
    'regularize':0.10, 'pool_boost':2.0, 'heat_bonus':1.10,
    'gamma':0.60,
    'w_markov1':1.0, 'w_markov2':0.5,
    'w_col_frequency':0.30, 'w_ewm_freq':0.50,
    'w_pool_flow':1.50, 'w_cross_col':0.50,
    'w_overdue':0.30, 'w_hot_cold':0.30,
    'anti_last_penalty':0.5,
    'conf_high':2.5, 'conf_med':1.8, 'conf_margin':0.04,
    'w_pos_affinity':1.5,
    'w_cpt': 0.0,   # CPT מכובה בענן (תלות חיצונית)
}

# ════════════════════════════════════════════════════════════════════
# שליפה ממפעל הפיס
# ════════════════════════════════════════════════════════════════════
_cache = {'df': None, 'web': [], 'time': 0}
CACHE_TTL = 300

def fetch_web():
    """שולף ממפעל הפיס — מחזיר רשימה ריקה אם לא נגיש (geo-block)"""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (iPhone; CPU iPhone OS 17_0) AppleWebKit/605.1.15 Mobile/15E148'}
        r = requests.get(PAIS_URL, headers=headers, timeout=10)
        r.encoding = 'utf-8'
        root = ET.fromstring(r.text)
        draws = []
        for ch in root.iter('chance'):
            txt = (ch.text or '').strip()
            p = [x.strip() for x in txt.split(',')]
            if len(p) >= 6:
                draws.append({'date':p[0],'id':p[1].strip(),
                              'A':p[2].strip().upper(),'B':p[3].strip().upper(),
                              'C':p[4].strip().upper(),'D':p[5].strip().upper()})
        return draws
    except Exception:
        # אתר מפעל הפיס לא נגיש (geo-block מחו"ל) — נמשיך עם נתונים מוטמעים
        return []

def get_df():
    now = datetime.now().timestamp()
    if _cache['df'] is not None and now - _cache['time'] < CACHE_TTL:
        return _cache['df'], _cache['web']

    # נתונים היסטוריים
    hist = load_embedded_history()
    hist_ids = set()

    # שולף חדשות מהאתר
    web = fetch_web()
    _cache['web'] = web

    # ממזג: חדשות מלפנים
    all_rows = []
    for d in web:
        all_rows.append({'date':d['date'],'id':d['id'],
                         'A':d['A'],'B':d['B'],'C':d['C'],'D':d['D']})
        hist_ids.add(d['id'].strip())

    for row in hist:
        all_rows.append({'date':'','id':'','A':row[0],'B':row[1],'C':row[2],'D':row[3]})

    df = pd.DataFrame(all_rows[:300])
    for col in COLS:
        df[col] = df[col].astype(str).str.strip()

    _cache['df']  = df
    _cache['time'] = now
    return df, web

# ════════════════════════════════════════════════════════════════════
# אלגוריתמי ניבוי
# ════════════════════════════════════════════════════════════════════
def enc(df, col):
    return np.array([CARD2IDX.get(str(v).strip(),0) for v in df[col].values[::-1]])

def mk1(df_tr, col, last):
    vals=enc(df_tr,col)
    if len(vals)<2: return UNIFORM.copy()
    cnt=np.zeros((NCARDS,NCARDS))+1.0
    for j in range(len(vals)-1): cnt[vals[j]][vals[j+1]]+=1
    tr=cnt/cnt.sum(axis=1,keepdims=True)
    return tr[CARD2IDX.get(str(last).strip(),vals[-1])]

def mk2(df_tr, col, last2, last1):
    vals=enc(df_tr,col)
    if len(vals)<3: return UNIFORM.copy()
    cnt=np.zeros((NCARDS,NCARDS,NCARDS))+0.5
    for j in range(len(vals)-2): cnt[vals[j]][vals[j+1]][vals[j+2]]+=1
    s2=CARD2IDX.get(str(last2).strip(),0)
    s1=CARD2IDX.get(str(last1).strip(),0)
    row=cnt[s2][s1]; return row/row.sum()

def freq_fn(df_tr, col):
    vals=[CARD2IDX.get(str(v).strip(),0) for v in df_tr[col].values]
    f=np.ones(NCARDS)*0.5
    for v in vals: f[v]+=1
    return f/f.sum()

def ewm_fn(df_tr, col):
    vals=enc(df_tr,col)
    if len(vals)<2: return UNIFORM.copy()
    f=np.ones(NCARDS)*0.1
    for i,v in enumerate(reversed(vals)): f[v]+=0.90**i
    return f/f.sum()

def flow_fn(col, src):
    f=np.ones(NCARDS)*0.1; ci=COLS.index(col)
    for i,draw in enumerate(src):
        w=3.0 if i==0 else (2.0 if i==1 else 1.0)
        for pci,card in enumerate(draw):
            cid=CARD2IDX.get(str(card).strip(),-1)
            if cid<0: continue
            if pci==ci: f[cid]+=2.5*w
            elif abs(pci-ci)==1: f[cid]+=1.2*w
            else: f[cid]+=0.5*w
    return f/f.sum()

def cross_col_fn(df_tr, col, src):
    if not src: return UNIFORM.copy()
    last_draw=src[0]; ci_target=COLS.index(col)
    col_arr=np.array([CARD2IDX.get(str(v).strip(),0) for v in df_tr[col].values])
    f=np.ones(NCARDS)*0.1
    for other_ci,other_col in enumerate(COLS):
        if other_col==col: continue
        other_id=CARD2IDX.get(str(last_draw[other_ci]).strip(),-1)
        if other_id<0: continue
        oth_arr=np.array([CARD2IDX.get(str(v).strip(),0) for v in df_tr[other_col].values])
        mask=(oth_arr==other_id)
        cnt=np.bincount(col_arr[mask],minlength=NCARDS).astype(float)+0.3
        weight=1.5 if abs(other_ci-ci_target)==1 else 0.7
        f+=weight*(cnt/cnt.sum())
    return f/f.sum()

def overdue_fn(df_tr, col):
    vals=[str(df_tr.iloc[i][col]).strip() for i in range(len(df_tr))]
    last_seen={card:len(vals)+10 for card in CARDS}
    for i,card in enumerate(vals):
        if card in last_seen and last_seen[card]==len(vals)+10:
            last_seen[card]=i
    f=np.array([float(last_seen.get(card,len(vals))) for card in CARDS])+1.0
    return f/f.sum()

def hot_cold_fn(df_tr, col, window=20):
    recent=[str(df_tr.iloc[i][col]).strip() for i in range(min(window,len(df_tr)))]
    expected=1.0/NCARDS; f=np.ones(NCARDS)*0.5
    for ci,card in enumerate(CARDS):
        rf=recent.count(card)/max(len(recent),1)
        f[ci]=0.5+2.0*max(0,expected-rf)
    return f/f.sum()

def build_position_affinity(df_tr):
    aff={}
    for ci,col in enumerate(COLS):
        counts=np.ones(NCARDS)*0.5
        for i in range(len(df_tr)):
            idx=CARD2IDX.get(str(df_tr.iloc[i][col]).strip(),-1)
            if idx>=0: counts[idx]+=1
        aff[col]=counts/counts.sum()
    return aff

def build_position_transition(df_tr, src):
    trans={card:np.ones(4)*0.5 for card in CARDS}
    for i in range(len(df_tr)-1):
        for ci,col in enumerate(COLS):
            card=str(df_tr.iloc[i][col]).strip()
            if card not in CARD2IDX: continue
            if i>0:
                prev=df_tr.iloc[i-1]
                for cj,col2 in enumerate(COLS):
                    if str(prev[col2]).strip()==card: trans[card][cj]+=1
    for card in CARDS:
        s=trans[card].sum()
        if s>0: trans[card]/=s
    return trans

def build_pair_matrix(df_tr):
    pair_mat={}
    for ci in range(3):
        col1,col2=COLS[ci],COLS[ci+1]
        counts=np.ones((NCARDS,NCARDS))*0.3
        for i in range(len(df_tr)):
            c1=CARD2IDX.get(str(df_tr.iloc[i][col1]).strip(),-1)
            c2=CARD2IDX.get(str(df_tr.iloc[i][col2]).strip(),-1)
            if c1>=0 and c2>=0: counts[c1][c2]+=1
        pair_mat[(ci,ci+1)]=counts/counts.sum()
    return pair_mat

def build_pool(df, target, depth, gamma):
    pool,src,ccb=set(),[],{col:{} for col in COLS}
    for off in range(1,depth+1):
        idx=target+off
        if idx>=len(df): break
        draw=tuple(str(df.iloc[idx][c]).strip() for c in COLS)
        src.append(draw); pool.update(draw)
        w=gamma**(off-1)
        for ci,col in enumerate(COLS):
            ccb[col][draw[ci]]=ccb[col].get(draw[ci],0.0)+w
    return pool,src,ccb

def run_ensemble(df_tr, pool, src, ccb, p):
    reg=p['regularize']; pb=p['pool_boost']; hb=p['heat_bonus']
    alp=p.get('anti_last_penalty',0.6)
    wm1=p['w_markov1']; wm2=p.get('w_markov2',0.5)
    wfr=p['w_col_frequency']; wew=p['w_ewm_freq']
    wpf=p['w_pool_flow']; wcr=p.get('w_cross_col',0.5)
    wov=p.get('w_overdue',0.3); whc=p.get('w_hot_cold',0.3)
    tot=wm1+wm2+wfr+wew+wpf+wcr+wov+whc

    last_draw =src[0] if src else []
    last2_draw=src[1] if len(src)>1 else last_draw
    col_probs={}

    for col in COLS:
        ci=COLS.index(col)
        last1=last_draw[ci]  if last_draw  else '7'
        last2=last2_draw[ci] if last2_draw else '7'

        p_m1=mk1(df_tr,col,last1)
        p_m2=mk2(df_tr,col,last2,last1)
        p_fr=freq_fn(df_tr,col)
        p_ew=ewm_fn(df_tr,col)
        p_fl=flow_fn(col,src)
        p_cr=cross_col_fn(df_tr,col,src)
        p_ov=overdue_fn(df_tr,col) if wov>0 else UNIFORM
        p_hc=hot_cold_fn(df_tr,col) if whc>0 else UNIFORM

        comb=(wm1*p_m1+wm2*p_m2+wfr*p_fr+wew*p_ew+
              wpf*p_fl+wcr*p_cr+wov*p_ov+whc*p_hc)/tot
        comb=comb*(1-reg)+UNIFORM*reg

        cb=ccb.get(col,{})
        if cb:
            mb=max(cb.values())
            for k,card in enumerate(CARDS):
                if card in cb:
                    comb[k]*=(1+(pb-1)*(cb[card]/max(mb,1e-9)))
                    if sum(1 for d in src if d[ci]==card)>=2:
                        comb[k]*=hb

        for k,card in enumerate(CARDS):
            comb[k]*=(0.1 if card not in pool else 1.2)

        if last_draw:
            lid=CARD2IDX.get(str(last_draw[ci]).strip(),-1)
            if lid>=0: comb[lid]*=alp

        comb/=comb.sum()
        col_probs[col]=comb
    return col_probs

def col_info(col_probs):
    info={}
    for col in COLS:
        pr=col_probs[col]
        ri=np.argsort(pr)[::-1]
        tp,sp=float(pr[ri[0]]),float(pr[ri[1]])
        info[col]={'card':CARDS[ri[0]],'prob':tp,
                   'ratio':tp/max(sp,1e-10),'margin':tp-(1/NCARDS),
                   'ranking':[CARDS[i] for i in ri],
                   'probs':[float(pr[i]) for i in ri]}
    return info

def linear_sum_assignment(cost_matrix):
    """Hungarian Algorithm — pure Python, no scipy needed (works for 4x4)"""
    from itertools import permutations
    n = len(cost_matrix)
    best_cost = float('inf')
    best_cols = list(range(n))
    for perm in permutations(range(n)):
        cost = sum(cost_matrix[i][perm[i]] for i in range(n))
        if cost < best_cost:
            best_cost = cost
            best_cols = list(perm)
    return list(range(n)), best_cols

def s_permopt(col_probs, src, df_tr, w_pos=1.5):
    """★ Hungarian Algorithm — pure Python implementation"""

    pos_aff  =build_position_affinity(df_tr)
    pos_trans=build_position_transition(df_tr,src)
    pair_mat =build_pair_matrix(df_tr)

    w_ens=1.0; w_aff=w_pos; w_trans=w_pos*0.8; w_recency=w_pos*0.6

    score_mat=np.zeros((NCARDS,4))
    for ci,col in enumerate(COLS):
        for k in range(NCARDS):
            card=CARDS[k]
            score_mat[k][ci]+=w_ens*col_probs[col][k]
            score_mat[k][ci]+=w_aff*pos_aff[col][k]
            if src:
                last_draw=src[0]
                for prev_ci in range(4):
                    if str(last_draw[prev_ci]).strip()==card:
                        score_mat[k][ci]+=w_trans*pos_trans.get(card,np.ones(4)*0.25)[ci]
                        break
            recent_n=min(30,len(df_tr))
            decay=sum(0.9**ri for ri in range(recent_n)
                      if str(df_tr.iloc[ri][col]).strip()==card)
            score_mat[k][ci]+=w_recency*decay

    card_total=score_mat.sum(axis=1)
    top_k=min(6,NCARDS)
    top_idxs=np.argsort(card_total)[-top_k:]
    sub_mat=score_mat[top_idxs].copy()

    for ci in range(3):
        key=(ci,ci+1)
        if key not in pair_mat: continue
        for ri,kidx in enumerate(top_idxs):
            for rj,kjdx in enumerate(top_idxs):
                if ri==rj: continue
                bonus=pair_mat[key][kidx][kjdx]*w_pos*0.3
                sub_mat[ri][ci]+=bonus*0.5
                sub_mat[rj][ci+1]+=bonus*0.5

    best_score=-999; best_result=None
    for chosen in combinations(range(len(top_idxs)),4):
        sub4=sub_mat[list(chosen)]
        row_ind,col_ind=linear_sum_assignment(-sub4)
        total=sum(sub4[r][c] for r,c in zip(row_ind,col_ind))
        if total>best_score:
            best_score=total
            best_result={COLS[c]:CARDS[top_idxs[chosen[r]]] for r,c in zip(row_ind,col_ind)}

    return best_result or {col:CARDS[np.argmax(col_probs[col])] for col in COLS}

def s_maxprob(info,_):
    return {col:info[col]['card'] for col in COLS}

def s_antirepeat(info,src):
    last=src[0] if src else []
    res={}
    for col in COLS:
        lip=last[COLS.index(col)] if last else None
        for card in info[col]['ranking']:
            if card!=lip: res[col]=card; break
        else: res[col]=info[col]['card']
    return res

def s_freshpos(info,src):
    seen={col:{d[ci] for d in src} for ci,col in enumerate(COLS)}
    res={}
    for col in COLS:
        for card in info[col]['ranking']:
            if card not in seen[col]: res[col]=card; break
        else: res[col]=info[col]['ranking'][-1]
    return res

def s_consensus(info,src):
    v1,v2,v3=s_maxprob(info,src),s_antirepeat(info,src),s_freshpos(info,src)
    res={}
    for col in COLS:
        votes={}
        for card in [v1[col],v2[col],v3[col]]:
            votes[card]=votes.get(card,0)+1
        res[col]=max(votes,key=lambda c:(votes[c],
                     info[col]['ranking'].index(c) if c in info[col]['ranking'] else 99))
    return res

def build_chance2_trio(info,src):
    by_conf=sorted(COLS,key=lambda c:info[c]['ratio'],reverse=True)
    last=src[0] if src else []
    def anti(col):
        lip=last[COLS.index(col)] if last else None
        for card in info[col]['ranking']:
            if card!=lip: return card
        return info[col]['card']
    alpha={by_conf[0]:info[by_conf[0]]['card'],by_conf[1]:info[by_conf[1]]['card']}
    beta ={by_conf[0]:anti(by_conf[0]),by_conf[1]:anti(by_conf[1])}
    gamma={by_conf[0]:info[by_conf[0]]['card'],by_conf[2]:info[by_conf[2]]['card']}
    return alpha,beta,gamma

def build_partials(info,p):
    by_conf=sorted(COLS,key=lambda c:info[c]['ratio'],reverse=True)
    hi=[c for c in by_conf if info[c]['ratio']>=p['conf_high'] and info[c]['margin']>=p['conf_margin']]
    me=[c for c in by_conf if info[c]['ratio']>=p['conf_med']  and info[c]['margin']>=p['conf_margin']]
    c3={c:info[c]['card'] for c in me[:3]} if len(me)>=3 else None
    c1={c:info[c]['card'] for c in hi[:1]} if len(hi)>=1 else None
    return c3,c1

# ════════════════════════════════════════════════════════════════════
# API
# ════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return jsonify({'status':'ok','name':'Chance Cloud API v1.0'})

@app.route('/api/status')
def status():
    return jsonify({'status':'ok','version':'cloud-1.0'})

@app.route('/api/predict')
def predict():
    try:
        df, web = get_df()
        p = DEFAULT_PARAMS.copy()

        pool,src,ccb=build_pool(df,-1,POOL_DEPTH,p['gamma'])
        df_tr=df.iloc[POOL_DEPTH:POOL_DEPTH+TRAIN_WIN]
        cp=run_ensemble(df_tr,pool,src,ccb,p)
        ci_=col_info(cp)

        v0=s_permopt(cp,src,df_tr,p['w_pos_affinity'])
        v1=s_maxprob(ci_,src)
        v2=s_antirepeat(ci_,src)
        v3=s_freshpos(ci_,src)
        v4=s_consensus(ci_,src)
        c2a,c2b,c2g=build_chance2_trio(ci_,src)
        c3,c1=build_partials(ci_,p)

        probs={}
        for col in COLS:
            probs[col]={'ranking':ci_[col]['ranking'][:5],
                        'probs':[round(float(ci_[col]['probs'][k]),3) for k in range(5)],
                        'ratio':round(float(ci_[col]['ratio']),2),
                        'top':ci_[col]['card']}

        last_draw={col:str(df.iloc[0][col]).strip() for col in COLS}
        lid=web[0]['id']   if web else ''
        ldt=web[0]['date'] if web else ''

        pool_draws=[{col:str(d[ci]).strip() for ci,col in enumerate(COLS)} for d in src[:3]]

        return jsonify({
            'ok':True,
            'last_draw':last_draw,'last_draw_id':lid,'last_draw_date':ldt,
            'predictions':{'PermOpt':v0,'MaxProb':v1,'AntiRep':v2,'FreshPos':v3,'Consensus':v4},
            'chance2':{'alpha':c2a or{},'beta':c2b or{},'gamma':c2g or{}},
            'chance3':c3 or{},'chance1':c1 or{},
            'probabilities':probs,'pool':pool_draws,
            'backtest':{},'total_draws':len(df),
            'updated_at':datetime.now().isoformat(),
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'ok':False,'error':str(e)}),500

@app.route('/api/history')
def history():
    try:
        df,web=get_df()
        draws=[]
        for i in range(min(30,len(df))):
            r=df.iloc[i]
            draws.append({'date':str(r.get('date','')).strip(),'id':str(r.get('id','')).strip(),
                          'A':str(r['A']).strip(),'B':str(r['B']).strip(),
                          'C':str(r['C']).strip(),'D':str(r['D']).strip()})
        return jsonify({'ok':True,'draws':draws})
    except Exception as e:
        return jsonify({'ok':False,'error':str(e)}),500

@app.route('/api/refresh_cache', methods=['POST'])
def refresh_cache():
    _cache['df']=None; _cache['time']=0
    return jsonify({'ok':True})

if __name__=='__main__':
    port=int(os.environ.get('PORT',5000))
    app.run(host='0.0.0.0',port=port,debug=False)
