"""Streamlit dashboard: Adira Finance Workforce Productivity (internal PA Jan-Sep 2026+peer benchmark 2021-2025)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title='Adira Finance Productivity Dashboard', page_icon='📊', layout='wide')

#Palette
NAVY, BLUE, SKY, PINK, LPINK, AMBER, GREY, SLATE = '#1F3A5F', '#3D85C6', '#9CC3E6', '#D63384', '#F2A5C8', '#E9A23B', '#8D99AE', '#5C677D'
CO_COLORS = {'Adira Finance': NAVY, 'FIF': PINK, 'BFI Finance': SKY, 'BAF': AMBER, 'BCA Finance': '#7B5EA7',
             'Mandiri Utama Finance': '#B5651D', 'Mandiri Tunas Finance': GREY, 'Summit Oto Finance': SLATE}
PA_COLORS = [PINK, LPINK, '#D9DEE7', SKY, BLUE, NAVY] #PA 1 (low) ... 6 (high)
HEAT = [[0, LPINK], [0.5, '#F4F6FA'], [1, NAVY]]

#compatibility
import inspect
def _has_width_api(fn):
    p = inspect.signature(fn).parameters.get('width')
    return p is not None and isinstance(p.default, str) #new API: width defaults to 'stretch' (a string)
_PLOT_NEW, _TABLE_NEW = _has_width_api(st.plotly_chart), _has_width_api(st.dataframe)

def show_plot(fig):
    if _PLOT_NEW:
        st.plotly_chart(fig, width='stretch')
    else:
        st.plotly_chart(fig, use_container_width=True)

def show_table(df, **kw):
    if _TABLE_NEW:
        st.dataframe(df, width='stretch', **kw)
    else:
        st.dataframe(df, use_container_width=True, **kw)

#PEERS: load, clean, metrics (same rules as notebook section 9)
COMPANY_MAP = {'ADIRA': 'Adira Finance', 'FIF': 'FIF', 'BCA FINANCE': 'BCA Finance', 'BFI': 'BFI Finance', 'BAF': 'BAF',
               'Mandiri Utama Finance': 'Mandiri Utama Finance', 'Mandiri Tunas Finance': 'Mandiri Tunas Finance',
               'Summit Oto Finance': 'Summit Oto Finance'}

ISSUES = pd.DataFrame([
 ('BCA Finance', 'NPAT, AF, AR', 'Updated figures are aligned with the official financial statements','Included as reported in the updated peer data'),
 ('FIF', 'NPAT, AF, UF', 'NPAT, AF and UF showed strong growth during 2021-2025', 'Included as reported'),
 ('BFI Finance', 'NPAT, AF, UF', 'NPAT and AF increased, while UF remained relatively stable', 'Included as reported'),
 ('Mandiri Tunas Finance', 'AF 2025', 'AF falls 45% (35.1 to 19.3 T) while headcount is stable; probably a definition change', 'Excluded (2025)'),
 ('Mandiri Tunas Finance', 'Headcount, NPAT, cost, AR', 'Headcount 2021-2022, manpower cost 2024-2025, NPAT 2025 and AR 2023-2025 are blank', 'Left as n/a'),
 ('Adira Finance', 'Headcount/NPAT/cost', '2025 headcount includes Mandala Finance (merger); 2024 NPAT (1.4 T) looks like the original profit while 2024 manpower cost (2.9 T) looks restated', 'Used as is; 2025 headcount growth is partly inorganic'),
 ('BCA Finance', 'Headcount', 'Merger with BCA Multi Finance (1 Sep 2024): headcount +44% (3,955 to 5,677)', 'Used as is; not organic growth'),
 ('All', 'AR', 'AR definitions differ across companies (on-balance, managed, managed assets)', 'AR per employee is indicative only'),
 ('All', 'Precision', 'Values are rounded to 1-2 decimals of Rp trillion (about +/-0.05 T): per-employee ratios can be off by a few percent', 'Noted; not corrected'),
 ('All', 'Revenue', 'Revenue is not in the file, so manpower cost/revenue cannot be computed', 'Replaced by NPAT/manpower cost and manpower cost/AF'),
 ('BAF, BCA Finance, MUF', 'Headcount', 'Small gaps vs financial statements: BAF 2024 (3,686 vs 3,646), BCA Finance 2025 (4,758 vs 4,751), MUF 2021 (6,331 vs 6,330)', 'Left as is'),
], columns=['Company', 'Metric', 'Finding', 'Treatment'])

EXCLUDE = {}

def load_peers(path):
    """Read Peers_Adira_21-25.xlsx -> (clean data, source table). Flagged cells are set to NaN per EXCLUDE."""
    raw = pd.read_excel(path)
    src = raw[['Source', raw.columns[-1]]].dropna(how='all')
    src.columns = ['Perusahaan', 'URL']
    src['URL'] = src['URL'].astype(str).str.replace('?utm_source=chatgpt.com', '', regex=False)
    src['Perusahaan'] = src['Perusahaan'].map(lambda x: COMPANY_MAP.get(str(x).strip().upper(), COMPANY_MAP.get(str(x).strip(), x)))
    df = raw.rename(columns={'Perusahaan': 'Company', 'Tahun': 'Year', 'Jumlah Karyawan': 'MP', 'Manpower Cost (Rp T)': 'Cost',
                             'NPAT (Rp T)': 'NPAT', 'AF (Rp T)': 'AF', 'UF (rb unit)': 'UF', 'AR (Rp T)': 'AR'})
    df = df[['Company', 'Year', 'MP', 'Cost', 'NPAT', 'AF', 'UF', 'AR']].dropna(subset=['Company', 'Year']).copy()
    df['Company'] = df['Company'].map(lambda x: COMPANY_MAP.get(str(x).strip().upper(), COMPANY_MAP.get(str(x).strip(), x)))
    df['Year'] = df['Year'].astype(int)
    for (co, col), yrs in EXCLUDE.items():
        m = (df.Company == co) & (df.Year.isin(yrs) if yrs else True)
        df.loc[m, col] = np.nan
    return df.sort_values(['Company', 'Year']).reset_index(drop=True), src

def add_metrics(df):
    """Productivity ratios. Rp T x 1e6/headcount = Rp million per employee."""
    d = df.sort_values(['Company', 'Year']).copy()
    g = d.groupby('Company')
    prev = g['MP'].shift(1)
    d['MP_avg'] = np.where(prev.notna() & d.MP.notna(), (prev+d.MP)/2, d.MP) #first year = year-end headcount
    d['NPAT_per_MP'] = d.NPAT*1e6/d.MP_avg
    d['AF_per_MP'] = d.AF*1e6/d.MP_avg
    d['Cost_per_MP'] = d.Cost*1e6/d.MP_avg
    d['AR_per_MP'] = d.AR*1e6/d.MP_avg
    d['NPAT_per_Cost'] = d.NPAT/d.Cost #NPAT per Rp of manpower cost (x)
    d['Cost_to_AF_pct'] = d.Cost/d.AF*100 #manpower cost per Rp of new financing (%)
    for c in ['MP', 'NPAT', 'AF', 'Cost']:
        p = g[c].shift(1)
        d[c+'_gr'] = np.where((p > 0) & (d[c] > 0), d[c]/p-1, np.nan)*100
    d['Gap_NPAT_vs_MP'] = d.NPAT_gr-d.MP_gr #pp; positive = productivity improving
    for c in ['MP', 'NPAT', 'AF']:
        base = g[c].transform('first')
        d[c+'_idx'] = np.where(base > 0, d[c]/base*100, np.nan)
    return d

def cagr(df, col, y0, y1):
    a = df[df.Year == y0].set_index('Company')[col]; b = df[df.Year == y1].set_index('Company')[col]
    out = ((b/a) ** (1/(y1-y0))-1)*100
    return out.where((a > 0) & (b > 0))

#INTERNAL (PA)
PA_COLS = [f'pa{i}' for i in range(7)]
DIM_LABEL = {'month': 'Month', 'region': 'Region', 'function': 'Function', 'level': 'Level', 'age_grp': 'Age group',
             'tenure_grp': 'Tenure', 'contract': 'Contract'}

@st.cache_data
def load_cube(path):
    j = json.loads(Path(path).read_text(encoding='utf-8'))
    dims = j['dims']; cols = list(dims)+PA_COLS
    df = pd.DataFrame(j['rows'], columns=cols)
    for d, vals in dims.items(): df[d] = df[d].map(dict(enumerate(vals)))
    return df, dims, j['source']

def summarize(df, by):
    g = df.groupby(by, observed=True)[PA_COLS].sum()
    hc = g.sum(axis=1); asd = hc-g['pa0']
    avg = sum(i*g[f'pa{i}'] for i in range(1, 7))/asd
    out = pd.DataFrame({'Headcount': hc, 'Assessed': asd, 'Coverage %': asd/hc*100, 'Avg PA': avg,
                        'Low % (PA 1-2)': (g.pa1+g.pa2)/asd*100, 'High % (PA 5-6)': (g.pa5+g.pa6)/asd*100})
    return out.reset_index()

def kpis(df):
    return summarize(df.assign(_=1), '_').iloc[0]

#SIDEBAR
st.sidebar.title('Filters')
cube_path = BASE/'dashboard_data.json'
if cube_path.exists():
    cube, dims, cube_src = load_cube(cube_path)
else:
    up = st.sidebar.file_uploader('Upload dashboard_data.json', type='json')
    if up is None: st.warning('dashboard_data.json not found. Run the notebook (section 10) or upload the file.'); st.stop()
    (BASE/'dashboard_data.json').write_bytes(up.getvalue()); cube, dims, cube_src = load_cube(BASE/'dashboard_data.json')

st.sidebar.subheader('Internal (frontliner PA)')
sel = {}
for d in ['month', 'region', 'function', 'level', 'age_grp', 'tenure_grp', 'contract']:
    opts = [o for o in dims[d] if o != 'Unknown']+(['Unknown'] if 'Unknown' in dims[d] else [])
    sel[d] = st.sidebar.multiselect(DIM_LABEL[d], opts, default=opts, key=f'f_{d}')
fc = cube.copy()
for d, v in sel.items(): fc = fc[fc[d].isin(v)]

st.sidebar.subheader('Peers (2021-2025)')
peers_path = BASE/'Peers_Adira_21-25.xlsx'
if not peers_path.exists():
    upp = st.sidebar.file_uploader('Upload Peers_Adira_21-25.xlsx', type='xlsx')
    if upp is None: st.warning('Peers_Adira_21-25.xlsx not found. Put it in the same folder or upload it.'); st.stop()
    peers_path = upp
peers_raw, peers_src = load_peers(peers_path)
peers = add_metrics(peers_raw)
all_co = list(peers.Company.unique())
co_sel = st.sidebar.multiselect('Companies', all_co, default=all_co)
yr0, yr1 = st.sidebar.slider('Year range', 2021, 2025, (2021, 2025))
if 'Adira Finance' not in co_sel: co_sel = ['Adira Finance']+co_sel
pf = peers[peers.Company.isin(co_sel) & peers.Year.between(yr0, yr1)]

#HEADER
st.title('Adira Productivity & Peer Benchmarking Dashboard')
st.caption('Internal: Performance Appraisal (PA 1-6) of Sales and Collection frontliners, Jan-Sep 2026. '
           'External: Adira vs 7 multifinance peers (2021-2025).')
tab1, tab2, tab3, tab4 = st.tabs(['Executive Summary', 'Internal Productivity', 'Peer Benchmark', 'Data and Methodology'])

#TAB 1
with tab1:
    st.subheader('Internal (by sidebar filters)')
    if fc.empty: st.info('No data for this filter combination.')
    else:
        months = sorted(fc.month.unique()); last_m = months[-1]
        k_last = kpis(fc[fc.month == last_m]); k_all = kpis(fc)
        k_prev = kpis(fc[fc.month == months[-2]]) if len(months) > 1 else None
        dlt = (lambda a, b, f='{:+.2f}': f.format(a-b) if k_prev is not None else None)
        c = st.columns(5)
        c[0].metric(f'Headcount, {last_m}', f"{int(k_last['Headcount']):,}", dlt(k_last['Headcount'], k_prev['Headcount'] if k_prev is not None else 0, '{:+,.0f}') if k_prev is not None else None, delta_color='off')
        c[1].metric('PA coverage', f"{k_last['Coverage %']:.1f}%")
        c[2].metric(f'Average PA, {last_m}', f"{k_last['Avg PA']:.2f}", dlt(k_last['Avg PA'], k_prev['Avg PA']) if k_prev is not None else None)
        c[3].metric(f'Low PA (1-2), {last_m}', f"{k_last['Low % (PA 1-2)']:.1f}%", dlt(k_last['Low % (PA 1-2)'], k_prev['Low % (PA 1-2)'], '{:+.1f} pp') if k_prev is not None else None, delta_color='inverse')
        c[4].metric(f'High PA (5-6), {last_m}', f"{k_last['High % (PA 5-6)']:.1f}%", dlt(k_last['High % (PA 5-6)'], k_prev['High % (PA 5-6)'], '{:+.1f} pp') if k_prev is not None else None)
        st.caption(f'Changes are versus the previous month in the selection. Whole selection, all months: average PA {k_all["Avg PA"]:.2f}, low PA {k_all["Low % (PA 1-2)"]:.1f}%, high PA {k_all["High % (PA 5-6)"]:.1f}%.')
    st.subheader('External: Adira’s position (all peer data, 2025 vs 2024)')
    yr = 2025; y = peers[peers.Year == yr].set_index('Company'); y0_ = peers[peers.Year == yr-1].set_index('Company')
    def rank_txt(col, high=True):
        s = y[col].dropna(); r = int(s.rank(ascending=not high)['Adira Finance']); return f'Rank {r} of {len(s)}'+('' if high else ' (1 = lowest)')
    a, a0 = y.loc['Adira Finance'], y0_.loc['Adira Finance']
    pct = lambda n, o: f'{(n/o-1)*100:+.1f}% vs {yr-1}'
    c = st.columns(4)
    c[0].metric(f'NPAT per employee {yr} (Rp mn)', f'{a.NPAT_per_MP:,.0f}', pct(a.NPAT_per_MP, a0.NPAT_per_MP)); c[0].caption(rank_txt('NPAT_per_MP'))
    c[1].metric(f'AF per employee {yr} (Rp mn)', f'{a.AF_per_MP:,.0f}', pct(a.AF_per_MP, a0.AF_per_MP)); c[1].caption(rank_txt('AF_per_MP'))
    c[2].metric(f'Manpower cost per employee {yr} (Rp mn)', f'{a.Cost_per_MP:,.0f}', pct(a.Cost_per_MP, a0.Cost_per_MP), delta_color='inverse'); c[2].caption(rank_txt('Cost_per_MP', high=False))
    c[3].metric(f'NPAT/manpower cost {yr} (x)', f'{a.NPAT_per_Cost:.2f}', pct(a.NPAT_per_Cost, a0.NPAT_per_Cost)); c[3].caption(rank_txt('NPAT_per_Cost'))
    gr = cagr(peers_raw, 'MP', 2021, 2025).get('Adira Finance', np.nan)
    gn = cagr(peers_raw, 'NPAT', 2021, 2025).get('Adira Finance', np.nan)
    peak = peers.loc[peers.Company == 'Adira Finance', 'NPAT_per_MP'].max()

    def peer_stats(col):
        vals = y[col].dropna()
        return vals.median(), vals.min(), vals.max(), len(vals)

    def peer_line(label, col, value, high=True, unit=''):
        median, low, high_val, n = peer_stats(col)
        rank = rank_txt(col, high=high)
        return (f"- **{label}:** Adira **{value:,.2f}{unit}** vs peer median "
                f"**{median:,.2f}{unit}** (range {low:,.2f}–{high_val:,.2f}{unit}); {rank.lower()}.")

    peer_insights = '\n'.join([
        peer_line('NPAT per employee', 'NPAT_per_MP', a.NPAT_per_MP, unit=' mn'),
        peer_line('AF per employee', 'AF_per_MP', a.AF_per_MP, unit=' mn'),
        peer_line('Manpower cost per employee', 'Cost_per_MP', a.Cost_per_MP, high=False, unit=' mn'),
        peer_line('NPAT / manpower cost', 'NPAT_per_Cost', a.NPAT_per_Cost, unit='x'),
    ])

    if fc.empty:
        internal_insight = 'Internal PA results are unavailable for the current filter selection.'
    else:
        months = sorted(fc.month.unique())
        latest_month = months[-1]
        latest_kpi = kpis(fc[fc.month == latest_month])
        internal_insight = (f"For **{latest_month}**, the selected population has **{latest_kpi['Headcount']:,.0f} employees**, "
                            f"**{latest_kpi['Coverage %']:.1f}% PA coverage**, and **{latest_kpi['Avg PA']:.2f} average PA**. "
                            f"Low PA (1–2) accounts for **{latest_kpi['Low % (PA 1-2)']:.1f}%**, while high PA (5–6) accounts for "
                            f"**{latest_kpi['High % (PA 5-6)']:.1f}%** of assessed employees.")
    
    growth_insight = (f"From 2021–2025, Adira's headcount CAGR was **{gr:.1f}%** and NPAT CAGR was **{gn:.1f}%**. "
                      f"NPAT per employee in 2025 is {'below' if a.NPAT_per_MP < peak else 'at'} its historical period high of **Rp{peak:,.2f} million**.") if pd.notna(gr) and pd.notna(gn) else 'Adira growth comparison is unavailable for the selected period.'

    st.markdown(f"""### Key Insights
**Internal workforce productivity**  
{internal_insight}

**External peer benchmark — 2025**  
{peer_insights}

**Growth and productivity trend**  
{growth_insight} Part of the 2025 headcount increase reflects the Mandala Finance merger, so it should not be interpreted entirely as organic hiring.

### Conclusion
Adira's 2025 position should be assessed across both business output per employee and workforce cost efficiency. The peer comparison provides context on relative performance, while differences in business models and financing portfolios mean the rankings are directional rather than a like-for-like productivity verdict. Internally, PA distribution helps identify where workforce capability and performance may need attention.

### Management Recommendations
1. **Align workforce capacity with business activity.** Review headcount allocation by region and function against AF generation, portfolio needs, and operational workload.
2. **Target performance development.** Use the PA 1–2 population and lower-performing segments to prioritize coaching, capability-building, and follow-up; track whether the low-PA share declines over time.
3. **Monitor output and cost together.** Track NPAT and AF per employee alongside manpower cost per employee and NPAT/manpower cost, rather than relying on headcount or a single productivity ratio.
4. **Separate organic and inorganic growth.** Present merger-related headcount changes separately when evaluating workforce growth and productivity trends.
""")


#TAB 2
with tab2:
    if fc.empty: st.info('No data for this filter combination.')
    else:
        mo = summarize(fc, 'month').sort_values('month')
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('**Headcount and average PA by month**')
            f1 = go.Figure()
            f1.add_bar(x=mo.month, y=mo.Headcount, name='Headcount', marker_color=SKY, yaxis='y')
            f1.add_scatter(x=mo.month, y=mo['Avg PA'], name='Average PA', mode='lines+markers', line=dict(color=NAVY, width=3), yaxis='y2')
            f1.update_layout(height=340, margin=dict(t=10, b=10), yaxis=dict(title='Headcount'), yaxis2=dict(title='Average PA', overlaying='y', side='right', range=[3.0, 4.0]), legend=dict(orientation='h', y=-.2))
            show_plot(f1)
        with c2:
            st.markdown('**PA distribution by month (% of assessed employees)**')
            g = fc.groupby('month')[PA_COLS[1:]].sum(); g = g.div(g.sum(axis=1), axis=0)*100
            f2 = px.bar(g.reset_index().melt('month', var_name='PA', value_name='%'), x='month', y='%', color='PA', color_discrete_sequence=PA_COLORS,
                        category_orders={'PA': [f'pa{i}' for i in range(1, 7)]})
            f2.for_each_trace(lambda t: t.update(name=t.name.replace('pa', 'PA ')))
            f2.update_layout(height=340, margin=dict(t=10, b=10), legend=dict(orientation='h', y=-.2))
            show_plot(f2)
        c1, c2 = st.columns(2)
        with c1:
            dim = st.selectbox('Compare segments by', ['function', 'level', 'age_grp', 'tenure_grp', 'contract'], format_func=lambda x: DIM_LABEL[x])
            sg = summarize(fc, dim); sg = sg[sg[dim] != 'Unknown']
            f3 = go.Figure()
            f3.add_bar(x=sg[dim], y=sg['Avg PA'], name='Average PA', marker_color=NAVY, yaxis='y')
            f3.add_scatter(x=sg[dim], y=sg['Low % (PA 1-2)'], name='Low PA %', mode='markers', marker=dict(color=PINK, size=13), yaxis='y2')
            f3.update_layout(height=340, margin=dict(t=10, b=10), yaxis=dict(range=[2.5, 4.2], title='Average PA'), yaxis2=dict(overlaying='y', side='right', title='% with PA 1-2', rangemode='tozero'), legend=dict(orientation='h', y=-.2))
            show_plot(f3)
        with c2:
            st.markdown('**Average PA by region**')
            rg = summarize(fc, 'region').sort_values('Avg PA')
            f4 = px.bar(rg, x='Avg PA', y='region', orientation='h', color_discrete_sequence=[BLUE], hover_data=['Headcount', 'Low % (PA 1-2)'])
            f4.update_layout(height=340, margin=dict(t=10, b=10), xaxis=dict(range=[2.8, 4.2]))
            show_plot(f4)
        st.markdown('**Average PA heatmap: region by month** (pink = lower, dark blue = higher)')
        hm = summarize(fc, ['region', 'month']).pivot(index='region', columns='month', values='Avg PA')
        hm = hm.loc[hm.mean(axis=1).sort_values().index]
        f5 = px.imshow(hm, color_continuous_scale=HEAT, zmin=3.0, zmax=4.1, text_auto='.2f', aspect='auto')
        f5.update_layout(height=380, margin=dict(t=10, b=10)); show_plot(f5)
        with st.expander('Monthly summary table'): show_table(mo.round(2), hide_index=True)
        st.caption('PA = 0 means not eligible/not assessed and is excluded from averages. PA is an ordinal scale: averages are descriptive, not proof of causation.')

#TAB 3
with tab3:
    METRICS = {'NPAT per employee (Rp mn)': 'NPAT_per_MP', 'AF per employee (Rp mn)': 'AF_per_MP', 'Manpower cost per employee (Rp mn)': 'Cost_per_MP',
               'AR per employee (Rp mn, indicative)': 'AR_per_MP', 'NPAT/manpower cost (x)': 'NPAT_per_Cost', 'Manpower cost/AF (%)': 'Cost_to_AF_pct',
               'Headcount': 'MP', 'NPAT (Rp T)': 'NPAT', 'AF (Rp T)': 'AF'}
    c1, c2 = st.columns(2)
    mname = c1.selectbox('Metric', list(METRICS)); mcol = METRICS[mname]
    ysel = c2.selectbox('Year for comparison', list(range(yr1, yr0-1, -1)))
    st.markdown(f'**Trend: {mname}**')
    f = px.line(pf, x='Year', y=mcol, color='Company', markers=True, color_discrete_map=CO_COLORS)
    for tr in f.data:
        if tr.name == 'Adira Finance': tr.line.width = 5
    f.update_layout(height=380, margin=dict(t=10, b=10), xaxis=dict(dtick=1)); show_plot(f)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'**{mname}, {ysel}**')
        by = pf[pf.Year == ysel].dropna(subset=[mcol]).sort_values(mcol)
        fb = px.bar(by, x=mcol, y='Company', orientation='h', color=by.Company.eq('Adira Finance').map({True: 'Adira', False: 'Peers'}),
                    color_discrete_map={'Adira': NAVY, 'Peers': GREY})
        fb.update_layout(height=340, margin=dict(t=10, b=10), showlegend=False); show_plot(fb)
    with c2:
        st.markdown(f'**Headcount vs business growth (CAGR {yr0}-{yr1}, % a year)**')
        if yr1 > yr0:
            cg = pd.DataFrame({'Headcount': cagr(peers_raw, 'MP', yr0, yr1), 'NPAT': cagr(peers_raw, 'NPAT', yr0, yr1), 'AF': cagr(peers_raw, 'AF', yr0, yr1)}).dropna(how='all')
            cg = cg.loc[[c for c in cg.index if c in co_sel]]; cg.index.name = 'Company'
            fg = px.bar(cg.reset_index().melt('Company', var_name='Indicator', value_name='CAGR %'), x='Company', y='CAGR %', color='Indicator', barmode='group',
                        color_discrete_map={'Headcount': GREY, 'NPAT': NAVY, 'AF': SKY})
            fg.update_layout(height=340, margin=dict(t=10,b=110,l=10,r=10), xaxis=dict(title_standoff=5), legend=dict(title_text='',orientation='h',yanchor='top',y=-0.48,xanchor='center',x=0.5)); show_plot(fg)
        else: st.info('Select a range of at least two years.')
    st.markdown('**Adira: headcount vs NPAT index (first year = 100)**')
    idx = pf[pf.Company == 'Adira Finance'].melt(id_vars=['Company', 'Year'], value_vars=['MP_idx', 'NPAT_idx'], var_name='Indicator', value_name='Index')
    idx['Indicator'] = idx['Indicator'].map({'MP_idx': 'Headcount', 'NPAT_idx': 'NPAT'})
    fi = px.line(idx, x='Year', y='Index', color='Indicator', markers=True, color_discrete_map={'Headcount': GREY, 'NPAT': NAVY})
    fi.update_layout(height=300, margin=dict(t=10, b=10), xaxis=dict(dtick=1)); show_plot(fi)
    st.markdown(f'**Benchmark table, {ysel}**')
    cols = ['Company', 'MP', 'Cost', 'NPAT', 'AF', 'UF', 'AR', 'NPAT_per_MP', 'AF_per_MP', 'Cost_per_MP', 'NPAT_per_Cost', 'Cost_to_AF_pct', 'MP_gr', 'NPAT_gr', 'Gap_NPAT_vs_MP']
    tb = pf[pf.Year == ysel][cols].rename(columns={'MP': 'Headcount', 'Cost': 'Manpower cost (Rp T)', 'NPAT': 'NPAT (Rp T)', 'AF': 'AF (Rp T)', 'UF': 'UF (k units)', 'AR': 'AR (Rp T)',
        'NPAT_per_MP': 'NPAT/employee (Rp mn)', 'AF_per_MP': 'AF/employee (Rp mn)', 'Cost_per_MP': 'Cost/employee (Rp mn)', 'NPAT_per_Cost': 'NPAT/cost (x)',
        'Cost_to_AF_pct': 'Cost/AF %', 'MP_gr': 'Headcount growth %', 'NPAT_gr': 'NPAT growth %', 'Gap_NPAT_vs_MP': 'Gap NPAT vs headcount (pp)'})
    show_table(tb.round(2), hide_index=True)
    st.caption('Average headcount = (prior year-end+current year-end)/2; 2021 uses year-end headcount. Blank = not available or excluded (see Data and methodology); nothing is estimated. Business models differ (motorcycles, cars, working capital, heavy equipment), which affects AF and profit per employee.')

#TAB 4
with tab4:
    st.subheader('Peer data quality: findings and treatment')
    show_table(ISSUES, hide_index=True)
    st.subheader('Peer sources (Source column of the file)')
    show_table(peers_src, hide_index=True, column_config={'URL': st.column_config.LinkColumn('URL')})
    st.subheader('Peer data used')
    show_table(peers_raw, hide_index=True)
    st.download_button('Download clean peer data (CSV)', peers_raw.to_csv(index=False).encode('utf-8'), 'peers_clean.csv', 'text/csv')
    st.subheader('Definitions')
    st.markdown("""
- **Headcount**: year-end employees. **Average headcount** = mean of prior and current year-end.
- **NPAT per employee** = NPAT (Rp T) x 1,000,000/average headcount, in Rp million. Same for AF, manpower cost and AR.
- **NPAT/manpower cost** = net profit per Rp of manpower cost. **Manpower cost/AF** = manpower cost per Rp of new financing.
- **Gap (pp)** = NPAT growth minus headcount growth; positive means productivity is improving. Growth is only computed when both years are positive.
- **Internal**: PA 1-6; PA 0 = not eligible, excluded from averages. Low = 1-2, Medium = 3-4, High = 5-6. Sales = Sales, Service and Distribution; Collection = Collection and Legal plus AR Management and Legal (renamed in April 2026).
- Internal data is aggregated (no names or employee IDs). Internal source: """+cube_src+'.')