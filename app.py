import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from engine import Store, DATA, ROOT, NAMES, F
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

st.set_page_config(page_title='Clustay · Analitik Hotel',page_icon='◈',layout='wide')
st.html("""<style>
.block-container{padding-top:3.4rem;max-width:1500px}
[data-testid=stSidebar]{background:linear-gradient(175deg,#14182a,#0e1120);border-right:1px solid #262c42}
[data-testid=stMetric],[data-testid=stVerticalBlockBorderWrapper]{border-radius:16px}
[data-testid=stMetric]{background:linear-gradient(130deg,#191e32,#121726);border:1px solid #292f47;padding:16px 20px}
[data-testid=stMetricLabel],.sub{color:#abb5cc}
[data-testid=stMetricValue]{font-size:1.65rem;font-weight:650}
h1,h2,h3{letter-spacing:-.035em}
.eyebrow{color:#66e1d5;font-size:11px;letter-spacing:2px;font-weight:700}
.brand{font-size:29px;font-weight:750;letter-spacing:-1px;margin-bottom:22px}
.brand span{color:#ae98ff}
.hero{padding:26px 30px;border-radius:20px;border:1px solid #3d385e;
background:radial-gradient(ellipse at 90% 120%,#214f66,transparent 52%),linear-gradient(108deg,#1b1b35,#302356);
position:relative;overflow:hidden;margin-bottom:6px}
.hero h1{padding:10px 0;font-size:clamp(26px,3vw,40px);color:white}
.hero svg{position:absolute;right:1%;top:0;height:100%;opacity:.8}
.hero .copy{position:relative;max-width:68%}
@media(max-width:850px){.hero svg{display:none}.hero .copy{max-width:100%}}
</style>""")
colors=['#a48aff','#4bd6d2','#ffb875','#ed82ae','#79aafa','#b9dd7c','#8693ae']
names=['Ringkasan','Eksplorasi data','Preprocessing',*NAMES.values(),'Perbandingan','Pengujian model']
icons=['space_dashboard','query_stats','tune','scatter_plot','account_tree','bubble_chart','compare_arrows','science']

@st.cache_resource
def load(stamp):
    return Store()

@st.cache_data
def cleaned():
    a=pd.read_csv(DATA/'hotel_cleaned.csv')
    a['bulan']=pd.to_datetime(a.arrival_date_year.astype(str)+' '+a.arrival_date_month,format='%Y %B')
    return a

def fmt(n):
    return f'{n:,}'.replace(',','.')

def metrics(items):
    for col,(title,value) in zip(st.columns(len(items)),items):
        col.metric(title,value)

def plot(fig,height=310):
    fig.update_layout(height=height,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                      margin=dict(l=10,r=15,t=12,b=10),font_color='#bfcae1',
                      legend=dict(orientation='h',y=-.19,x=.01),hoverlabel_bgcolor='#252a42')
    fig.update_xaxes(gridcolor='#242a40')
    fig.update_yaxes(gridcolor='#242a40')
    st.plotly_chart(fig,theme=None,width='stretch',config={'displaylogo':False,'scrollZoom':False})

def download(df,filename,label='Unduh CSV'):
    st.download_button(label,df.to_csv(index=False).encode('utf-8-sig'),filename,'text/csv',icon=':material/download:')

def tag(i):
    return 'Noise' if i==-1 else f'Cluster {i}'

def status(k):
    if k in db.errors:
        st.error('Model tidak dapat dimuat.')
    else:
        st.caption('Model belum tersedia')

def trends(a):
    left,right=st.columns([1.8,1])
    with left.container(border=True):
        st.subheader('Tren kedatangan')
        st.caption('Jumlah reservasi berdasarkan bulan kedatangan yang direncanakan')
        t=a.groupby(['bulan','hotel']).size().reset_index(name='Reservasi')
        fig=px.line(t,x='bulan',y='Reservasi',color='hotel',color_discrete_map={'City Hotel':colors[0],'Resort Hotel':colors[1]},markers=True)
        fig.update_traces(line_width=3,marker_size=5)
        fig.update_layout(hovermode='x unified',legend_title_text='',xaxis_title=None,yaxis_title=None)
        plot(fig)
    with right.container(border=True):
        st.subheader('Jenis hotel')
        st.caption('Komposisi reservasi')
        v=a.hotel.value_counts()
        fig=go.Figure(go.Pie(labels=v.index,values=v.values,hole=.73,sort=False,
             marker_colors=[colors[0] if h=='City Hotel' else colors[1] for h in v.index],
             textinfo='percent',textposition='inside'))
        fig.add_annotation(text=f'<b>{fmt(len(a))}</b><br>reservasi',showarrow=False,font_size=17)
        plot(fig)

def dashboard():
    st.html("""<div class="hero"><svg viewBox="0 0 320 180" fill="none">
    <defs><pattern id="win" width="16" height="16" patternUnits="userSpaceOnUse"><rect width="7" height="9" rx="1" fill="#a8d6ff" opacity=".55"/></pattern></defs>
    <circle cx="207" cy="94" r="78" stroke="#94b8ff" opacity=".4"/><circle cx="207" cy="94" r="62" fill="#ab89ff" opacity=".23"/>
    <path d="M64 180V86H134V39H218V102H279V180Z" fill="#24284b" stroke="#7dcfcf"/>
    <path d="M78 172V99H123V172M144 172V48H207V172M229 172V113H264V172" fill="url(#win)"/>
    <path d="M176 39V17M24 151L114 65L176 95L277 36" stroke="#69f3df" stroke-width="2"/>
    <g fill="#87f8e9"><circle cx="114" cy="65" r="5"/><circle cx="176" cy="95" r="5"/><circle cx="277" cy="36" r="5"/></g></svg>
    <div class="copy"><div class="eyebrow">HOTEL BOOKING DEMAND &nbsp; / &nbsp; 2015 – 2017</div>
    <h1>Pola pemesanan hotel</h1><div class="sub">Jelajahi waktu pemesanan, durasi menginap, jumlah tamu, dan tarif kamar di dua jenis hotel.</div></div></div>""")
    st.button('Uji reservasi',icon=':material/arrow_forward:',on_click=jump,args=(names[-1],),type='primary')
    a=cleaned()
    metrics([('Reservasi awal','119.390'),('Data bersih',fmt(len(a))),('Sampel model',fmt(len(db.X))),('Model aktif',f'{len(db.models)} / 3')])
    trends(a)
    st.subheader('Model segmentasi')
    for col,k in zip(st.columns(3),NAMES):
        with col.container(border=True):
            st.markdown('**'+NAMES[k]+'**')
            if k in db.models:
                info=db.models[k][2]
                st.badge(f"{info['n_clusters']} cluster · Aktif",color='green')
            else:
                status(k)
            st.button('Lihat model',key='go'+k,on_click=jump,args=(NAMES[k],),width='stretch')

def explore():
    a=cleaned()
    for c,col,title in zip(st.columns(4),['hotel','arrival_date_year','arrival_date_month','reservation_status'],['Hotel','Tahun','Bulan','Status']):
        val=c.selectbox(title,['Semua']+list(a[col].unique()))
        if val!='Semua':
            a=a[a[col]==val]
    if a.empty:
        st.info('Tidak ada reservasi untuk kombinasi ini.')
        return
    metrics([('Reservasi',fmt(len(a))),('Rerata malam',f'{a.total_nights.mean():.2f}'),('Rerata ADR',f'{a.adr.mean():.2f}'),('Pembatalan / no-show',f'{a.is_canceled.mean():.1%}')])
    trends(a)
    a1,a2=st.columns(2)
    for c,f,title in [(a1,'adr','Tarif per malam'),(a2,'total_guests','Jumlah tamu')]:
        with c.container(border=True):
            st.subheader(title)
            plot(px.histogram(a,x=f,nbins=60,color_discrete_sequence=[colors[int(f!='adr')]],labels={f:title}).update_layout(yaxis_title='Reservasi'))
    with a1.container(border=True):
        st.subheader('Durasi menginap')
        plot(px.box(a,x='hotel',y='total_nights',color='hotel',color_discrete_sequence=colors,labels={'total_nights':'Malam','hotel':'Hotel'}).update_layout(showlegend=False))
    with a2.container(border=True):
        st.subheader('Korelasi fitur')
        plot(px.imshow(a[F].corr(),zmin=-1,zmax=1,text_auto='.2f',aspect='auto',color_continuous_scale=['#7455b9','#23273e','#40cabc']))
    st.dataframe(a.drop(columns='bulan'),hide_index=True)

def preprocess():
    audit=pd.read_csv(DATA/'audit_cleaning.csv')
    metrics([('Awal','119.390'),('Unik','87.396'),('Bersih','86.633'),('Sampel','5.000')])
    tabs=st.tabs(['Pembersihan','Fitur','Sampling','Standardisasi'])
    with tabs[0]:
        st.dataframe(audit,hide_index=True,width='stretch')
        st.write('Duplikat diperiksa pada seluruh 32 kolom asli. Reservasi berbeda dengan data identik mungkin ikut terhapus. Tarif nol dipertahankan dan negara kosong diberi nilai Unknown.')
    with tabs[1]:
        st.write('**lead_time** · Jeda pemesanan hingga kedatangan dalam hari.  \n**adr** · Tarif rata-rata per malam.')
        st.code('total_nights = stays_in_weekend_nights + stays_in_week_nights\ntotal_guests = adults + children + babies')
        st.dataframe(db.sample[['booking_id']+F].head(10),hide_index=True)
    with tabs[2]:
        st.write('Sampel acak berstrata berdasarkan jenis hotel dan status akhir, dengan seed 42.')
        st.dataframe(pd.concat({k:a.groupby(['hotel','reservation_status']).size()*100/len(a) for k,a in [('Bersih (%)',cleaned()),('Sampel (%)',db.sample)]},axis=1).round(3))
    with tabs[3]:
        st.write('StandardScaler mengurangi setiap nilai dengan rata-rata lalu membaginya dengan simpangan baku. ID reservasi tidak ikut dihitung.')
        st.dataframe(pd.concat({'Asli':db.sample[F].head(),'Terskala':db.X.head()},axis=1))

def scatter(k,three=False,show_noise=True,point=None):
    y=db.models[k][1]
    fig=go.Figure()
    for i in sorted(set(y)):
        if i==-1 and not show_noise:
            continue
        a=db.coords[y==i]
        opts=dict(x=a[:,0],y=a[:,1],name=tag(i),marker=dict(size=3 if three else 5,opacity=.65,
                  color='#8b96ab' if i==-1 else colors[i%6]))
        fig.add_trace(go.Scatter3d(**opts,z=a[:,2],mode='markers') if three else go.Scattergl(**opts,mode='markers'))
    if point is not None:
        fig.add_scatter(x=[point[0]],y=[point[1]],name='Input baru',mode='markers',
                        marker=dict(symbol='star',size=19,color='#ffe165',line=dict(color='white',width=1)))
    axes=[f'PC{i+1} ({v:.1%})' for i,v in enumerate(db.pca.explained_variance_ratio_)]
    fig.update_layout(xaxis_title=axes[0],yaxis_title=axes[1],scene=dict(xaxis_title=axes[0],yaxis_title=axes[1],zaxis_title=axes[2]))
    plot(fig,435)

def profile(y):
    g=db.sample.groupby(y)
    a=g[F].mean()
    a.insert(0,'Reservasi',g.size())
    a['Batal (%)']=100*g.is_canceled.mean()
    return a.rename(index=tag).round(2)

def hierarchy(model):
    from scipy.cluster.hierarchy import dendrogram
    n = len(model.labels_)
    sizes = np.ones(2*n-1)
    for i,(left,right) in enumerate(model.children_):
        sizes[n+i] = sizes[left]+sizes[right]
    tree = np.column_stack([model.children_,model.distances_,sizes[n:]])
    cut = np.mean(model.distances_[-model.n_clusters: -model.n_clusters+2])
    data = dendrogram(tree,truncate_mode='lastp',p=12,no_plot=True,
                      color_threshold=cut,leaf_label_func=lambda i:fmt(int(sizes[i])))
    fig=go.Figure()
    for x,y,c in zip(data['icoord'],data['dcoord'],data['color_list']):
        fig.add_scatter(x=x,y=y,mode='lines',showlegend=False,
                        line=dict(color={'C1':colors[0],'C2':colors[1],'C3':colors[2]}.get(c,'#8793ab')),
                        hovertemplate='Jarak Ward %{y:.2f}<extra></extra>')
    fig.add_hline(y=cut,line_dash='dot',annotation_text='3 cluster')
    fig.update_xaxes(tickvals=list(range(5,120,10)),ticktext=data['ivl'],title='Jumlah reservasi per cabang')
    fig.update_yaxes(title='Jarak Ward')
    plot(fig,350)

FEATURE_LABELS = ['Jeda (hari)', 'Durasi (malam)', 'Jumlah tamu', 'Tarif per malam']
EXTRA = json.loads((DATA/'experiments.json').read_text(encoding='utf8'))

def parameters(k):
    model = db.models[k][0]
    if k == 'kmeans':
        return f'K = {model.n_clusters} · K-Means++ · {model.n_init} inisialisasi · Maks. {model.max_iter} iterasi'
    if k == 'agglomerative':
        return f'K = {model.n_clusters} · Ward · Jarak Euclidean'
    return f'EPS {model.eps} · Minimal {model.min_samples} titik'

def evaluation_panel(k):
    model,y,info,_,_=db.models[k]
    st.caption(parameters(k))
    metrics([('Cluster',info['n_clusters']),('Silhouette',f"{info['silhouette']:.4f}"),
             ('Davies–Bouldin',f"{info['davies_bouldin']:.4f}"),('Calinski–Harabasz',f"{info['calinski_harabasz']:.2f}")])
    if k=='dbscan':
        core=len(model.core_sample_indices_)
        st.caption(f"DBCV {info['dbcv']:.4f} · {fmt(sum(y>=0))} reservasi terkelompok · {sum(y<0)} noise ({(y<0).mean():.2%})")
        st.caption(f"{fmt(core)} titik inti · {fmt(sum(y>=0)-core)} titik tepi · Silhouette, DBI dan CHI dihitung tanpa noise.")
    elif k=='kmeans':
        st.caption(f"Inertia (WCSS) {info['inertia']:.2f}")

def centroids(info):
    st.write('**Centroid dalam satuan asli**')
    st.dataframe(pd.DataFrame(info['centroids'],columns=FEATURE_LABELS).round(2).rename(index=tag),width='stretch')

@st.cache_data
def k_distance(X):
    from sklearn.neighbors import NearestNeighbors
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        nn=NearestNeighbors(n_neighbors=5).fit(X)
        return np.sort(nn.kneighbors(X)[0][:,-1])

def diagnostic(k):
    model,_,info,_,_=db.models[k]
    if k=='agglomerative':
        st.subheader('Dendrogram Ward')
        hierarchy(model)
        st.caption('Pohon diringkas menjadi 12 cabang. Garis putus-putus memotong tiga cabang utama.')
    elif k=='kmeans':
        st.subheader('Elbow K-Means')
        fig=go.Figure(go.Scatter(x=list(range(1,11)),y=EXTRA['elbow'],mode='lines+markers',
                                  line_color=colors[1],hovertemplate='K = %{x} · WCSS %{y:.2f}<extra></extra>'))
        fig.add_vline(x=model.n_clusters,line_dash='dot',line_color=colors[2],annotation_text='K terpilih')
        fig.update_xaxes(title='Jumlah cluster',dtick=1)
        fig.update_yaxes(title='Inertia / WCSS')
        plot(fig)
        st.caption('Penurunan inertia melambat setelah K = 3. Pemilihan akhir memakai Silhouette validasi.')
    else:
        st.subheader('K-Distance DBSCAN')
        d=k_distance(db.X)
        i=int(np.argmin(abs(d-.5)))
        fig=go.Figure(go.Scatter(x=np.arange(1,len(d)+1),y=d,mode='lines',line_color=colors[1],
                                  hovertemplate='Urutan %{x} · Jarak %{y:.3f}<extra></extra>'))
        fig.add_hline(y=.5,line_dash='dash',line_color=colors[2],annotation_text='EPS awal 0,50',annotation_position='top left')
        fig.add_annotation(x=i+1,y=d[i],text='Perkiraan siku',ax=-75,ay=-65,arrowcolor=colors[2])
        fig.update_xaxes(title='Urutan reservasi')
        fig.update_yaxes(title='Jarak tetangga ke-5')
        plot(fig)
        st.caption('Kurva awal menggunakan 5 titik, termasuk titik itu sendiri. Setelah optimasi, EPS terpilih 0,61 dengan minimal 20 titik.')

def search_results(k,info):
    t=pd.json_normalize(info['experiments'])
    diagnostic(k)
    st.subheader('Baseline dan hasil optimasi')
    if k=='kmeans':
        st.dataframe(pd.DataFrame(info['comparison']).round(4),hide_index=True)
        st.caption('Model final memakai HPO Grid. Tabel di atas menggunakan seluruh sampel. Grafik dan peringkat di bawah memakai validasi 5 lipatan.')
        t=t.sort_values(['max_iter','k'])
        plot(px.line(t,x='k',y='silhouette_cv',color=t.max_iter.astype(str),markers=True,
                     labels={'k':'Jumlah cluster','silhouette_cv':'Silhouette validasi'},
                     color_discrete_sequence=colors).update_layout(legend_title_text='Batas iterasi'))
        grid=t.sort_values('rank')
        random=pd.DataFrame(EXTRA['kmeans_random'])
    elif k=='agglomerative':
        grid=t.rename(columns={'params.n_clusters':'k','params.linkage':'Metode'})[
            ['Metode','k','silhouette','davies_bouldin','calinski_harabasz']].sort_values('silhouette',ascending=False)
        random=pd.DataFrame(EXTRA['hac_random'],columns=['Metode','k']).merge(grid,validate='one_to_one')
        rows=[grid.query("Metode=='ward' and k==2").iloc[0],grid.iloc[0],random.iloc[0],
              grid.query("Metode=='ward' and k==3").iloc[0]]
        st.dataframe(pd.DataFrame(rows,index=['Baseline','Grid Search','Random Search','Final']).round(4))
        st.caption('Average dengan K = 2 memberi Silhouette tertinggi, tetapi hanya 10 reservasi masuk kelompok kecil. Ward dengan K = 3 memberi CHI tertinggi dan ukuran kelompok 2.561, 1.572, dan 867.')
        chart=grid.sort_values(['Metode','k'])
        plot(px.line(chart,x='k',y='silhouette',color='Metode',markers=True,
                     labels={'k':'Jumlah cluster','silhouette':'Silhouette'},color_discrete_sequence=colors))
    else:
        grid=t.iloc[:21].copy()
        random=pd.DataFrame(info['random_search'])
        def eligible(frame):
            return frame.clusters.ge(2) & frame.noise_pct.le(info['max_noise_pct']) & frame.dbcv.notna()
        def winner(frame):
            return frame[eligible(frame)].sort_values(['dbcv','silhouette'],ascending=False).iloc[0]
        rows=[info['baseline'],grid.loc[grid.dbcv.idxmax()].to_dict(),winner(grid).to_dict(),
              winner(random).to_dict(),winner(t).to_dict()]
        summary=pd.DataFrame(rows,index=['Baseline','Tanpa batas','Grid ≤15%','Random ≤15%','Final'])
        st.dataframe(summary[['eps','min_samples','clusters','noise_pct','dbcv','silhouette','davies_bouldin','calinski_harabasz']].round(4))
        st.caption('Dari 30 kombinasi unik, EPS 0,61 dan 20 titik memberi DBCV tertinggi dengan minimal dua cluster dan noise maksimal 15%.')
        st.subheader('Pengaruh radius')
        metric=st.selectbox('Ukuran evaluasi',['DBCV','Silhouette','DBI','CHI','Noise (%)','Jumlah cluster'])
        col={'DBCV':'dbcv','Silhouette':'silhouette','DBI':'davies_bouldin','CHI':'calinski_harabasz',
             'Noise (%)':'noise_pct','Jumlah cluster':'clusters'}[metric]
        chart=t.sort_values(['min_samples','eps'])
        fig=px.line(chart,x='eps',y=col,color=chart.min_samples.astype(str),markers=True,
                    labels={'eps':'EPS',col:metric},color_discrete_sequence=colors)
        fig.add_vline(x=info['params']['eps'],line_dash='dot',line_color='#abb5cc')
        if col=='noise_pct':
            fig.add_hline(y=15,line_dash='dash',annotation_text='Batas 15%')
        plot(fig.update_layout(legend_title_text='min_samples'))
        st.write('**Uji lanjutan · 20 titik**')
        detail=chart[(chart.min_samples==20) & chart.eps.between(.60,.70)]
        fig=px.line(detail,x='eps',y='noise_pct',markers=True,labels={'eps':'EPS','noise_pct':'Noise (%)'},
                    hover_data=['dbcv','clusters'],color_discrete_sequence=colors)
        fig.add_hline(y=15,line_dash='dash',annotation_text='Batas 15%')
        fig.add_vline(x=info['params']['eps'],line_dash='dot')
        plot(fig.update_xaxes(dtick=.01))
        for frame in [t,grid,random]:
            frame['Lolos']=eligible(frame)
        st.caption('9 radius baru melengkapi 21 kombinasi Grid Search. Random Search mengambil 8 dari 21 kombinasi awal.')
    st.subheader('Rincian pencarian')
    tables={f'Grid Search ({len(grid)})':grid, f'Random Search ({len(random)})':random}
    if k=='dbscan':
        tables={'Semua (30)':t.sort_values(['Lolos','dbcv'],ascending=False),**tables}
    selected=st.radio('Hasil pencarian',list(tables),horizontal=True,label_visibility='collapsed')
    st.dataframe(tables[selected].round(4),hide_index=True,width='stretch')

def modelpage(k):
    if k not in db.models:
        status(k)
        return
    model,y,info,_,_=db.models[k]
    evaluation_panel(k)
    tabs=st.tabs(['Visualisasi','Profil cluster','Eksperimen','Data berlabel'],
                 default=st.session_state.get('target_tab','Visualisasi'))
    with tabs[0]:
        l,r=st.columns([2,1])
        with l.container(border=True):
            d=st.columns(2)
            three=d[0].toggle('PCA 3D')
            noise=d[1].toggle('Tampilkan noise',True) if k=='dbscan' else True
            scatter(k,three,noise)
        with r.container(border=True):
            st.subheader('Anggota per label')
            counts=pd.Series(y).value_counts()
            plot(go.Figure(go.Bar(x=counts.values,y=[tag(i) for i in counts.index],orientation='h',
                 marker_color=[colors[i%6] if i!=-1 else '#8893ac' for i in counts.index],text=counts.values,textposition='auto')),350)
    with tabs[1]:
        st.write('Rata-rata dalam satuan asli')
        st.dataframe(profile(y),width='stretch')
        if k=='agglomerative':
            st.write('**Cluster 0** memiliki durasi terpendek (2,49 malam). **Cluster 1** dipesan paling jauh hari (157,78 hari) dan memiliki durasi terpanjang (5,47 malam). **Cluster 2** memiliki rata-rata tamu terbanyak (3,22) dan tarif tertinggi (162,87).')
        if k=='kmeans':
            st.write('**Cluster 0** paling besar (2.767 reservasi), dengan durasi rata-rata 2,63 malam. **Cluster 1** memiliki tarif rata-rata tertinggi (179,96). **Cluster 2** dipesan paling jauh hari (190,47 hari) dan memiliki durasi terpanjang (5,89 malam).')
            with st.expander('Pusat cluster dalam satuan asli'):
                centroids(info)
        if k=='dbscan':
            st.write('**Komposisi berdasarkan jumlah tamu**')
            st.dataframe(pd.crosstab(pd.Series(y).map(tag),db.sample.total_guests))
    with tabs[2]:
        search_results(k,info)
    with tabs[3]:
        labeled=db.sample.assign(cluster=y)
        sel=st.selectbox('Label',['Semua']+[tag(i) for i in sorted(set(y))])
        if sel!='Semua':
            labeled=labeled[labeled.cluster.map(tag)==sel]
        st.dataframe(labeled,hide_index=True)
        download(labeled,k+'_profil.csv')

@st.cache_data
def evaluate(X,y):
    if 1<len(np.unique(y))<len(y):
        return [silhouette_score(X,y),davies_bouldin_score(X,y),calinski_harabasz_score(X,y)]
    return [None]*3

def comparison():
    common=st.toggle('Gunakan ID non-noise DBSCAN yang sama',True,disabled='dbscan' not in db.models)
    rows=[]
    for k,name in NAMES.items():
        if k not in db.models:
            rows.append([name,'Belum tersedia']+[None]*6)
            continue
        _,y,info,_,_=db.models[k]
        mask=db.models['dbscan'][1]>=0 if common and 'dbscan' in db.models else y>=0
        scores=evaluate(db.X[mask],y[mask]) if not np.array_equal(mask,y>=0) else [info[t] for t in ['silhouette','davies_bouldin','calinski_harabasz']]
        rows.append([name,'Aktif',info['n_clusters'],int(mask.sum()),100*(y>=0).mean(),*scores])
    t=pd.DataFrame(rows,columns=['Model','Status','Cluster','N evaluasi','Cakupan (%)','Silhouette ↑','DBI ↓','CH ↑'])
    st.dataframe(t.round(4),hide_index=True,width='stretch')
    st.caption('Cakupan dihitung dari seluruh sampel. Nomor cluster antaralgoritma tidak menunjukkan segmen yang sama.')
    if len(db.models)<2:
        st.info('Perbandingan grafik tersedia setelah minimal dua model aktif.')
    else:
        for c,v in zip(st.columns(3),t.columns[-3:]):
            with c:
                plot(px.bar(t,x='Model',y=v,color='Model',color_discrete_sequence=colors).update_layout(showlegend=False))
        for c,k in zip(st.columns(len(db.models)),db.models):
            with c:
                st.write(NAMES[k])
                scatter(k)

def reservation_result(out,pts,index):
    features=out[F].iloc[[index]].astype(float)
    scaled=db.scaler.transform(features)[0]
    st.subheader('Hasil reservasi')
    st.dataframe(pd.DataFrame([features.iloc[0].values,scaled],columns=FEATURE_LABELS,
                              index=['Input asli','Standardisasi (z)']).round(4),width='stretch')
    keys=list(db.models)
    labels=[f'{NAMES[k]} · {tag(int(out[k].iloc[index]))}' for k in keys]
    for tab,k in zip(st.tabs(labels),keys):
        with tab:
            model,y,info,_,_=db.models[k]
            lab=int(out[k].iloc[index])
            with st.container(border=True):
                st.subheader(tag(lab))
                st.caption(parameters(k))
                if k=='dbscan':
                    dist=out.jarak_inti.iloc[index]
                    st.write(f'Jarak ke titik inti terdekat **{dist:.5f}** · EPS **{model.eps}**')
                    if lab<0:
                        st.write('Di luar radius titik inti. Reservasi ini tidak mendapat cluster.')
                    else:
                        st.caption('Estimasi mengikuti label titik inti terdekat dalam radius EPS.')
                elif k=='agglomerative':
                    st.caption('Estimasi mengikuti label reservasi terdekat pada sampel pelatihan.')
                else:
                    st.caption('Model memilih centroid terdekat pada skala standar.')
                if lab>=0:
                    mask=y==lab
                    st.write(f'**{fmt(mask.sum())} reservasi** dalam cluster ini pada sampel pelatihan')
                    values=[features.iloc[0].values,db.sample.loc[mask,F].mean().values]
                    st.dataframe(pd.DataFrame(values,columns=FEATURE_LABELS,
                                              index=['Input','Rata-rata cluster']).round(2),width='stretch')
            st.write('**Posisi reservasi pada proyeksi PCA**')
            scatter(k,point=pts[index])
            with st.expander('Evaluasi model · 5.000 reservasi pelatihan'):
                evaluation_panel(k)
                if k=='kmeans':
                    centroids(info)
                diagnostic(k)
                st.button('Lihat eksperimen '+NAMES[k],key='go_'+k,on_click=jump,args=(NAMES[k],'Eksperimen'))

def testing():
    if not db.models:
        st.warning('Belum ada model aktif.')
        return
    mode=st.radio('Sumber reservasi',['Input manual','Upload CSV'],horizontal=True,label_visibility='collapsed')
    if mode!='Upload CSV':
        with st.form('manual',border=True):
            l,r=st.columns(2)
            vals=[l.number_input('Jeda pemesanan (hari)',0,value=30),
                  r.number_input('Durasi (malam)',1,value=3),
                  l.number_input('Jumlah tamu',1,value=2),
                  r.number_input('Tarif per malam (ADR)',0.,value=100.,step=5.)]
            if st.form_submit_button('Analisis reservasi',type='primary',icon=':material/analytics:'):
                st.session_state.last=vals
        if 'last' in st.session_state:
            try:
                out,pts=db.predict(pd.DataFrame([st.session_state.last],columns=F))
                reservation_result(out,pts,0)
            except ValueError as e:
                st.error(str(e))
    else:
        example=pd.DataFrame([[30,3,2,100.0],[600,30,10,1000.0]],columns=F)
        st.write('Gunakan empat kolom sesuai templat, maksimal 5.000 baris. Pisahkan kolom dengan koma dan gunakan titik untuk desimal.')
        download(example,'contoh_reservasi.csv','Unduh templat CSV')
        up=st.file_uploader('CSV reservasi',type=['csv'])
        if up is not None:
            try:
                df=pd.read_csv(up,dtype=str,encoding='utf-8-sig',index_col=None,nrows=5001)
                if not isinstance(df.index,pd.RangeIndex):
                    raise ValueError('Jumlah kolom tidak cocok dengan header.')
                out,pts=db.predict(df)
                st.success(f'{fmt(len(out))} reservasi dianalisis. Label −1 berarti noise.')
                st.dataframe(out[F+list(db.models)].rename(columns=NAMES),hide_index=True)
                download(out,'hasil_clustay.csv','Unduh hasil pengujian')
                index=st.number_input('Lihat detail baris ke',1,len(out),1,step=1)-1
                reservation_result(out,pts,index)
            except (ValueError,UnicodeError) as e:
                st.error(f'CSV tidak valid. {e}')

def jump(label,tab=None):
    st.session_state.target_tab=tab or 'Visualisasi'
    st.session_state.page=label

db=load(tuple((str(p),p.stat().st_mtime_ns) for p in sorted((ROOT/'models').glob('*/*')) if p.is_file()))
with st.sidebar:
    st.html('<div class="brand"><span>◈</span> Clustay</div>')
    for title,ids in [('Ruang kerja',range(3)),('Clustering',range(3,6)),('Evaluasi',range(6,8))]:
        st.caption(title.upper())
        for i in ids:
            st.button(names[i],icon=f':material/{icons[i]}:',type='primary' if st.session_state.get('page',names[0])==names[i] else 'tertiary',
                      width='stretch',on_click=jump,args=(names[i],))
    st.divider()

page=st.session_state.get('page',names[0])
if page!=names[0]:
    st.html('<div class="eyebrow">CLUSTAY &nbsp; / &nbsp; ANALITIK HOTEL</div>')
    st.title(page)
if page in NAMES.values():
    modelpage(next(k for k in NAMES if NAMES[k]==page))
else:
    dict(zip([names[i] for i in (0,1,2,6,7)],[dashboard,explore,preprocess,comparison,testing]))[page]()
