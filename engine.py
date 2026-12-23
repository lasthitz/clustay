from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA

ROOT = Path(__file__).parent
DATA = ROOT/'data'
F = ['lead_time','total_nights','total_guests','adr']
NAMES = {'kmeans':'K-Means','agglomerative':'Agglomerative','dbscan':'DBSCAN'}


def validate(df):
    if len(df.columns)!=4 or set(df.columns)!=set(F):
        raise ValueError('Gunakan tepat empat kolom sesuai templat CSV.')
    if not 1 <= len(df) <= 5000:
        raise ValueError('Gunakan 1 sampai 5.000 reservasi per berkas.')
    a = df[F].apply(pd.to_numeric,errors='coerce').astype(float)
    bad = (~np.isfinite(a) | (a<0) | (a>1e12)).any(axis=1)
    bad |= (a[F[:3]]%1!=0).any(axis=1) | (a.total_nights<1) | (a.total_guests<1)
    if bad.any():
        raise ValueError('Cek baris data '+', '.join(map(str,np.flatnonzero(bad)[:8]+1))+
                         '. Isi angka nonnegatif. Hari, malam dan tamu harus bulat, minimal satu malam dan satu tamu.')
    return a


class Store:
    def __init__(self):
        self.sample = pd.read_csv(DATA/'hotel_sample_5000.csv')
        scaled = pd.read_csv(DATA/'hotel_scaled.csv')
        self.X = scaled[F]
        self.scaler = joblib.load(DATA/'scaler.joblib')
        if not scaled.booking_id.equals(self.sample.booking_id) or not np.allclose(
                self.scaler.transform(self.sample[F]),self.X):
            raise ValueError('Sampel dan scaler tidak cocok.')
        self.pca = PCA(3).fit(self.X)
        self.coords = self.pca.transform(self.X)
        self.models, self.errors = {}, {}
        for key in NAMES:
            path = ROOT/'models'/key
            files = [path/(key+s) for s in ['.joblib','_results.csv','_metrics.json']]
            if not any(p.exists() for p in files):
                continue
            try:
                model = joblib.load(files[0])
                res = pd.read_csv(files[1])
                info = json.loads(files[2].read_text(encoding='utf-8-sig'))
                y = res.cluster.to_numpy()
                if not (res.booking_id.equals(scaled.booking_id) and np.array_equal(y,model.labels_)
                        and info['features']==F and info['algorithm']==key and model.n_features_in_==4
                        and len(set(y)-{-1})==info['n_clusters']):
                    raise ValueError('Periksa ID, fitur dan label model.')
                for field in ['silhouette','davies_bouldin','calinski_harabasz']:
                    float(info[field])
                ix = model.core_sample_indices_ if key=='dbscan' else np.arange(len(y))
                nn = NearestNeighbors(n_neighbors=1).fit(self.X.iloc[ix])
                self.models[key] = (model,y,info,nn,ix)
            except Exception as err:
                self.errors[key] = str(err)

    def predict(self,df):
        a = validate(df)
        z = pd.DataFrame(self.scaler.transform(a),columns=F)
        out = df[F].reset_index(drop=True).copy()
        for key,(model,y,info,nn,ix) in self.models.items():
            if key=='kmeans':
                lab = model.predict(z)
            else:
                d,j = nn.kneighbors(z)
                lab = y[ix[j[:,0]]].copy()
                if key=='dbscan':
                    lab[d[:,0]>model.eps] = -1
                    out['jarak_inti'] = d[:,0].round(5)
            out[key] = lab
        return out,self.pca.transform(z)
