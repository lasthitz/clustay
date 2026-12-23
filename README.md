# Clustay

Dashboard Streamlit untuk segmentasi reservasi berdasarkan jeda pemesanan, durasi, jumlah tamu, dan tarif per malam. Analisis deskriptif mencakup 86.633 reservasi bersih. Model menggunakan sampel berstrata sebanyak 5.000 reservasi.

Sumber data [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand), diolah dari Nuno Antonio, Ana de Almeida dan Luis Nunes, [Hotel booking demand datasets](https://doi.org/10.1016/j.dib.2018.11.126).

## Menjalankan aplikasi
Dari folder Clustay, gunakan Python 3.12 dengan lingkungan virtual.
```
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address localhost
```


## Integrasi
Masukkan tiga file hasil yang telah diperiksa ke models/kmeans atau models/agglomerative. Nama berkas mengikuti pola kmeans.joblib, kmeans_metrics.json dan kmeans_results.csv. Gunakan estimator dari notebook kelompok yang tepercaya saja karena joblib dapat menjalankan kode. Muat ulang halaman setelah perubahan. Hasil harus sesuai 5.000 ID sampel dalam urutan asli, empat fitur dan versi scikit-learn yang sama. Pengujian estimasi DBSCAN memakai titik inti terdekat dalam EPS. Nilai seri mengikuti tetangga pertama. Upload hanya untuk CSV empat fitur mentah.
