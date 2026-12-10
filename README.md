# Klasifikasi Tutupan Lahan Papua Selatan 2025-2026 (Google Earth Engine)

Repositori ini memuat empat skrip Google Earth Engine (GEE), alur kerja klasifikasi, dan tautan data pendukung untuk tugas besar Analisis Data Spasial Kelompok 7, Program Studi Sains Data, Institut Teknologi Sumatera (2026).

Penelitian membandingkan algoritma Decision Tree (SMILE CART) dan Random Forest pada klasifikasi delapan kelas tutupan lahan di Provinsi Papua Selatan menggunakan citra Sentinel-2 Level-2A untuk periode sebelum karhutla (2025) dan sesudah karhutla (2026).

Anggota Kelompok 7:
- Devi Rahayu (123450010)
- Fairuz Ary Syifa (123450044)
- Arya Muda Siregar (123450063)
- Qois Olifio (123450067)
- Monica Patricia Tanjung (123450073)
- Arielva Simon Siahaan (123450105)

## Struktur repositori

```text
.
├── README.md
└── scripts/
    ├── 01_random_forest_2025.js
    ├── 02_random_forest_2026.js
    ├── 03_decision_tree_2026.js
    └── 04_decision_tree_2025.js
```

## Daftar skrip GEE

Keempat skrip diekstrak langsung dari Lampiran 1 laporan dan juga dapat dibuka pada Google Earth Engine Code Editor melalui tautan berikut.

| No | Model dan tahun | Berkas lokal | Tautan GEE Code Editor |
| --- | --- | --- | --- |
| 1 | Random Forest 2025 | `scripts/01_random_forest_2025.js` | https://code.earthengine.google.com/986125eebaa6b69f0d7d2daefe01ac5d |
| 2 | Random Forest 2026 | `scripts/02_random_forest_2026.js` | https://code.earthengine.google.com/c59d6feeb79133ddb44f52705e0defeb |
| 3 | Decision Tree 2026 | `scripts/03_decision_tree_2026.js` | https://code.earthengine.google.com/0c00a587c1dea3c3fa8a4e83aff3b25d |
| 4 | Decision Tree 2025 | `scripts/04_decision_tree_2025.js` | https://code.earthengine.google.com/717ff9bf7aad842c0d26176c4f3be366 |

## Alur perolehan hasil klasifikasi

Seluruh skrip menjalankan tahapan berikut di Google Earth Engine.

1. Pemuatan citra komposit Sentinel-2 L2A (22 tile mencakup bounding box Papua Selatan) dari asset GEE: `projects/focus-infusion-513017-t1/assets/S2_PapuaSelatan_2025` untuk 2025 dan `projects/focus-infusion-513017-t1/assets/S2_PapuaSelatan_2026_JulDec` untuk 2026. Enam band dipilih (`B2`, `B3`, `B4`, `B8`, `B11`, `B12`) lalu dikalikan faktor skala `0.0001` menjadi nilai reflektansi.
2. Perhitungan 10 indeks spektral (`NDVI`, `NDBI`, `NDWI`, `NDMI`, `SAVI`, `EVI`, `BSI`, `NBR`, `MNDWI`, `GNDVI`) dan penggabungannya dengan 6 band awal menjadi 16 fitur masukan.
3. Pembentukan label 8 kelas tutupan lahan dari `GOOGLE/DYNAMICWORLD/V1` periode Juli hingga Desember (`Water / No Data`, `Trees`, `Grass`, `Flooded vegetation`, `Crops`, `Shrub and scrub`, `Built area`, `Bare ground`) yang disaring berdasarkan ambang confidence per kelas.
4. Pengambilan sampel berstrata (`stratifiedSample`) pada skala 100 m, lalu pembagian acak 70% data latih dan 30% data uji (`seed` 2025 untuk skrip 2025 dan `seed` 2026 untuk skrip 2026).
5. Pelatihan model `ee.Classifier.smileRandomForest` atau `ee.Classifier.smileCart`, evaluasi pada data uji (confusion matrix, Overall Accuracy, Kappa, Producer's Accuracy, User's Accuracy, F1-score per kelas, dan feature importance), penghitungan luas per kelas dalam hektare dan km2, serta ekspor peta klasifikasi ke Google Drive dalam format GeoTIFF (skala 10 m).

## Ringkasan parameter dan hasil evaluasi

| Model | Parameter kunci | Ambang min. DW | Sampel total | Data uji | Benar | OA (%) | Kappa |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest 2025 | `numberOfTrees=300`, `maxNodes=250`, `minLeafPopulation=2` | 0,50 | 1.854 | 574 | 462 | 80,49 | 0,7751 |
| Decision Tree 2025 | `maxNodes=250`, `minLeafPopulation=2` | 0,50 | 1.900 | 537 | 390 | 72,63 | 0,6858 |
| Random Forest 2026 | `numberOfTrees=500`, `variablesPerSplit=6`, `minLeafPopulation=1` | 0,25 | 2.400 | 731 | 536 | 73,32 | 0,6932 |
| Decision Tree 2026 | `maxNodes=250`, `minLeafPopulation=2` | 0,25 | 2.400 | 731 | 476 | 65,12 | 0,6007 |

## Tautan data hasil

Data pendukung dari Lampiran 2 laporan tersimpan di Google Drive:
- Daftar citra per tile 2025: https://drive.google.com/file/d/1Ql7jfMm7lC9pLBH9pbZpBF2rH88lqTOn/view?usp=sharing
- Daftar citra per tile 2026 (`S2_PapuaSelatan_2026_BestScenes_PerTile.csv`): https://drive.google.com/file/d/18t08EMQnHfea5OK2FXd5NQ1kPxvdTkVq/view?usp=sharing
- Evaluasi Random Forest 2025: https://drive.google.com/file/d/19YKzDq6EThEdWuNOX9CCCxFqR1RaTtWR/view?usp=sharing
- Luas area Random Forest 2025: https://drive.google.com/file/d/113SJty84vh2d6zuN3I9qAN68HA8IOEl9/view?usp=sharing

## Cara menjalankan skrip

1. Buka [Google Earth Engine Code Editor](https://code.earthengine.google.com/) menggunakan akun yang sudah terdaftar.
2. Buka salah satu tautan skrip GEE pada tabel di atas, atau salin isi berkas `.js` dari folder `scripts/` ke editor baru.
3. Pastikan asset citra komposit (`S2_PapuaSelatan_2025` atau `S2_PapuaSelatan_2026_JulDec`) dapat diakses, atau ganti `assetId` / `ee.Image(...)` dengan asset komposit Sentinel-2 milik sendiri.
4. Klik **Run** untuk melihat peta klasifikasi, metrik evaluasi, feature importance, dan tabel luas area pada tab Console. Jalankan tugas ekspor di tab Tasks jika ingin mengunduh peta GeoTIFF ke Google Drive.

## Catatan keterbatasan

Perbandingan hasil 2025 dan 2026 perlu dibaca bersama beberapa keterbatasan yang dicatat pada laporan. Komposit 2026 masih memuat tutupan awan, kabut asap, serta satu tile cadangan dari 19 Januari 2026. Selain itu, label berasal dari model otomatis Dynamic World V1 dengan ambang confidence 2026 yang lebih longgar dibandingkan 2025, parameter Random Forest tidak identik pada kedua tahun, dan wilayah kajian dipotong memakai bounding box sehingga area laut ikut masuk ke kelas Water / No Data.
