# UAS Machine Learning – K-Means, PCA, & Q-Learning

Repositori ini berisi penyelesaian tugas Ujian Akhir Semester (UAS) mata kuliah **Machine Learning** menggunakan implementasi algoritma *from scratch* berbasis **NumPy**, **Pandas**, dan **Matplotlib** pada notebook [tugas_UAS.ipynb](tugas_UAS.ipynb).

## Identitas Mahasiswa

- **Nama:** Azka Radhitya Pratama
- **NIM:** 241011400210
- **Kelas:** Reg B
- **`RANDOM_STATE`:** `10` (dua digit terakhir NIM)

## Tujuan Tugas

1. Mengimplementasikan sendiri algoritma dan metrik evaluasi inti menggunakan **NumPy** (`StandardScaler`, `KMeans`, `silhouette_score`, `PCA`, `GridWorld`, `QLearning`, dan `draw_grid`) tanpa menggunakan `scikit-learn` pada bagian utama.
2. Melakukan analisis segmentasi data tanpa label, reduksi dimensi, serta pelatihan agen *Reinforcement Learning* pada environment labirin baru dengan sel lumpur (`M`).
3. Membandingkan hasil implementasi mandiri dengan `scikit-learn` pada bagian Bonus.

## Struktur Repositori

```text
uas-machine-learning-241011400210/
├── README.md
├── tugas_UAS.ipynb
├── Kopi_Data.csv
├── Smartphone_Data.csv
└── Maze_Map.csv
```

## Dataset

| File | Ukuran | Deskripsi |
|---|---|---|
| `Kopi_Data.csv` | 120 baris × 2 fitur | Data pelanggan kedai kopi (`Kunjungan` per bulan dan rata-rata `Belanja` dalam ribu Rp). |
| `Smartphone_Data.csv` | 120 baris × 7 fitur | Spesifikasi smartphone (`Harga`, `RAM`, `Storage`, `Kamera`, `Baterai`, `Berat`, `Layar`). |
| `Maze_Map.csv` | 7 × 9 sel | Peta labirin dengan sel start `S`, goal `G` (+20), lubang `H` (-20), tembok `W` (-1), lumpur `M` (-10), dan sel kosong `.` (-1). |

## Metode yang Digunakan

- **Bagian A – K-Means Clustering:** Standardisasi fitur (`StandardScaler`), `KMeans` dengan inisialisasi centroid acak, fungsi `kmeans_best` (`n_init=10`) untuk menghindari *local minimum*, *Elbow Method*, serta implementasi `silhouette_score` berbasis NumPy.
- **Bagian B – PCA + K-Means:** Dekomposisi nilai eigen matriks kovarians (`np.linalg.eigh`) untuk mereduksi 7 fitur smartphone menjadi 2 komponen utama (`PC1`, `PC2`), klasterisasi pada ruang PCA, perbandingan dengan klasterisasi 7 fitur menggunakan `pd.crosstab`, *z-score heatmap*, dan *biplot*.
- **Bagian C – Q-Learning:** Environment `GridWorld` yang dimodifikasi untuk mendukung sel lumpur `M`, baseline *random agent* (1.000 episode), dan agen `QLearning` (`alpha=0.1`, `gamma=0.9`, `epsilon=1.0`, `epsilon_decay=0.99`, `epsilon_min=0.05`, 500 episode), dilengkapi eksperimen reward lumpur dan hyperparameter (`alpha`, `epsilon_decay`).
- **Bagian D & Bonus:** Jawaban pemahaman konsep serta validasi silang hasil Bagian A dan B menggunakan `scikit-learn`, dilengkapi percobaan pengaruh parameter `init` dan `n_init` pada `KMeans` `scikit-learn`.

## Ringkasan Hasil Eksperimen

### 1. Bagian A – K-Means Clustering (`Kopi_Data.csv`)
- **Sensitivitas inisialisasi (`K=4`, 10 `random_state`):** 7 percobaan mencapai inertia optimal **23,6910**, sedangkan `random_state=13` dan `17` terjebak di *local minimum* **45,3295**, serta `random_state=18` di **45,4071**.
- **Pemilihan K terbaik:** **K = 4** dipilih karena merupakan siku pada *Elbow Method* dan memiliki *Silhouette Score* tertinggi sebesar **0,6325**.
- **Profil 4 segmen pelanggan:**
  - **Cluster 0 – Pelanggan Sultan (Belanja Tinggi)** (24 orang): rata-rata 10,33 kunjungan, belanja Rp121,79 ribu.
  - **Cluster 1 – Pelanggan Reguler Moderat** (31 orang): rata-rata 13,87 kunjungan, belanja Rp75,81 ribu.
  - **Cluster 2 – Pelanggan Harian Hemat** (35 orang): rata-rata 21,80 kunjungan, belanja Rp27,91 ribu.
  - **Cluster 3 – Pelanggan Sesekali (Jarang)** (30 orang): rata-rata 4,47 kunjungan, belanja Rp47,37 ribu.
- **Pelanggan baru paling meragukan:** **P5** (`Kunjungan=8`, `Belanja=95`) diprediksi ke Cluster 0 (jarak `0,8330`), tetapi jaraknya ke Cluster 1 sangat dekat (`1,0019`, selisih hanya `0,1689`).

### 2. Bagian B – PCA + K-Means (`Smartphone_Data.csv`)
- **Explained Variance:** `PC1` menyimpan **44,52%** dan `PC2` menyimpan **34,43%** varians. Total **2 komponen = 78,95%**, sedangkan untuk mencapai ≥ 80% diperlukan **3 komponen (85,81%)**.
- **Interpretasi Komponen Utama:** `PC1` merepresentasikan kelas performa & harga (`Harga`, `RAM`, `Storage`, `Kamera`), sedangkan `PC2` merepresentasikan ukuran fisik & kapasitas daya (`Berat`, `Baterai`, `Layar`).
- **Klasterisasi di Ruang PCA:** **K = 4** terpilih (*Silhouette Score* **0,7091**, inertia **57,9853**). Dibandingkan dengan K-Means pada 7 fitur asli (*scaled*), **117 dari 120 smartphone (97,5%)** terklaster sama dan hanya **3 smartphone** yang berbeda.
- **Segmen Smartphone:** *Flagship / Kamera Premium* (27 unit), *Mid-Range Kompak* (33 unit), *Gaming & Baterai Jumbo* (30 unit), dan *Entry-Level Ekonomis* (30 unit).
- **Prediksi 4 smartphone baru:** H1 → *Entry-Level Ekonomis*, H2 → *Flagship / Kamera Premium*, H3 → *Gaming & Baterai Jumbo*, H4 → *Mid-Range Kompak*.

### 3. Bagian C – Q-Learning (`Maze_Map.csv`)
- **Random Agent (1.000 episode):** Hanya **48 episode** mencapai `goal` (4,8%), **916 episode** jatuh ke `hole` (91,6%), dan **36 episode** `time out` (3,6%).
- **Hasil Training Q-Learning (500 episode, lumpur = `-10`):** Rata-rata total reward meningkat dari **-43,34** (50 episode awal) menjadi **9,60** (50 episode akhir). Sejak episode 201–500, agen konsisten mencapai `goal` sebanyak **48–49 kali per 50 episode**.
- **Policy Optimal (`agent.play`):** Agen memilih jalur memutar menghindari lumpur dengan **10 langkah** dan total reward **+11**, sesuai dengan perhitungan manual terbaik.
- **Eksperimen Reward Lumpur:** Pada reward `-1` dan `-2`, agen melewati lumpur (**8 langkah**, reward **+13** dan **+12**); pada `-5` dan `-10`, agen memutar (**10 langkah**, reward **+11**). Titik impas kedua jalur berada di reward lumpur **-3** (total reward sama-sama **+11**). Pada reward lumpur `-3`, total reward kedua jalur sama (`+11`), tetapi *return* terdiskon (`gamma = 0,9`) jalur lumpur lebih tinggi (sekitar `2,89` vs `1,62`; titik impas *return* terdiskon berada di sekitar `-4,7`). Jalur akhir berbeda antar `random_state` (`1` dan `5` lewat lumpur; `10`, `20`, dan `30` memutar) karena Q-value belum sepenuhnya konvergen setelah 500 episode.
- **Eksperimen Hyperparameter:** `alpha=0,01` gagal konvergen dalam 500 episode (`time out`, reward akhir `-100`), sedangkan `alpha=0,1` dan `0,5` mencapai jalur optimal. `epsilon_decay=0,999` menghasilkan banyak kejatuhan ke lubang selama training (`333` kali, reward 50 ep terakhir `-23,42`) karena eksplorasi masih tinggi, meski *policy* akhirnya sudah optimal (**10 langkah**, **+11**).

### 4. Bonus – Perbandingan dengan `scikit-learn`
- Nilai **inertia** (`23,6910` & `57,9853`), **silhouette score** (`0,6325` & `0,7091`), **explained variance ratio** (`0,4452` & `0,3443`), dan pengelompokan cluster (**100% cocok** pada `pd.crosstab`) identik dengan `scikit-learn`. Perbedaan hanya terdapat pada penomoran label cluster dan tanda (`+/-`) vektor eigen PCA karena perbedaan orientasi SVD vs `np.linalg.eigh`.
- **Pengaruh `init` dan `n_init` (`Kopi_Data.csv`, `K=4`, 10 `random_state`):** Dengan `init='k-means++'` dan `n_init=1`, seluruh percobaan mencapai inertia optimal **23,6910**. Dengan `init='random'` dan `n_init=1`, 9 percobaan mencapai **23,6910**, sedangkan `random_state=15` terjebak di *local minimum* dengan inertia **105,2587**. Ini menunjukkan bahwa inisialisasi centroid yang baik (`k-means++`) atau pengulangan beberapa kali (`n_init`, seperti `kmeans_best`) mengurangi risiko terjebak di *local minimum*.