# Arsitektur Pemodelan v2: Unified Dual-Path Recognition Pipeline

Arsitektur pemodelan v2 menggunakan desain **Unified Dual-Path Recognition Pipeline** (disesuaikan untuk komputasi Colab T4) dengan ruang keluaran seragam 8 kelas ($\mathbb{R}^8$), pembanding **Non-DL berbasis *Frozen Embedding* + Fitur Stage 1 (XGBoost)**, serta **Sequence Aggregation** — dengan **Fuzzy Reliability Engine sebagai variabel eksperimen (tanpa vs pakai Fuzzy)** terhadap agregasi *baseline*. Seluruh cabang mempertahankan dimensi *logit* yang identik agar frame `>=1-det` maupun `0-det` di dalam satu *burst* (`burst_group_id`) dapat digabungkan langsung pada tahap inferensi.

![Flowchart Arsitektur Dual-Path v2](./flowchart_arsitektur_v2.svg)

## 1. Spesifikasi Komponen Arsitektur

| Stage | Modul | Arsitektur / Mekanisme | Input | Output |
| --- | --- | --- | --- | --- |
| **Stage 1** | **Localization & Router** | Hybrid: *bbox* bawaan (`>=1-det`) + **MegaDetector V6** (`MDV6-yolov10-e`, $\tau_{\text{det}} = 0{,}15$) khusus `0-det` | Citra mentah $I \in \mathbb{R}^{H \times W \times 3}$ (`110.305` tersedia di `.tar`) | Rute **Path A** (`>=1-det`: ROI + `det_conf`) atau **Path B** (`0-det`) |
| **Stage 0** | **Split & Burst-Aware Pruning** | `burst_group_id` + `camera_cluster_id` (masking area bbox Stage 1) $\rightarrow$ Split 75/10/15 + *Burst-Aware Pruning* & *Square-Root Budget* (*train-only*) | Output Stage 1 (`110.305` citra) | `Train` (~14–16k citra), `Val` (10% *location-disjoint*), `Test` (15% *group-stratified*) |
| **Augmentasi (Train)** | **Sensor & Domain-Shift Aug** | `Albumentations` on-the-fly (`Flip`, `ToGray`, `MotionBlur`, `ISONoise`, `CoarseDropout`); *BA-Copy-Paste* opsional | *Crop* (Path A) / *Full-Frame* (Path B) | Tensor latih teraugmentasi selaras domain RGB/IR |
| **Stage 2 (DL)** | **Unified Dual-Path Classifier** | 1–2 Backbone DL (`ConvNeXt-V2-Tiny` / `DINOv2-Base`) + Linear/MLP Head + *Logit Adjustment* ($\mathcal{L}_{\text{LA}}$) | ROI crop +18% (Path A) atau Full-Frame strip bawah 10% (Path B), $384 \times 384$ | *Logit* 8 kelas $z_{\text{DL}} \in \mathbb{R}^8$ |
| **Stage 2 (Non-DL)** | **Frozen-Embedding XGBoost** | Backbone DL beku (`eval()`, tanpa fine-tuning) + **XGBoost** (pembanding Non-DL) | *Frozen Embedding* (768-dim) + ~9 fitur tabular Stage 1 & kualitas ROI | *Logit* / probabilitas 8 kelas $z_{\text{XGB}} \in \mathbb{R}^8$ |
| **Stage 3** | **Calibration + Seq-Agg (Ablasi Fuzzy)** | *Temperature Scaling* ($T_A, T_B$ per rute) $\rightarrow$ **Baseline Pooling** vs **Sugeno FIS** | $\{z_t, \text{det\_conf}_t, \text{ROI\_qual}_t, r_{\hat{y}}\}_{t \in S}$ | Prediksi final $\hat{y}_{\text{seq}}$ & skor *triage* $s_t$ |

---

## 2. Rincian Desain per Stage

### 2.1 Stage 1: Lokalisasi & *Dual-Path Routing* (Strategi *Hybrid*)

* **Kalibrasi Empiris & Strategi *Hybrid*:** Berdasarkan uji sampel pada 467 citra terstratifikasi (`stage1_sample_calibration.csv`), menjalankan `MDV6-yolov10-e` pada seluruh data justru menurunkan deteksi `hare` yang sudah ada (dari `24,7%` menjadi `12,4%` pada $\tau_{\text{det}} = 0{,}20$), sementara pada subset `0-det` model ini menyelamatkan `75%` (`3/4`) `wolf` di `@0,20` dan `14,7%` (`11/75`) `badger` di `@0,15`. Oleh karena itu Stage 1 menggunakan rute *hybrid*:
  * **98.481 citra `>=1-det` bawaan `dataset.json`:** dipertahankan langsung tanpa inferensi ulang (menjaga deteksi `hare` dan menghemat komputasi pada ~85 ribu `deer`).
  * **Subset `0-det` bawaan `dataset.json` (`11.824` tersedia dari `18.492` target; total tersedia di `.tar` GDrive = `110.305` citra):** diproses menggunakan `MDV6-yolov10-e` (`sparrow-engine-gpu`, $\tau_{\text{det}} = 0{,}15$) sebagai *rescue detector* (`stage1_hybrid_detections.parquet`). Citra `no_animals` yang ikut terdeteksi masuk sebagai *hard negative* tambahan ke Stage 2 (`38,17%` di `@0,15`), sedangkan `wolf` `@0,15` mencapai `99,02%` dan `badger` `63,51%`.
  * **Filter Latih Hasil Visual Audit:** Inspeksi visual pada `wolf` malam IR menunjukkan serigala asli berada pada `conf = 0,41–0,44`, sedangkan `conf = 0,19–0,21` pada beberapa frame merupakan *false positive* vegetasi terang di tepi frame. Saat melatih Stage 2, khusus *crop* satwa hasil *rescue* `MDV6` (`detector_source == "mdv6_yolov10_e"`) disaring dengan ambang lebih ketat (`conf >= 0,30`), sedangkan `no_animals` tetap memakai `>= 0,15` sebagai *hard negatives*.
  * *(Untuk skenario inferensi citra baru tanpa `dataset.json`, Stage 1 tetap menjalankan detektor penuh satu kali.)*
* **Aturan Percabangan:**
  * **Path A (`>=1-det`):** Ambil *bounding box* dari detektor, tambahkan margin konteks 15–20% di keempat sisi, lalu lakukan *crop*. Jika terdapat lebih dari satu deteksi dalam satu frame, ambil kotak dengan skor `area * det_conf` terbesar (aturan spesies dominan) atau rata-ratakan *logit* dari *top-3* kotak berbobot luas area.
  * **Path B (`0-det`):** Alihkan gambar tanpa deteksi ke cabang penyelamat (bukan langsung divonis `no_animals`) agar `hare`, `badger`, dan `wolf` yang lolos detektor tetap diklasifikasikan. Potong 10% tepi bawah frame untuk menghilangkan *banner* kamera dan *timestamp* sebelum masuk ke *backbone*.

---

### 2.2 Stage 0: Rekonstruksi Grup, Split, & *Burst-Aware Pruning*

Karena `dataset.json` hanya menyediakan 6 kolom (`image_name`, `object_detection_confidence`, `class`, `height`, `width`, `xyxy`) tanpa `camera_id` maupun `sequence_id`, dan dari hasil Stage 1 tersedia `110.305` citra di arsip `.tar` GDrive, langkah berikut dilakukan **setelah Stage 1** sebelum training model:

* **Rekonstruksi `burst_group_id`:** Mengelompokkan frame berurutan dengan kelas identik, resolusi identik, dan IoU `xyxy[0]` $\ge 0{,}50$ (`5.449` grup *burst* pada `metadata.csv`). Seluruh frame dalam satu `burst_group_id` ditempatkan pada *split* yang sama untuk mencegah *temporal leakage* (mean IoU berurutan tercatat `0,9363`).
* **Rekonstruksi `camera_cluster_id`:** Karena resolusi yang sama (mis. `1280x720`) mencakup banyak kamera berbeda, dilakukan *embedding clustering* latar belakang (menggunakan fitur DINO/pHash pada area di luar `animal_xyxy` Stage 1) per resolusi untuk mendekati identitas lokasi kamera. Klaster ini dipakai untuk *10% location-disjoint validation* (mengacu protokol Samarin et al., 2026).
* **Strategi Sampling (*Train-Only*) — Two-Step *Burst-Aware Redundancy Pruning* + *Square-Root Class Budget*:**
  * **Split Dulu, Baru Pruning:** Split **75% Train / 10% Location-Disjoint Val / 15% Group-Stratified Test** dilakukan di level grup sebelum *pruning*. **`Val` dan `Test` tidak di-undersample** agar distribusi evaluasi tetap alami seperti protokol PACTraD (Samarin et al., 2026).
  * **Mengapa Bukan *Random Undersampling* 1:1:** Cunha et al. (2023) membuktikan *random undersampling* ekstrem merusak keragaman latar kelas mayoritas; sebaliknya, **square-root sampling** ($\propto \sqrt{n_c}$) mengangkat akurasi kelas langka (~+15%) dengan penalti minimal pada kelas kepala (~−3%). Di data Baikal, `deer` (`42,9 frame/burst`) dan `bear` (`93,2 frame/burst`) didominasi frame duplikat dalam burst yang sama, sehingga pemangkasan dilakukan per `burst_group_id` (memilih frame dengan `max_animal_conf` & ketajaman terbaik yang tersebar awal–tengah–akhir *burst*) tanpa menghilangkan satu pun kejadian unik:
    * **Kelas ekor (`wolf`, `lynx`, `badger`, `hare`, `boar`):** dipertahankan **100%** di *train*.
    * **Kelas besar (`bear`, `deer`):** dibatasi per *burst* (maks. 15–20 frame/burst untuk `bear` $\rightarrow$ ~1.200–1.500 citra train; maks. 3–4 frame/burst untuk `deer` $\rightarrow$ ~4.500–6.000 citra train; 100% kejadian *burst* tetap terwakili).
    * **`no_animals`:** mempertahankan **100% *hard negatives* `>=1-det`** di *train* (~3.500 citra) + 1–2 frame/burst dari `0-det` $\rightarrow$ ~5.000–6.000 citra train (total `Train` ramping **~14.000–16.000 citra**).

---

### 2.3 Augmentasi di dalam *Training Loop* (Khusus *Train Split*)

Mengacu pada temuan empiris literatur *camera-trap* (Cunha et al., 2023; Liu & Burghardt, 2025; Samarin et al., 2026) serta batasan waktu komputasi di Colab T4, augmentasi diprioritaskan pada transformasi *on-the-fly* yang mengatasi *domain shift* RGB–IR, blur, dan oklusi tanpa menambah waktu preprocessing berat:

* **Utama (Model DL — Path A & Path B, `Albumentations` on-the-fly):**
  * `HorizontalFlip(p=0.5)` — invarian arah hadap satwa (**hindari `VerticalFlip`** karena orientasi kamera statis).
  * `ToGray(p=0.25)` + jitter kecerahan/kontras moderat — jembatan domain siang RGB dan malam IR untuk menekan *color shortcut* (Samarin et al., 2026).
  * `MotionBlur` / `Defocus` ringan + `ISONoise` — simulasi gerak cepat satwa dan noise sensor IR malam.
  * `CoarseDropout` ringan — simulasi oklusi ranting/vegetasi.
  * **Aturan khusus Path B (`0-det`):** **hindari `RandomResizedCrop` agresif**, karena satwa kecil seperti `hare` (~55 px) berisiko terpotong hilang dari *frame*.
* **Model Non-DL (XGBoost):** dilatih langsung di atas *frozen embedding* citra bersih tanpa augmentasi acak per *epoch* (regularisasi ditangani oleh hyperparameter tree + `sample_weight`).
* **Opsional / Ditunda ke Eksperimen Tambahan (M4) — *Background-Aware Copy-Paste* (Path A):**
  * Jika waktu komputasi masih tersisa setelah alur utama (M0–M3b) selesai, tambahkan *box-prompted* SAM/SAM 2 *Donor Bank* (`lynx`, `wolf` + 10–15% mayoritas; maks. rasio 1:1–2:1) dipadukan dengan `no_animals` `0-det` beda `camera_cluster_id` yang selaras RGB/IR, *Laplacian noise matching*, LAB harmonisasi, dan *alpha feathering* tepi.

---

### 2.4 Stage 2: *Unified Dual-Path DL Classifier* & Pembanding *Frozen-Embedding XGBoost*

Agar efisien dalam batas waktu Colab T4 sekaligus adil membandingkan **Deep Learning vs Non-DL**, Stage 2 menggunakan **1–2 arsitektur DL terpadu (*Unified Dual-Path Classifier*)** dan **1 pembanding Non-DL (XGBoost)**:

* **Mengapa `0-det` Tidak Dijadikan Class ke-9 maupun Model Terpisah:**
  * Target klasifikasi tetap **8 kelas yang sama** (`badger`, `bear`, `boar`, `deer`, `hare`, `lynx`, `no_animals`, `wolf`); menjadikan `0-det` sebagai kelas baru akan menghilangkan prediksi spesies pada `hare` (92,7% `0-det`).
  * Pada subset `0-det`, `lynx` hanya memiliki `5` citra dan `wolf` `16` citra. Menyatukan bobot Stage 2A dan 2B menjadi **1 *Unified Dual-Path Classifier* per arsitektur DL** membuat model mempelajari fitur spesies dari ratusan *crop* sekaligus tetap mengenali `hare`/`badger` kecil pada *full-frame* (Path B), tanpa harus melatih 4 model terpisah untuk 2 arsitektur.
* **Jalur A — *Unified Dual-Path Classifier* (1–2 Model DL Fine-Tuned):**
  * **Kandidat Backbone (1–2 model):** `ConvNeXt-V2-Tiny` (atau `EfficientNetV2-S`) dan `DINOv2-Base` (mengacu tolok ukur PACTraD, Samarin et al., 2026) + *Linear/MLP Head* 8 kelas.
  * **Input Seragam ($384 \times 384$ atau kelipatan patch-14 untuk DINOv2):** *Crop* ROI (+18% margin) untuk `Path A` dan *Full-Frame* (strip bawah 10% dipotong) untuk `Path B`.
  * **Fungsi *Loss* (*Logit Adjustment* — Menon et al., 2021; Liu & Burghardt, 2025):** Untuk mengatasi sisa ketimpangan pasca-*Burst-Aware Pruning* tanpa merusak fitur *backbone*, diterapkan *Logit Adjustment Cross-Entropy*:

$$\mathcal{L}_{\text{LA}}(y, z) = -\log \frac{\exp(z_y + \tau \log \pi_y)}{\sum_{c=1}^{8} \exp(z_c + \tau \log \pi_c)}$$

di mana $\pi_c$ adalah frekuensi kelas $c$ pada *Train Split* (setelah *pruning*) dan $\tau \in [0{,}5, 1{,}0]$ dioptimasi pada *location-disjoint validation set*. *(Opsional: **Decoupled cRT** 5–10 epoch pada linear head dengan class-balanced sampling bila recall `wolf`/`lynx` masih tertinggal.)*
* **Jalur B — Pembanding Non-DL (*Frozen-Embedding* + Fitur Stage 1 $\rightarrow$ XGBoost):**
  * **Ekstraksi *Frozen Embedding*:** Backbone DL pretrained (`DINOv2-Base` atau `ConvNeXt-V2-Tiny`) **dibekukan** (`model.eval()`, `requires_grad = False`, tanpa fine-tuning) untuk mengekstrak vektor fitur visual (768-dim) dari input Dual-Path yang sama (opsional reduksi PCA yang di-`fit` **hanya di Train**).
  * **Fusi Fitur Tabular Stage 1 & Kualitas Citra (~9 fitur):** `is_path_a`, `max_animal_conf`, `num_detections`, `bbox_area_ratio`, `bbox_aspect_ratio`, `bbox_edge_margin` *(menangkap pola FP tepi)*, `is_ir_grayscale`, `mean_luminance`, dan `laplacian_sharpness`.
  * **Klasifier Tabular:** Melatih **XGBoost** (multi-class `softprob` + `sample_weight` berbasis akar/invers frekuensi) di atas gabungan `[embedding_visual, fitur_stage1]` sebagai tolok ukur Non-DL yang setara.

---

### 2.5 Stage 3: Kalibrasi, Eksperimen *Fuzzy Logic*, & *Sequence Aggregation*

1. **Kalibrasi Independen (*Temperature Scaling*):** Optimasi dua skalar suhu terpisah $T_A$ dan $T_B$ di atas *validation set* untuk menghilangkan *overconfidence* masing-masing cabang:

$$\tilde{z}_t = \frac{z_t}{T_{\text{path}}}, \quad p_t = \text{softmax}(\tilde{z}_t)$$

2. **Variabel Eksperimen Stage 3 (Tanpa Fuzzy vs Pakai Fuzzy):**  
   Tahap agregasi *burst* (`burst_group_id`, $t \in S$) dirancang sebagai **eksperimen ablasi langsung** untuk menguji apakah *Fuzzy Inference System* benar-benar mengungguli agregasi standar:
   * **Mode Baseline (Tanpa Fuzzy):**
     * *Simple Average Logit Pooling:* $w_t = 1$ untuk semua frame dalam *burst*, atau
     * *Confidence-Weighted Pooling:* $w_t = \max(p_t)$ (hanya mengandalkan probabilitas maksimum model tanpa metrik kualitas ROI).
   * **Mode Eksperimen (Pakai Sugeno FIS Orde-Nol):**  
     Untuk setiap frame $t$, hitung tiga sinyal kontinu objektif:
     * **Keyakinan Model ($u_1$):** Margin probabilitas terkalibrasi $p_{t,(1)} - p_{t,(2)}$ (atau $p_{t,(1)}$).
     * **Reliabilitas Visual ROI ($u_2$):** Skor gabungan dari `det_conf` (bernilai $0$ jika berasal dari Path B), rasio luas *bbox* relatif, status mode warna (RGB vs. IR), serta ketajaman (*Variance of Laplacian*) dan kontras lokal di dalam ROI.
     * **Bobot Kelangkaan ($u_3$):** Invers frekuensi kelas prediksi $\hat{y}_t$ (tertinggi untuk `wolf` dan `lynx`).

   **Pemisahan Peran Output Fuzzy (Mencegah *False Positive* pada Kelas Langka):**
   * **Bobot agregasi frame $w_t \in [0{,}05, 1{,}0]$** hanya dihitung dari **$u_1$ dan $u_2$** (sehingga 1 frame buram yang salah menebak `wolf` tidak mendominasi *burst* `deer`).
   * **Skor prioritas *triage* $s_t \in [0, 100]$** dihitung dari **$u_1$, $u_2$, dan $u_3$** untuk mengurutkan antrean verifikasi ekolog/manusia.

3. **Persamaan *Sequence Aggregation*:**

$$Z_{\text{seq}} = \frac{\sum_{t \in S} w_t \cdot \tilde{z}_t}{\sum_{t \in S} w_t}, \quad \hat{y}_{\text{seq}} = \arg\max_{c \in \{1,\dots,8\}} Z_{\text{seq}, c}$$

#### 2.5.1 Definisi 3 Variabel Input & Himpunan Linguistik (Baseline Rule Base)

| Variabel Input | Himpunan $0$ | Himpunan $1$ | Himpunan $2$ | Sumber Sinyal |
| --- | --- | --- | --- | --- |
| **$u_1$: Keyakinan Model** ($i$) | `Rendah` ($\le 0{,}40 \to 0{,}65$) | `Sedang` ($0{,}45 \to 0{,}65 \to 0{,}85$) | `Tinggi` ($0{,}70 \to \ge 0{,}90$) | Probabilitas / margin terkalibrasi ($p_1 - p_2$) dari Stage 2 |
| **$u_2$: Reliabilitas Visual ROI** ($j$) | `Buruk` ($\le 30 \to 55$) | `Cukup` ($35 \to 55 \to 75$) | `Baik` ($60 \to \ge 85$) | Skor gabungan `det_conf`, rasio luas *bbox*, mode RGB/IR, dan ketajaman/kontras lokal ROI (skala $0\text{--}100$) |
| **$u_3$: Kelangkaan Spesies** ($k$) | `Umum` (`deer`, `no_animals`) | `Menengah` (`bear`, `boar`, `hare`) | `Langka` (`badger`, `lynx`, `wolf`) | Invers frekuensi kelas pada distribusi PACTraD |

#### 2.5.2 Daftar Lengkap 27 Aturan (*Rule Base*)

Ke-27 aturan fuzzy berasal dari kombinasi penuh (*full Cartesian product*) **3 variabel input kontinu** dalam sistem inferensi **Sugeno Orde-Nol** (*Zero-Order Sugeno FIS*):

$$\text{IF } (u_1 \text{ IS } A_i) \;\text{AND}\; (u_2 \text{ IS } B_j) \;\text{AND}\; (u_3 \text{ IS } C_k) \;\text{THEN}\; z_{\text{triage}} = c_{ijk},\; w_{\text{frame}} = \omega_{ij}$$

Setiap aturan menghasilkan dua nilai konsekuen konstan: **Skor Prioritas *Triage*** ($z_{\text{triage}} \in [10, 95]$) untuk antrean tinjauan ahli dan **Bobot Reliabilitas Frame** ($w_{\text{frame}} \in [0{,}04, 1{,}00]$) untuk agregasi *burst* (`burst_group_id`).

| ID | IF $u_1$ (Keyakinan) | AND $u_2$ (Visual ROI) | AND $u_3$ (Kelangkaan) | THEN $z_{\text{triage}}$ | Zona *Triage* | THEN $w_{\text{frame}}$ |
| --- | --- | --- | --- | --- | --- | --- |
| **R01** | Rendah | Buruk | Umum | **95** | Critical Review | 0,04 |
| **R02** | Rendah | Buruk | Menengah | **95** | Critical Review | 0,04 |
| **R03** | Rendah | Buruk | Langka | **95** | Critical Review | 0,04 |
| **R04** | Rendah | Cukup | Umum | **91** | Critical Review | 0,22 |
| **R05** | Rendah | Cukup | Menengah | **95** | Critical Review | 0,22 |
| **R06** | Rendah | Cukup | Langka | **95** | Critical Review | 0,22 |
| **R07** | Rendah | Baik | Umum | **79** | Critical Review | 0,40 |
| **R08** | Rendah | Baik | Menengah | **93** | Critical Review | 0,40 |
| **R09** | Rendah | Baik | Langka | **95** | Critical Review | 0,40 |
| **R10** | Sedang | Buruk | Umum | **71** | Critical Review | 0,34 |
| **R11** | Sedang | Buruk | Menengah | **85** | Critical Review | 0,34 |
| **R12** | Sedang | Buruk | Langka | **95** | Critical Review | 0,34 |
| **R13** | Sedang | Cukup | Umum | **59** | Standard Review | 0,52 |
| **R14** | Sedang | Cukup | Menengah | **73** | Critical Review | 0,52 |
| **R15** | Sedang | Cukup | Langka | **87** | Critical Review | 0,52 |
| **R16** | Sedang | Baik | Umum | **47** | Standard Review | 0,70 |
| **R17** | Sedang | Baik | Menengah | **61** | Standard Review | 0,70 |
| **R18** | Sedang | Baik | Langka | **75** | Critical Review | 0,70 |
| **R19** | Tinggi | Buruk | Umum | **39** | Standard Review | 0,64 |
| **R20** | Tinggi | Buruk | Menengah | **53** | Standard Review | 0,64 |
| **R21** | Tinggi | Buruk | Langka | **67** | Standard Review | 0,64 |
| **R22** | Tinggi | Cukup | Umum | **27** | Auto-Accept | 0,82 |
| **R23** | Tinggi | Cukup | Menengah | **41** | Standard Review | 0,82 |
| **R24** | Tinggi | Cukup | Langka | **55** | Standard Review | 0,82 |
| **R25** | Tinggi | Baik | Umum | **15** | Auto-Accept | 1,00 |
| **R26** | Tinggi | Baik | Menengah | **29** | Auto-Accept | 1,00 |
| **R27** | Tinggi | Baik | Langka | **43** | Standard Review | 1,00 |

#### 2.5.3 Rasionalisasi Desain & Mekanisme Inferensi

* **Asal Nilai Konsekuen (Bukan Tebakan Acak):** Nilai tabel di atas diturunkan secara monotonik dari dua fungsi parametrik agar mudah dioptimasi di *validation set*:

$$c_{ijk} = \operatorname{clip}\big(15 + 32(2 - i) + 12(2 - j) + 14k,\; 10,\; 95\big), \qquad \omega_{ij} = 0{,}04 + 0{,}30i + 0{,}18j$$



Koefisien bobot $32 > 14 > 12$ pada *triage* menempatkan ketidakpastian model sebagai pemicu utama, disusul risiko konservasi spesies langka, lalu kualitas citra.
* **Mengapa $w_{\text{frame}}$ Tidak Bergantung pada $u_3$ (Kelangkaan):** Pada agregasi *sequence/burst*, bobot $w_{\text{frame}}$ sengaja dibuat **invarian terhadap kelangkaan spesies** (hanya memakai $u_1$ dan $u_2$). Jika prediksi kelas langka diberi bobot agregasi lebih besar, satu frame buram *false positive* `wolf` bisa membajak keputusan seluruh *burst* yang sebenarnya berisi `deer`. Sebaliknya, pada *triage* ($z_{\text{triage}}$), kelangkaan wajib menaikkan prioritas verifikasi—itulah sebabnya **R27** (`Tinggi`, `Baik`, `Langka`) tetap masuk *Standard Review* (43) alih-alih *Auto-Accept* tanpa pengawasan.
* **Penanganan *Overconfident Blur* (R16–R18 vs. R19–R21):** Pada bobot agregasi *burst*, kondisi `Sedang + Baik` ($w = 0{,}70$) diberi bobot lebih tinggi daripada `Tinggi + Buruk` ($w = 0{,}64$) agar frame malam yang buram tetapi *overconfident* tidak mendominasi frame lain dalam *burst* yang jauh lebih tajam.
* **Perhitungan Defuzzifikasi Sugeno:** Untuk setiap aturan $r \in \{1, \dots, 27\}$, kekuatan aktivasi (*firing strength*) dihitung dengan operator minimum $\alpha_r = \min(\mu_{A_i}(u_1),\, \mu_{B_j}(u_2),\, \mu_{C_k}(u_3))$. Luaran akhir untuk satu frame adalah rata-rata tertimbang:

$$s_{\text{triage}} = \frac{\sum_{r=1}^{27} \alpha_r \, c_r}{\sum_{r=1}^{27} \alpha_r}, \qquad w_t = \frac{\sum_{r=1}^{27} \alpha_r \, \omega_r}{\sum_{r=1}^{27} \alpha_r}$$



Ambang zona operasional akhir ditetapkan pada: **Auto-Accept** ($s_{\text{triage}} \le 35$), **Standard Review** ($35 < s_{\text{triage}} \le 70$), dan **Critical Expert Review** ($s_{\text{triage}} > 70$).
---

## 3. Kontrak Alur Inferensi (Kerangka PyTorch)

```python
class DualPathWildlifePipeline(nn.Module):
    def __init__(self, detector, unified_clf, fuzzy_engine=None, temp_a=1.0, temp_b=1.0):
        super().__init__()
        self.detector = detector          # MegaDetector V6 (MDV6-yolov10-e, frozen)
        self.unified_clf = unified_clf    # 1 Unified Classifier (ConvNeXt-V2 / DINOv2, 8 classes)
        self.fuzzy_engine = fuzzy_engine  # None (tanpa fuzzy) atau Zero-Order Sugeno FIS
        self.temp_a = temp_a              # Kalibrasi suhu khusus rute Path A (crop)
        self.temp_b = temp_b              # Kalibrasi suhu khusus rute Path B (full-frame)

    @torch.no_grad()
    def infer_frame(self, raw_img, det_thresh=0.15):
        dets = self.detector.predict(raw_img, conf_thresh=det_thresh)

        if len(dets) > 0:
            # Path A: Crop dengan margin 18% pada deteksi dominan
            box, det_conf = select_dominant_box(dets)
            roi_img = crop_with_margin(raw_img, box, margin=0.18)
            logits = self.unified_clf(preprocess_img(roi_img)) / self.temp_a
            rel_area = compute_rel_area(box, raw_img.shape)
            roi_quality = compute_roi_quality(roi_img, det_conf, rel_area)
        else:
            # Path B: Rescue full-frame tanpa strip overlay bawah
            clean_img = strip_bottom_overlay(raw_img, ratio=0.10)
            logits = self.unified_clf(preprocess_img(clean_img)) / self.temp_b
            roi_quality = compute_roi_quality(clean_img, det_conf=0.0, rel_area=0.0)

        probs = F.softmax(logits, dim=-1)
        pred_cls, margin = get_top_and_margin(probs)
        rarity = SPECIES_RARITY_MAP[pred_cls]

        if self.fuzzy_engine is not None:
            # w_t dari (margin, roi_quality); triage_score dari (margin, roi_quality, rarity)
            weight, triage_score = self.fuzzy_engine.evaluate(
                margin=margin, quality=roi_quality, rarity=rarity
            )
        else:
            # Baseline tanpa fuzzy: bobot seragam (atau probs.max())
            weight, triage_score = 1.0, rarity * (1.0 - margin) * 100.0

        return logits, weight, triage_score

    def infer_sequence(self, burst_frames, det_thresh=0.15):
        logits_list, weights, triages = zip(*(self.infer_frame(f, det_thresh) for f in burst_frames))
        w = torch.tensor(weights).unsqueeze(-1)
        z_seq = (torch.stack(logits_list) * w).sum(dim=0) / w.sum()
        pred_seq = z_seq.argmax(dim=-1).item()
        return pred_seq, z_seq, max(triages)
```

*(Untuk jalur pembanding **Non-DL XGBoost**, `unified_clf` diganti dengan `frozen_backbone.extract_features(...)` yang digabung dengan ~9 fitur tabular Stage 1 sebelum masuk ke `xgb_model.predict_proba(...)`.)*

---

## 4. Matriks Evaluasi & Ablasi Model

Pengujian dilakukan pada dua *split* tanpa *undersampling* (**10% *location-disjoint validation*** berbasis `camera_cluster_id` untuk ketahanan OOD, dan **15% *group-stratified test*** berbasis `burst_group_id`) dengan metrik utama **Macro-F1** serta *per-class Recall/F1* pada `wolf`, `lynx`, `badger`, dan `hare`:

| Eksperimen | Konfigurasi Model | Tujuan Pembuktian |
| --- | --- | --- |
| **M0 (Ref. PACTraD)** | DINOv3 *Full-Frame* + 11 *Attention Priors* | Tolok ukur literatur resmi (Weighted F1 0,964; Macro F1 0,829) |
| **M1 (Non-DL: XGBoost)** | *Frozen Backbone Embedding* + Fitur Tabular Stage 1 $\rightarrow$ **XGBoost** | Baseline Non-DL di atas *Train* hasil *Burst-Aware Pruning* |
| **M2a (DL Backbone 1)** | `ConvNeXt-V2-Tiny` / `EfficientNetV2-S` (*Unified Dual-Path* + *Sensor Aug* + $\mathcal{L}_{\text{LA}}$) | Mengukur keunggulan *fine-tuning* DL ringan vs XGBoost |
| **M2b (DL Backbone 2)** | `DINOv2-Base` (*Unified Dual-Path* + *Sensor Aug* + $\mathcal{L}_{\text{LA}}$) | Mengukur kapasitas backbone *self-supervised* pada kelas ekor |
| **M3a (Seq-Agg Tanpa Fuzzy)** | Model DL terbaik + *Temperature Scaling* ($T_A, T_B$) + *Simple / Conf Pooling* | Baseline agregasi *burst* tanpa Fuzzy Logic |
| **M3b (Seq-Agg Pakai Fuzzy)** | Model DL terbaik + *Temperature Scaling* ($T_A, T_B$) + **Sugeno FIS (27 aturan)** | Menguji secara objektif apakah Fuzzy Engine mengungguli M3a dan *single-frame* |
| **M4 (Opsional: + BA-CopyPaste)** | M2a/M2b + *Background-Aware Copy-Paste* (jika waktu tersisa) | Menguji tambahan OOD *Macro-F1* pada `lynx` dan `wolf` |

---

## 5. Referensi Wajib

1. **Samarin, A., Nazarenko, A., Nazarenko, D., Afonina, J., Kotenko, E., Dozortseva, A., Mamaeva, A., Savelev, A., Narova, G., Mikhailova, E., Motyko, A., Babina, S., & Malykh, V. (2026).** *PACTraD: Multi-Task Benchmark and Domain-Specific Attention Mechanism for Wildlife Classification, Detection, and Segmentation in Protected Area Camera Trap Data*. **Big Data and Cognitive Computing (MDPI)**, 10(11), 363. DOI: `10.3390/bdcc10110363` (Dataset: Zenodo Record `20475463`).  
   *Relevansi:* Sumber utama dataset Baikal, tolok ukur baseline (`ConvNeXt V2`, `EfficientNetV2`, `DINOv3`), dan protokol *location-disjoint validation* + *stratified test*.
2. **Cunha, F., dos Santos, E. M., & Colonna, J. G. (2023).** *Bag of Tricks for Long-Tail Visual Recognition of Animal Species in Camera-Trap Images*. **Ecological Informatics**, 76, 102060. DOI: `10.1016/j.ecoinf.2023.102060` (`arXiv:2206.12458`).  
   *Relevansi:* Dasar ilmiah penolakan *random undersampling* 1:1 dan penerapan *square-root sampling budget* ($\propto \sqrt{n_c}$) serta strategi augmentasi pada citra *camera-trap*.
3. **Liu, Z., & Burghardt, T. (2025).** *Long-tailed Species Recognition in the NACTI Wildlife Dataset*. **arXiv preprint** `arXiv:2510.21657`.  
   *Relevansi:* Bukti empiris efektivitas *Long-Tailed Recognition (LTR) loss* & regularisasi dibanding pemangkasan data ekstrem, serta analisis kerentanan kelas ekor saat *domain shift* (IR malam, blur, lokasi baru).
4. **Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., & Kumar, S. (2021).** *Long-Tail Learning via Logit Adjustment*. **International Conference on Learning Representations (ICLR 2021)** (`arXiv:2007.07314`).  
   *Relevansi:* Formulasi teoritis *Logit Adjustment Cross-Entropy* ($\mathcal{L}_{\text{LA}}$) yang dipakai untuk menangani sisa ketidakseimbangan kelas pada Stage 2.
