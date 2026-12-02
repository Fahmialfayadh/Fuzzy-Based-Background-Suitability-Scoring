# Arsitektur Pemodelan v2 (Fokus KK): Unified Dual-Path DL + Decoupled Fuzzy Inference System Pipeline

Arsitektur pemodelan v2 (fokus **Kecerdasan Komputasional / KK**) menggunakan desain **Unified Dual-Path Deep Learning Pipeline** (disesuaikan untuk komputasi Colab T4) dengan ruang keluaran seragam 8 kelas ($\mathbb{R}^8$), pemilihan **Model DL Terbaik** pada *location-disjoint validation*, serta **Kalibrasi + Decoupled Fuzzy Inference System (FIS) & Sequence Aggregation**. Seluruh cabang mempertahankan dimensi *logit* yang identik agar frame `>=1-det` (Path A) maupun `0-det` (Path B) di dalam satu *burst* (`burst_group_id`) dapat digabungkan langsung pada tahap inferensi, sekaligus menjadi arena eksperimen komparatif **Baseline Non-Fuzzy (`M3a`) vs 5 Varian FIS (`FIS-0` s.d. `FIS-4`)**.

![Flowchart End-to-End KK Pipeline](./flowchart_kk_end_to_end.png)

## 1. Spesifikasi Komponen Arsitektur

| Stage | Modul | Arsitektur / Mekanisme | Input | Output |
| --- | --- | --- | --- | --- |
| **Stage 1** | **Hybrid Localization & Router** | *Bbox* bawaan (`>=1-det`) + **MegaDetector V6** (`MDV6-yolov10-e`, $\tau_{\text{det}} = 0{,}15$) khusus `0-det` | Citra mentah $I \in \mathbb{R}^{H \times W \times 3}$ (`110.305` tersedia di `.tar`) | Rute **Path A** (`>=1-det`: ROI + `det_conf`) atau **Path B** (`0-det`) |
| **Stage 0** | **Split & Burst-Aware Pruning** | `burst_group_id` + `camera_cluster_id` (masking bbox Stage 1 + DINO/pHash) $\rightarrow$ Split 75/10/15 + *Burst-Aware Pruning* & *Square-Root Budget* (*train-only*) | Output Stage 1 (`110.305` citra) | `Train` (~14–16k citra), `Val` (10% *location-disjoint*, tanpa pruning), `Test` (15% *group-stratified*, tanpa pruning) |
| **Prep & Aug** | **Dual-Path Image Preparation** | Path A: ROI crop +18% margin; Path B: Full-Frame strip bawah 10%; Resize $384 \times 384$; `Albumentations` on-the-fly (*train-only*) | Citra hasil Stage 0–1 | Tensor latih teraugmentasi (Train) & tensor bersih (Val/Test) |
| **Stage 2 (DL)** | **Unified Dual-Path DL & Model Selection** | Fine-tune `M2a` (`ConvNeXt-V2-Tiny` / `EfficientNetV2-S`) & `M2b` (`DINOv2-Base`) + *Logit Adjustment* ($\mathcal{L}_{\text{LA}}$) $\rightarrow$ pilih **Model DL Terbaik** di `Val` | Tensor $384 \times 384$ (Path A & Path B dengan bobot terpadu) | *Logit* 8 kelas $z_{\text{DL}} \in \mathbb{R}^8$ dari model DL terbaik |
| **Stage 3 (KK)** | **Calibration, Decoupled FIS (`FIS-0..4`) & Sequence Aggregation** | *Temperature Scaling* ($T_A, T_B$ fit di `Val`) $\rightarrow$ Ekstraksi $(u_1, u_2, u_3)$ & Fuzzifikasi Adaptif (fit di `Val`) $\rightarrow$ Komparasi `M3a` vs `FIS-0..4` (Sub-FIS A: 9 aturan $w_t$; Sub-FIS B: 27 aturan $s_t$) | `kk_fuzzy_val.parquet` (Fit/Tune) & `kk_fuzzy_test.parquet` (Frozen Eval) | Prediksi final burst $\hat{y}_{\text{seq}}$, probabilitas terkalibrasi, & keputusan *triage* burst $s_{\text{seq}}$ |

---

## 2. Rincian Desain per Stage

### 2.1 Stage 1: Lokalisasi & *Dual-Path Routing* (Strategi *Hybrid*)

* **Kalibrasi Empiris & Strategi *Hybrid*:** Berdasarkan uji sampel pada 467 citra terstratifikasi (`stage1_sample_calibration.csv`), menjalankan `MDV6-yolov10-e` pada seluruh data menurunkan deteksi `hare` yang sudah ada (dari `24,7%` menjadi `12,4%` pada $\tau_{\text{det}} = 0{,}20$), sementara pada subset `0-det` model ini menyelamatkan `75%` (`3/4`) `wolf` di `@0,20` dan `14,7%` (`11/75`) `badger` di `@0,15`. Oleh karena itu Stage 1 menggunakan rute *hybrid*:
  * **98.481 citra `>=1-det` bawaan `dataset.json`:** dipertahankan langsung tanpa inferensi ulang.
  * **Subset `0-det` bawaan `dataset.json` (`11.824` tersedia di `.tar`; total tersedia = `110.305` citra):** diproses menggunakan `MDV6-yolov10-e` ($\tau_{\text{det}} = 0{,}15$) sebagai *rescue detector* (`stage1_hybrid_detections.parquet`).
  * **Filter Latih Hasil Visual Audit:** Khusus *crop* satwa hasil *rescue* `MDV6` (`detector_source == "mdv6_yolov10_e"`) pada *Train* disaring dengan ambang `conf >= 0,30` (menghindari FP vegetasi tepi), sedangkan `no_animals` tetap memakai `>= 0,15` sebagai *hard negatives*.
* **Aturan Percabangan:**
  * **Path A (`>=1-det`):** Ambil *bbox* dominan (`area * det_conf` terbesar), tambah margin konteks 18% di keempat sisi, lalu *crop*.
  * **Path B (`0-det`):** Pertahankan sebagai *full-frame* (potong 10% tepi bawah untuk menghilangkan *banner/timestamp*) agar `hare` (92,7% `0-det`) dan `badger` (49,7% `0-det`) tetap terklasifikasi.

---

### 2.2 Stage 0: Rekonstruksi Grup, Split Anti-Leakage, & *Burst-Aware Pruning*

* **Rekonstruksi `burst_group_id`:** Mengelompokkan frame berurutan dengan kelas identik, resolusi identik, dan IoU `xyxy[0]` $\ge 0{,}50$ (`5.449` grup *burst*; median = `1` frame, P75 = `4`, maks = `2.195`). Seluruh frame dalam satu burst berada pada *split* yang sama.
* **Rekonstruksi `camera_cluster_id`:** *Embedding clustering* latar belakang (DINO/pHash di luar `animal_xyxy` Stage 1) per resolusi untuk *10% location-disjoint validation* (mengacu protokol Samarin et al., 2026).
* **Split Dulu, Baru Pruning (*Train-Only*):**
  * **75% Train / 10% Location-Disjoint Val / 15% Group-Stratified Test** di level grup. **`Val` dan `Test` tidak di-undersample.**
  * **Two-Step *Burst-Aware Pruning* + *Square-Root Budget* (Train-Only):** Kelas ekor (`wolf`, `lynx`, `badger`, `hare`, `boar`) dipertahankan 100%; `bear` dibatasi maks. 15–20 frame/burst (~1,2–1,5k); `deer` dibatasi maks. 3–4 frame/burst (~4,5–6k); `no_animals` mempertahankan 100% *hard negatives* `>=1-det` + 1–2 frame/burst `0-det` (~5–6k) $\rightarrow$ total `Train` ~14–16k citra.

---

### 2.3 Dual-Path Image Preparation & Augmentasi (*Train-Only*)

* **Input Seragam ($384 \times 384$ atau kelipatan patch-14 untuk DINOv2):** *Crop* ROI +18% (Path A) dan *Full-Frame* tanpa strip bawah 10% (Path B).
* **Augmentasi `Albumentations` on-the-fly (Train DL Only):** `HorizontalFlip(p=0.5)` (tanpa `VerticalFlip`), `ToGray(p=0.25)` + jitter kecerahan/kontras moderat (jembatan domain RGB–IR), `MotionBlur`/`Defocus` ringan + `ISONoise`, dan `CoarseDropout` ringan. Khusus Path B hindari `RandomResizedCrop` agresif agar satwa kecil (`hare`) tidak terpotong.
* **Input Bersih (Val & Test):** Tanpa augmentasi acak; langsung diekstrak menjadi `kk_fuzzy_val.parquet` dan `kk_fuzzy_test.parquet`.

---

### 2.4 Stage 2: *Unified Dual-Path Deep Learning* & Pemilihan Model Terbaik

Fokus KK tidak menggunakan pembanding Non-DL (XGBoost), melainkan langsung melatih **Unified Dual-Path Deep Learning Classifier** (8 kelas seragam, bobot bersama Path A & Path B) dan memilih **1 Model DL Terbaik** berdasarkan *Location-Disjoint Validation Macro-F1* sebagai pemasok *logit* untuk Stage 3 (KK Fuzzy):

* **Kandidat Model DL:**
  * **M2a:** `ConvNeXt-V2-Tiny` (atau `EfficientNetV2-S`) + Linear/MLP Head 8 kelas.
  * **M2b:** `DINOv2-Base` + Linear/MLP Head 8 kelas.
* **Fungsi *Loss* (*Logit Adjustment Cross-Entropy* — Menon et al., 2021):**

$$\mathcal{L}_{\text{LA}}(y, z) = -\log \frac{\exp(z_y + \tau \log \pi_y)}{\sum_{c=1}^{8} \exp(z_c + \tau \log \pi_c)}$$

di mana $\pi_c$ adalah frekuensi kelas $c$ pada *Train Split* (pasca-*pruning*) dan $\tau \in [0{,}5, 1{,}0]$ dioptimasi pada `Val`.
* **Seleksi Model & Ekspor Dataset KK:** Model terbaik antara `M2a` dan `M2b` (berdasarkan *Val Macro-F1* & recall kelas ekor `wolf`/`lynx`/`badger`/`hare`) dikunci untuk menghasilkan **dua file terpisah** demi protokol anti-*leakage*:
  * **`kk_fuzzy_val.parquet`** (*Location-Disjoint Val* — khusus untuk *fit* kalibrasi suhu, kuantil MF, Ridge `FIS-3`, dan GA `FIS-4`).
  * **`kk_fuzzy_test.parquet`** (*Group-Stratified Test* — **terkunci / frozen**, hanya untuk evaluasi akhir).

---

### 2.5 Stage 3 (Inti KK): Kalibrasi, *Decoupled Fuzzy Inference System*, & *Sequence Aggregation*

#### 2.5.1 Kalibrasi Independen (*Temperature Scaling*, Fit di `Val` Only)
Dua skalar suhu terpisah $T_A$ (Path A) dan $T_B$ (Path B) dioptimasi meminimalkan NLL di `kk_fuzzy_val.parquet`, lalu diterapkan ke `Val` dan `Test`:

$$\tilde{z}_t = \frac{z_t}{T_{\text{path}}}, \qquad p_t = \text{softmax}(\tilde{z}_t)$$

#### 2.5.2 Ekstraksi 3 Variabel Input Kontinu yang Dioptimalkan terhadap EDA Baikal

Berdasarkan audit terhadap [dataset.json](file:///c:/Users/LAPTOPKU/KULIAH/KULIAH%20SMT%203/KK_FP/Fuzzy-Based-Background-Suitability-Scoring/dataset/dataset.json) (`deer` 73,12%; `det_conf` median 0,930; `hare` 92,7% `0-det`; resolusi bervariasi `480px–5760px`), ketiga variabel input kontinu dirancang ulang agar bebas bias kelas mayoritas dan bebas bias resolusi:

1. **$u_1 \in [0, 1]$ — Keyakinan Model (*Calibrated Probability Margin*):**
   $$u_1 = p_{t,(1)} - p_{t,(2)}$$
   mengukur seberapa tegas pemenang pertama atas runner-up pada distribusi terkalibrasi $p_t$.

2. **$u_2 \in [0, 100]$ — Reliabilitas Visual ROI (*Path-Aware & Resolution-Invariant*):**
   * **Normalisasi Resolusi:** Fitur ketajaman (`log1p(Variance of Laplacian)`) dan kontras lokal (`std` luminansi) **dihitung pada ROI/frame yang telah distandardisasi ke ukuran seragam ($384 \times 384$)** lalu diskalakan menggunakan *robust scaling* (`P5–P95` yang di-*fit* di `Val`) agar citra `640x480` (`hare`/`badger`) tidak dihukum terhadap citra `2560x1920` (`boar`).
   * **Skema *Path-Aware*:**
     * **Path A (`>=1-det`, rentang `[0, 100]`):** Gabungan berbobot dari `det_conf`, skor ukuran *bbox* optimal (kurva *bell-shaped* agar *bbox* terlalu kecil `<0,01` maupun *oversized* `>0,85` tidak mendominasi), `bbox_edge_margin` (menangkap pola FP tepi frame dari visual audit Stage 1), ketajaman terstandardisasi, kontras lokal, dan penalti ringan mode IR ekstrem (`dark_frac`/`bright_frac` dari EDA 02).
     * **Path B (`0-det`, rentang `[0, 75]`):** Tidak menggunakan bobot mati `det_conf=0` dan `rel_area=0`. Dihitung penuh dari kualitas visual *full-frame* (ketajaman, kontras, entropi luminansi, `dark_frac`/`bright_frac`, mode RGB/IR) dengan batas atas `75` sehingga tetap membedakan frame Path B yang tajam vs buram tanpa membanjiri antrean *triage*, sekaligus menghormati Path A yang memiliki lokalisasi eksplisit.

3. **$u_3 \in [0, 1]$ — Kelangkaan Spesies Kontinu (*Expected Species Rarity*):**
   Alih-alih *lookup* diskrit berdasarkan `pred_cls` (yang buta terhadap *false negative* kelas langka), $u_3$ dihitung sebagai **nilai harapan kontinu** dari distribusi probabilitas terkalibrasi $p_t$:
   $$u_3 = \sum_{c=1}^{8} p_{t,c} \cdot R_c, \qquad R_c = \frac{-\log \pi_c - \min_j(-\log \pi_j)}{\max_j(-\log \pi_j) - \min_j(-\log \pi_j)} \in [0, 1]$$
   Dengan formulasi ini, jika seekor `wolf` salah ditebak sebagai `deer` dengan `p(deer)=0,48` dan `p(wolf)=0,42`, nilai $u_3$ tetap melonjak ke zona `Menengah–Langka` sehingga *triage* berhasil menangkap potensi *false negative* spesies kritis.

#### 2.5.3 Fuzzifikasi Adaptif (Fit di `Val` Only) & Jaminan Cakupan Penuh

| Variabel Input | Himpunan $0$ | Himpunan $1$ | Himpunan $2$ | Metode Estimasi Parameter MF (Fit di `Val` Only) |
| --- | --- | --- | --- | --- |
| **$u_1$: Keyakinan Model** ($i$) | `Rendah` | `Sedang` | `Tinggi` | **Class-Balanced Quantiles** (`Val` berbobot setara per kelas) — mencegah dominasi `deer` (73%) |
| **$u_2$: Reliabilitas Visual** ($j$) | `Buruk` | `Cukup` | `Baik` | **Class-Balanced Quantiles** (`Val` berbobot setara per kelas) — menjaga gradasi Path A & Path B |
| **$u_3$: Expected Rarity** ($k$) | `Umum` ($\le 0{,}25 \to 0{,}45$) | `Menengah` ($0{,}25 \to 0{,}50 \to 0{,}75$) | `Langka` ($0{,}55 \to \ge 0{,}80$) | **Domain Anchors** berbasis $-\log \pi_c$ (tidak pakai kuantil global karena >88% data adalah `Umum`) |

* **Eksperimen Bentuk Kurva MF:** Setiap input diuji pada 3 keluarga kurva (**Triangular**, **Trapezoidal**, dan **Gaussian**) dengan **syarat *shoulder MF*** di kedua ujung semesta (kiri & kanan) serta *overlap* penuh (prinsip partisi Ruspini) + *epsilon fallback guard* ($\sum \alpha_r > 0$) agar tidak pernah terjadi *zero-firing* (`NaN`) saat inferensi maupun mutasi GA.

#### 2.5.4 Arsitektur *Decoupled Dual-Sub-FIS* (9 Aturan $w_t$ + 27 Aturan $s_t$)

Untuk menjamin secara matematis bahwa **bobot agregasi frame $w_t$ benar-benar 100% invarian terhadap kelangkaan spesies $u_3$** (tidak terpotong oleh operator $\min(\dots, \mu_{C_k}(u_3))$ pada Mamdani/Tsukamoto/Gaussian/GA), sistem dipecah menjadi **dua Sub-FIS terpisah**:

1. **Sub-FIS A — Bobot Reliabilitas Frame ($w_t \in [0{,}04, 1{,}00]$), 9 Aturan ($3 \times 3$):**
   $$\text{IF } (u_1 \text{ IS } A_i) \;\text{AND}\; (u_2 \text{ IS } B_j) \;\text{THEN}\; w_{\text{frame}} = \omega_{ij}, \qquad \omega_{ij} = 0{,}04 + 0{,}30i + 0{,}18j$$

   | $u_1 \backslash u_2$ | `Buruk` ($j=0$) | `Cukup` ($j=1$) | `Baik` ($j=2$) |
   | --- | :---: | :---: | :---: |
   | **`Rendah` ($i=0$)** | **0,04** | **0,22** | **0,40** |
   | **`Sedang` ($i=1$)** | **0,34** | **0,52** | **0,70** |
   | **`Tinggi` ($i=2$)** | **0,64** | **0,82** | **1,00** |

   *(Perhatikan penanganan **Overconfident Blur**: `Sedang + Baik` = `0,70` > `Tinggi + Buruk` = `0,64`, mencegah frame malam buram yang overconfident mendominasi burst.)*

2. **Sub-FIS B — Skor Prioritas *Triage* ($s_t \in [10, 95]$), 27 Aturan ($3 \times 3 \times 3$):**
   $$\text{IF } (u_1 \text{ IS } A_i) \;\text{AND}\; (u_2 \text{ IS } B_j) \;\text{AND}\; (u_3 \text{ IS } C_k) \;\text{THEN}\; z_{\text{triage}} = c_{ijk}$$
   $$c_{ijk} = \operatorname{clip}\big(15 + 32(2 - i) + 12(2 - j) + 14k,\; 10,\; 95\big)$$

   | ID | $u_1$ | $u_2$ | $u_3$ | $c_{ijk}$ | Zona | ID | $u_1$ | $u_2$ | $u_3$ | $c_{ijk}$ | Zona | ID | $u_1$ | $u_2$ | $u_3$ | $c_{ijk}$ | Zona |
   | --- | --- | --- | --- | :---: | --- | --- | --- | --- | --- | :---: | --- | --- | --- | --- | --- | :---: | --- |
   | **R01** | Rendah | Buruk | Umum | **95** | Critical | **R10** | Sedang | Buruk | Umum | **71** | Critical | **R19** | Tinggi | Buruk | Umum | **39** | Standard |
   | **R02** | Rendah | Buruk | Menengah | **95** | Critical | **R11** | Sedang | Buruk | Menengah | **85** | Critical | **R20** | Tinggi | Buruk | Menengah | **53** | Standard |
   | **R03** | Rendah | Buruk | Langka | **95** | Critical | **R12** | Sedang | Buruk | Langka | **95** | Critical | **R21** | Tinggi | Buruk | Langka | **67** | Standard |
   | **R04** | Rendah | Cukup | Umum | **91** | Critical | **R13** | Sedang | Cukup | Umum | **59** | Standard | **R22** | Tinggi | Cukup | Umum | **27** | Auto-Accept |
   | **R05** | Rendah | Cukup | Menengah | **95** | Critical | **R14** | Sedang | Cukup | Menengah | **73** | Critical | **R23** | Tinggi | Cukup | Menengah | **41** | Standard |
   | **R06** | Rendah | Cukup | Langka | **95** | Critical | **R15** | Sedang | Cukup | Langka | **87** | Critical | **R24** | Tinggi | Cukup | Langka | **55** | Standard |
   | **R07** | Rendah | Baik | Umum | **79** | Critical | **R16** | Sedang | Baik | Umum | **47** | Standard | **R25** | Tinggi | Baik | Umum | **15** | Auto-Accept |
   | **R08** | Rendah | Baik | Menengah | **93** | Critical | **R17** | Sedang | Baik | Menengah | **61** | Standard | **R26** | Tinggi | Baik | Menengah | **29** | Auto-Accept |
   | **R09** | Rendah | Baik | Langka | **95** | Critical | **R18** | Sedang | Baik | Langka | **75** | Critical | **R27** | Tinggi | Baik | Langka | **43** | Standard |

   *(R27: `Tinggi + Baik + Langka` tetap bernilai `43` / **Standard Review** agar deteksi `wolf`/`lynx` selalu diverifikasi ahli.)*

#### 2.5.5 5 Varian Eksperimen FIS + 1 Baseline Non-Fuzzy

Seluruh varian memakai **basis aturan seragam (9 + 27 aturan)** agar komparasi adil:
* **Baseline `M3a` (Non-Fuzzy):** (a) *Simple Average Logit* ($w_t = 1$) & (b) *Confidence-Weighted Pooling* ($w_t = \max(p_t)$); triage linear $s_t = 100 \cdot (1 - u_1) \cdot (0{,}5 + 0{,}5 u_3)$.
* **`FIS-0` — Zero-Order Sugeno (Statis):** Konsekuen konstanta $\omega_{ij}$ dan $c_{ijk}$ di atas dengan *weighted average* defuzzifikasi.
* **`FIS-1` — Mamdani (Vectorized Grid 101 titik):** Output 4 level untuk $w_t$ (`Sangat Rendah`, `Rendah`, `Tinggi`, `Sangat Tinggi`) dan 5 level untuk $s_t$ (`Very Low`, `Low`, `Medium`, `High`, `Critical`); membandingkan 3 defuzzifier: **Centroid (CoA)** vs **Bisector** vs **Mean of Maximum (MoM)**.
* **`FIS-2` — Tsukamoto:** Konsekuen monotonik **Z-Curve** (turun) & **S-Curve** (naik) dengan invers analitik $\alpha_r \mapsto z_r$ lalu *weighted average*.
* **`FIS-3` — First-Order Sugeno (Ridge Fit di `Val`):** Konsekuen linear $w_r = a_r u_1 + b_r u_2 + d_r$ (Sub-FIS A) dan $s_r = p_r u_1 + q_r u_2 + v_r u_3 + d_r$ (Sub-FIS B) diestimasi via **Ridge Least-Squares** pada `Val` (mencegah *overfitting* pada kelas ekor `wolf`/`lynx`).
* **`FIS-4` — Sugeno + Genetic Algorithm (Optimasi di `Val`):**
  * **Kromosom Ringkas (~12–15 gen)** agar tahan *overfit* di `Val` (yang hanya memiliki sedikit burst `wolf`/`lynx`): pergeseran pusat/lebar MF ($u_1, u_2, u_3$) + bobot parametrik monotonik $(\beta_1, \beta_2, \beta_3)$ dengan batasan keterurutan (*monotonicity constraint*).
  * **Evaluasi Fitness via `GroupKFold` di dalam `Val`:**
    * Sub-FIS A ($w_t$): meminimalkan **Multi-Frame Burst Log-Loss** (lebih halus daripada F1 untuk GA).
    * Sub-FIS B ($s_t$): memaksimalkan **Error Capture AUROC** + penalti deviasi dari prior domain.

#### 2.5.6 *Sequence (Burst) Aggregation* & *Burst-Aware Triage*

1. **Agregasi Prediksi Burst (menerima jalur *bypass* $\tilde{z}_t$ dan `burst_group_id`):**
   $$Z_{\text{seq}} = \frac{\sum_{t \in S} w_t \cdot \tilde{z}_t}{\sum_{t \in S} w_t}, \qquad P_{\text{seq}} = \text{softmax}(Z_{\text{seq}}), \qquad \hat{y}_{\text{seq}} = \arg\max_{c \in \{1,\dots,8\}} Z_{\text{seq}, c}$$

2. **Agregasi Triage Burst (*Burst-Aware*, Menggantikan `max(triages)`):**
   Karena burst di data Baikal dapat mencapai `2.195` frame (`deer_b00990`), memakai `max(s_t)` menyebabkan 1 frame buram melempar seluruh burst ke *Critical Review*. Oleh karena itu, skor triage burst $s_{\text{seq}}$ dihitung dari **statistik burst teragregasi** melalui Sub-FIS B ditambah penalti ketidaksepakatan (*disagreement*):
   $$u_{1,\text{seq}} = P_{\text{seq},(1)} - P_{\text{seq},(2)}, \quad u_{2,\text{seq}} = \frac{\sum_{t \in S} w_t u_{2,t}}{\sum_{t \in S} w_t}, \quad u_{3,\text{seq}} = \sum_{c=1}^{8} P_{\text{seq}, c} \cdot R_c$$
   $$s_{\text{seq}} = \operatorname{clip}\Big(\text{SubFIS}_B(u_{1,\text{seq}}, u_{2,\text{seq}}, u_{3,\text{seq}}) + \lambda_{\text{dis}} \cdot H_{\text{burst}},\; 0,\; 100\Big)$$
   di mana $H_{\text{burst}} \in [0, 1]$ adalah entropi ternormalisasi dari prediksi antar-frame berbobot $w_t$ dalam burst ($\lambda_{\text{dis}} \approx 15$).
   * **Zona Operasional Final:** **Auto-Accept** ($s_{\text{seq}} \le 35$), **Standard Review** ($35 < s_{\text{seq}} \le 70$), dan **Critical Expert Review** ($s_{\text{seq}} > 70$).

---

## 3. Kontrak Alur Inferensi (Kerangka PyTorch)

```python
class DualPathFuzzyWildlifePipeline(nn.Module):
    def __init__(self, detector, best_dl_clf, subfis_w=None, subfis_triage=None,
                 temp_a=1.0, temp_b=1.0, rarity_vec=None, lambda_dis=15.0):
        super().__init__()
        self.detector = detector            # MegaDetector V6 (MDV6-yolov10-e, frozen)
        self.best_dl_clf = best_dl_clf      # Model DL Terbaik (M2a atau M2b, 8 classes)
        self.subfis_w = subfis_w            # None (M3a) atau Sub-FIS A (9 rules: u1, u2 -> w_t)
        self.subfis_triage = subfis_triage  # None (M3a) atau Sub-FIS B (27 rules: u1, u2, u3 -> s)
        self.temp_a = temp_a                # Temperature Scaling Path A (fit di Val)
        self.temp_b = temp_b                # Temperature Scaling Path B (fit di Val)
        self.rarity_vec = rarity_vec        # Tensor R_c in [0, 1] panjang 8 (dari log-freq)
        self.lambda_dis = lambda_dis        # Penalti disagreement antar-frame di level burst

    @torch.no_grad()
    def infer_frame(self, raw_img, det_thresh=0.15):
        dets = self.detector.predict(raw_img, conf_thresh=det_thresh)

        if len(dets) > 0:
            # Path A: Crop +18% margin -> resize 384x384 (resolution-invariant quality)
            box, det_conf = select_dominant_box(dets)
            roi_std = resize_384(crop_with_margin(raw_img, box, margin=0.18))
            logits = self.best_dl_clf(normalize_tensor(roi_std)) / self.temp_a
            u2 = compute_visual_reliability_path_a(roi_std, box, det_conf, raw_img.shape)
        else:
            # Path B: Full-frame strip bawah 10% -> resize 384x384 (skala u2 in [0, 75])
            clean_std = resize_384(strip_bottom_overlay(raw_img, ratio=0.10))
            logits = self.best_dl_clf(normalize_tensor(clean_std)) / self.temp_b
            u2 = compute_visual_reliability_path_b(clean_std)

        probs = F.softmax(logits, dim=-1)
        u1 = compute_prob_margin(probs)                         # p_(1) - p_(2)
        u3 = float((probs * self.rarity_vec).sum().item())      # Expected Species Rarity [0, 1]

        if self.subfis_w is not None:
            w_t = self.subfis_w.evaluate(u1=u1, u2=u2)          # 100% invarian terhadap u3
        else:
            w_t = float(probs.max().item())                     # M3a Confidence-Weighted baseline

        return logits, probs, w_t, u2

    def infer_sequence(self, burst_frames, det_thresh=0.15):
        logits_l, probs_l, weights, u2_l = zip(*(self.infer_frame(f, det_thresh) for f in burst_frames))
        w = torch.tensor(weights, dtype=torch.float32)
        w_norm = w / (w.sum() + 1e-8)

        # 1) Weighted Logit Sequence Aggregation
        z_seq = (torch.stack(logits_l) * w_norm.unsqueeze(-1)).sum(dim=0)
        p_seq = F.softmax(z_seq, dim=-1)
        pred_seq = int(z_seq.argmax(dim=-1).item())

        # 2) Burst-Aware Triage (tahan terhadap 1 frame buram pada burst panjang)
        u1_seq = compute_prob_margin(p_seq)
        u2_seq = float((torch.tensor(u2_l) * w_norm).sum().item())
        u3_seq = float((p_seq * self.rarity_vec).sum().item())
        h_burst = compute_weighted_frame_disagreement(probs_l, w_norm)  # in [0, 1]

        if self.subfis_triage is not None:
            base_s = self.subfis_triage.evaluate(u1=u1_seq, u2=u2_seq, u3=u3_seq)
        else:
            base_s = 100.0 * (1.0 - u1_seq) * (0.5 + 0.5 * u3_seq)

        s_seq = min(100.0, max(0.0, base_s + self.lambda_dis * h_burst))
        return pred_seq, z_seq, p_seq, s_seq
```

---

## 4. Matriks Evaluasi & Ablasi Model (Fokus KK — Frozen Test)

Seluruh evaluasi akhir dijalankan **sekali pada `kk_fuzzy_test.parquet` (15% *group-stratified*, tanpa *undersampling*)** dengan pemisahan laporan **Overall Burst** vs **Multi-Frame Burst ($|S| \ge 2$)** serta **IR vs RGB**:

| Eksperimen | Konfigurasi | Tujuan Pembuktian |
| --- | --- | --- |
| **M0 (Ref. PACTraD)** | DINOv3 *Full-Frame* + 11 *Attention Priors* | Tolok ukur literatur (Weighted F1 0,964; Macro F1 0,829) |
| **M2a / M2b (Stage 2 DL)** | `ConvNeXt-V2-Tiny` vs `DINOv2-Base` (*Unified Dual-Path* + $\mathcal{L}_{\text{LA}}$) | Memilih **Model DL Terbaik** di `Val` sebagai sumber *logit* Stage 3 |
| **M3a (Baseline Non-Fuzzy)** | Best DL + $T_A, T_B$ + *Simple Mean* & *Conf-Weighted Pooling* | Baseline wajib untuk membuktikan nilai tambah Fuzzy Logic |
| **FIS-0 (Sugeno-0)** | Best DL + $T_A, T_B$ + *Decoupled Zero-Order Sugeno* (9 + 27 aturan) | Baseline FIS statis yang cepat & deterministik |
| **FIS-1 (Mamdani)** | Best DL + $T_A, T_B$ + *Mamdani* (**CoA** vs **Bisector** vs **MoM**) | Membandingkan interpretabilitas & 3 metode defuzzifikasi |
| **FIS-2 (Tsukamoto)** | Best DL + $T_A, T_B$ + *Tsukamoto* (Konsekuen Monotonik Z & S-Curve) | Menguji inferensi monotonik terhadap Sugeno & Mamdani |
| **FIS-3 (Sugeno-1)** | Best DL + $T_A, T_B$ + *First-Order Sugeno* (Ridge Linear Fit di `Val`) | Mengukur kenaikan fleksibilitas konsekuen linear |
| **FIS-4 (Sugeno + GA)** | Best DL + $T_A, T_B$ + *Sugeno + GA* (Compact Chromosome + Val GroupKFold) | Mengukur optimasi otomatis MF & bobot konsekuen tanpa *leakage* |

**Metrik Evaluasi Utama:**
* **Klasifikasi:** Overall Burst Macro-F1, **Multi-Frame Burst Macro-F1 ($|S| \ge 2$)**, *Per-Class Recall/F1* (`wolf`, `lynx`, `badger`, `hare`), serta breakdown **IR vs RGB**.
* **Triage & Kalibrasi:** **Error Capture Rate @Review Budget (10% / 20%)**, **Workload Reduction (% Auto-Accept Benar)**, **Burst-Level ECE**, serta **Robustness (Noise/Blur Stress Test) & Latency (ms/frame)**.
* **Deployment:** Interactive Fuzzy Dashboard (**Streamlit** — Fuzzy Inspector per-frame/burst & 3D Surface $w_t(u_1, u_2)$).

---

## 5. Referensi Wajib

1. **Samarin, A., et al. (2026).** *PACTraD: Multi-Task Benchmark and Domain-Specific Attention Mechanism for Wildlife Classification, Detection, and Segmentation in Protected Area Camera Trap Data*. **Big Data and Cognitive Computing (MDPI)**, 10(11), 363. DOI: `10.3390/bdcc10110363`.
2. **Cunha, F., dos Santos, E. M., & Colonna, J. G. (2023).** *Bag of Tricks for Long-Tail Visual Recognition of Animal Species in Camera-Trap Images*. **Ecological Informatics**, 76, 102060. DOI: `10.1016/j.ecoinf.2023.102060`.
3. **Liu, Z., & Burghardt, T. (2025).** *Long-tailed Species Recognition in the NACTI Wildlife Dataset*. **arXiv preprint** `arXiv:2510.21657`.
4. **Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., & Kumar, S. (2021).** *Long-Tail Learning via Logit Adjustment*. **ICLR 2021** (`arXiv:2007.07314`).
5. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks*. **ICML 2017** (`arXiv:1706.04599`) — dasar *Temperature Scaling* ($T_A, T_B$) sebelum ekstraksi sinyal keyakinan $u_1$ dan *Expected Rarity* $u_3$.
