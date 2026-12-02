# Ringkasan Perubahan Arsitektur (v1 ke v2)

Dokumen ini merangkum perubahan dari [architecture_plan.md](architecture_plan.md) (v1) ke [architecture_plan v2.md](architecture_plan%20v2.md) (v2) untuk menyesuaikan keterbatasan waktu komputasi di Google Colab T4, hasil empiris Stage 1, serta masukan teknis setelah konsultasi progres.

---

## 1. Perbandingan v1 vs v2

| Aspek | Versi 1 (`architecture_plan.md`) | Versi 2 (`architecture_plan v2.md`) |
| --- | --- | --- |
| **Urutan & Hirarki** | `Stage 0 -> Stage 1 -> Aug -> Stage 2A/2B -> Stage 3` (penomoran `### 3.1` bentrok dengan `## 3`) | **`Stage 1 -> Stage 0 -> Aug -> Stage 2 -> Stage 3`** dengan hirarki `2.1`–`2.5` (`2.5.1`–`2.5.3`) |
| **Stage 1 (Localization)** | Rencana *hybrid* (`98.481` `>=1-det` + `18.492` `0-det`) | Mencatat **hasil aktual** (`110.305` citra di `.tar`; `11.824` `0-det` diproses `@0,15`) + filter latih **`conf >= 0,30`** khusus satwa *rescue* MDV6 (hasil audit visual `wolf` IR) |
| **Stage 0 & Sampling** | Hanya rekonstruksi grup/lokasi + split `75/10/15` (memakai seluruh *train split*) | Ditambah **Two-Step *Burst-Aware Redundancy Pruning* + *Square-Root Class Budget*** (*train-only* **~14–16k citra**, kelas ekor 100%, semua *burst* terwakili; `Val` & `Test` tetap utuh) |
| **Augmentasi (Train)** | **BA-Copy-Paste (SAM2 + LAB)** wajib di Path A + Sensor Aug | **Sensor & Domain-Shift Aug (`Albumentations`)** menjadi utama; **BA-Copy-Paste** dipindah ke eksperimen opsional (`M4`) |
| **Stage 2 (DL)** | **2 model terpisah** per backbone: `Stage 2A` (*crop* `384×384`) + `Stage 2B` (*full-frame* `512×512` + *Smoothed LA*) | **1 *Unified Dual-Path Classifier*** per backbone (1–2 arsitektur: `ConvNeXt-V2-Tiny` / `DINOv2-Base`, tetap 8 kelas, input *crop* vs *full-frame* `384×384`, $\mathcal{L}_{\text{LA}}$) |
| **Pembanding Non-DL** | Tidak ada | Ditambah **XGBoost** di atas *frozen embedding* (768-d) + ~9 fitur tabular Stage 1 & kualitas ROI |
| **Stage 3 (Fuzzy)** | *Temperature Scaling* ($T_A, T_B$) + 27 aturan Sugeno FIS + ablasi Tanpa vs Pakai Fuzzy | **Dipertahankan utuh** (penamaan ablasi disesuaikan menjadi `M3a` vs `M3b`, dan $T_A, T_B$ per rute input) |
| **Matriks Ablasi & Sitasi** | `M0`–`M4a/M4b` tanpa daftar pustaka | Diperbarui (`M0` PACTraD, `M1` XGBoost, `M2a/M2b` DL, `M3a/M3b` Fuzzy, `M4` opsional) + **Section 5: Referensi Wajib** |
| **Flowchart** | [flowchart_arsitektur.svg](flowchart_arsitektur.svg) | [flowchart_arsitektur_v2.svg](flowchart_arsitektur_v2.svg) (tema `minimal_mono`) |

---

## 2. Alasan Teknis Utama Perubahan
1. **Menjaga Keragaman Kejadian Saat *Pruning*:** `deer` (`42,9` frame/*burst*) dan `bear` (`93,2` frame/*burst*) memiliki redundansi tinggi. Pemangkasan per `burst_group_id` dengan *square-root budget* memangkas waktu latih secara drastis tanpa membuang satu pun kejadian/lokasi unik maupun merusak kelas ekor (`wolf`, `lynx`, `badger`, `hare`, `boar` tetap 100%).
2. **Penyatuan Stage 2A & 2B:** Subset `0-det` hanya memiliki `5` `lynx` dan `16` `wolf`; menyatukan bobot classifier per arsitektur DL membuat model memanfaatkan fitur visual dari ratusan *crop* sekaligus memangkas jumlah training di Colab T4.
3. **Pembanding Non-DL yang Setara:** XGBoost dilatih di atas *frozen embedding* backbone DL + fitur deteksi Stage 1 agar komparasi dengan model DL *fine-tuned* berada pada input visual yang sebanding.

---

## 3. Referensi Utama
- **Samarin et al. (2026)** — *PACTraD* (*Big Data and Cognitive Computing*, MDPI, DOI: `10.3390/bdcc10110363`)
- **Cunha et al. (2023)** — *Bag of Tricks for Long-Tail Visual Recognition in Camera-Trap Images* (*Ecological Informatics*, DOI: `10.1016/j.ecoinf.2023.102060`)
- **Liu & Burghardt (2025)** — *Long-tailed Species Recognition in the NACTI Wildlife Dataset* (`arXiv:2510.21657`)
- **Menon et al. (2021)** — *Long-Tail Learning via Logit Adjustment* (ICLR 2021, `arXiv:2007.07314`)
