# Log Progres Proyek: Baikal Wildlife Recognition

Catatan kronologis progres pengembangan pipeline, hasil tiap tahap, serta kesesuaiannya terhadap [architecture_plan.md](docs/architecture_plan.md). Anggota tim dapat menambahkan entri baru di bagian bawah sesuai format log yang sama.

---

## Ringkasan Status Pipeline

| Tahap | Deskripsi | Status | Output Utama |
| --- | --- | --- | --- |
| **Data Download** | Audit `dataset.json` + unduh arsip Zenodo ke `.tar` per class di GDrive | **Selesai** | `8 file <class>.tar`, `metadata.csv`, `dataset.json` |
| **Stage 1** | Kalibrasi `MDV6-yolov10-e` + *Hybrid Detection* (`0-det` rescue) | **Selesai** | `stage1_sample_calibration.csv`, `stage1_hybrid_detections.parquet` |
| **Stage 0** | Rekonstruksi `camera_cluster_id` + Split 75 / 10 / 15 bebas *leakage* | **Berikutnya** | `splits_train_val_test.parquet` |
| **Stage 2A & 2B** | Training *Crop Classifier* & *0-det Rescue Classifier* (+ BA-Copy-Paste) | **Belum** | Checkpoint model M1–M3 |
| **Stage 3 & Evaluasi** | *Temperature Scaling* + Ablasi *Sequence Aggregation* (M4a vs M4b) | **Belum** | Tabel metrik M0–M4b |

---

## Log Progres

### [Log #01] Akuisisi Dataset & Audit Awal
- **Waktu:** `2026-11-30 09:35 – 11:58 WIB`
- **Bagian:** Persiapan Data (`script/_download_gdrive/download_baikal_to_gdrive.ipynb`, `dataset/dataset.json`)
- **Dikerjakan:**
  - Mengaudit [dataset.json](dataset/dataset.json): `116.973` record (6 kolom, 0 duplikat `image_name`, seluruh `xyxy` sudah ternormalisasi `[0, 1]`), dengan tingkat `0-det` tinggi pada `hare` (`92,7%`) dan `badger` (`49,7%`), serta korelasi *burst* berurutan yang kuat (`99,87%` resolusi identik, mean IoU `0,9363`).
  - Memverifikasi 12 arsip Zenodo Record `20475463` (`40,01 GiB` terkompresi; `pt_05.zip` berformat RAR5) dan mengunduhkannya ke Google Drive sebagai **8 file `.tar` per class** + `metadata.csv` (memuat `5.449` `burst_group_id`).
- **Hasil:**
  - Total citra aktual yang tersimpan di arsip `.tar` GDrive: **`110.305` citra** (`6.668` citra tidak ada di arsip `.tar`, mayoritas `no_animals` `5.355` dan `hare` `706`).
- **Kesesuaian Plan:** Sesuai. Karena `dataset.json` tidak menyediakan `camera_id` dan `sequence_id`, ditambahkan **Stage 0** di `docs/architecture_plan.md` untuk rekonstruksi grup dan klaster lokasi sebelum *splitting*.

---

### [Log #02] Stage 1 — Kalibrasi Sampel & *Hybrid Detection* (`MDV6-yolov10-e`)
- **Waktu:** `2026-11-30 15:16 – 18:17 WIB`
- **Bagian:** Stage 1 (`script/stage1/stage1_megadetector.ipynb`, `script/stage1/inspect_stage1_samples.ipynb`)
- **Dikerjakan:**
  - Menggunakan `sparrow-engine-gpu` (`MDV6-yolov10-e`) sebagai pengganti resmi `PytorchWildlife`.
  - Uji kalibrasi pada **467 sampel terstratifikasi** ([stage1_sample_calibration.csv](stage1_sample_calibration.csv), `threshold = 0.05`) untuk membandingkan $\tau_{\text{det}} \in \{0{,}10, 0{,}15, 0{,}20\}$ terhadap deteksi bawaan `dataset.json`.
  - Menjalankan **Strategi *Hybrid* Stage 1**: mempertahankan `98.481` citra `>=1-det` bawaan `dataset.json` dan menjalankan `MDV6-yolov10-e` khusus pada subset `0-det`, dilanjutkan inspeksi visual bounding box pada `wolf`.
- **Hasil:**
  - **Kalibrasi Sampel (467 citra):** pada `@0,20`, `MDV6-yolov10-e` menurunkan deteksi `hare` (`24,7% -> 12,4%`), tetapi pada subset `0-det` menyelamatkan `wolf` (`3/4` di `@0,20`) dan `badger` (`11/75` di `@0,15`).
  - **Output *Hybrid Stage 1* (`stage1_hybrid_detections.parquet`, total `110.305` citra):**

| Class | Total Tersedia | `orig_PathA_%` | `hybrid@0.10_%` | `hybrid@0.15_%` | `hybrid@0.20_%` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `badger` | 740 | 59,59% | 64,46% | 63,51% | 62,70% |
| `bear` | 7.171 | 99,79% | 99,92% | 99,90% | 99,89% |
| `boar` | 2.234 | 98,84% | 100,00% | 99,91% | 99,82% |
| `deer` | 85.083 | 99,98% | 99,99% | 99,99% | 99,99% |
| `hare` | 1.466 | 10,85% | 14,94% | 13,78% | 12,69% |
| `lynx` | 400 | 99,25% | 99,50% | 99,50% | 99,50% |
| `no_animals` | 13.006 | 22,20% | 41,01% | 38,17% | 36,08% |
| `wolf` | 205 | 93,17% | 100,00% | 99,02% | 97,56% |

  - **Inspeksi Visual (`wolf` malam IR):** serigala asli terdeteksi di `conf = 0,41–0,44`, sedangkan `conf = 0,19–0,21` pada beberapa frame merupakan *false positive* vegetasi terang IR di tepi frame.
- **Kesesuaian Plan:** Masih sesuai [architecture_plan.md](docs/architecture_plan.md) dengan dua penyesuaian yang sudah didokumentasikan: (1) Stage 1 memakai rute *hybrid* (`0-det` saja pada `@0,15`), dan (2) saat training **Stage 2A** nanti, crop satwa hasil *rescue* `MDV6` perlu disaring `conf >= 0,30` sementara `no_animals` tetap memakai `>= 0,15` sebagai *hard negatives*.
- **Langkah Berikutnya:** Lanjut ke **Stage 0** (`camera_cluster_id` + Split 75 / 10 / 15) menggunakan `110.305` citra yang tersedia pada `stage1_hybrid_detections.parquet`.

---

## Template Log Tahap Berikutnya (Untuk Tim)

```markdown
### [Log #0X] Nama Stage / Eksperimen
- **Waktu:** `YYYY-MM-DD HH:MM – HH:MM WIB`
- **Bagian:** Mis. Stage 0 / Stage 2A / Stage 3 (`script/...`)
- **Dikerjakan:**
  - ...
- **Hasil:**
  - ...
- **Kesesuaian Plan:** ...
- **Langkah Berikutnya:** ...
```
