# CornGuard (`uaskb`) — Deteksi dan Klasifikasi Kualitas Biji Jagung (YOLOv8n + Android TFLite)

**CornGuard** adalah aplikasi Android *offline* berbasis **YOLOv8n (Ultralytics)** dan **TensorFlow Lite (LiteRT `1.4.0`)** untuk mendeteksi dan mengklasifikasikan kualitas biji jagung menjadi dua kelas (**`Good`** dan **`Defect`**), menghitung jumlah masing-masing kelas dalam satu foto, serta menentukan kelayakan batch secara otomatis (`Layak` jika persentase `Good >= 80,0%`).

---

## 1. Latar Belakang Permasalahan
Penyortiran kualitas biji jagung di tingkat petani atau pengepul umumnya masih dilakukan secara manual dengan pengamatan visual, yang memakan waktu lama, subjektif, dan sulit konsisten ketika memeriksa puluhan biji sekaligus dalam satu wadah. Selain itu, di area gudang atau lahan pertanian, koneksi internet sering tidak stabil sehingga dibutuhkan sistem deteksi yang dapat berjalan **100% offline langsung di HP Android**.

## 2. Tujuan Project
- Mendeteksi banyak biji jagung sekaligus dalam satu gambar menggunakan **Object Detection (YOLOv8n)**.
- Mengklasifikasikan setiap biji ke dalam 2 kelas: **`Good`** (layak) dan **`Defect`** (cacat/pecah/berjamur/hitam).
- Menghitung jumlah `Good`, `Defect`, `Total`, persentase `Layak %`, dan status kelayakan batch (`>= 80,0%`).
- Mengimplementasikan model ke aplikasi **Android Kotlin** menggunakan **TensorFlow Lite** secara offline.

## 3. Sumber dan Karakteristik Dataset
Dataset final berada pada `ml/dataset_lokal_aug/` yang merupakan gabungan dari:
1. **Foto asli kamera smartphone lokal** (biji jagung kuning di atas meja kayu) yang dianotasi di Roboflow (`CornGuard Lokal`) serta diperbanyak dengan augmentasi rotasi (`90°`, `180°`, `270°`) dan penyesuaian pencahayaan.
2. **Dataset tambahan `CornGuard baru`** (anotasi Roboflow berisi variasi biji jagung berkumpul, cacat berjamur/busuk, dan alas terang/abu-abu/putih).

- **Total Gambar**: **`364` gambar** (`.jpg`, setelah pembersihan 3 label kosong)
- **Resolusi Dominan**: `1152×864`, `864×1152`, `1024×1024`, `900×1600`, `1600×900`, `736×736`
- **Total Anotasi Objek**: **`9.988` kotak biji jagung**
  - **`Good` (`0`)**: `6.637` kotak (`6.131` train, `328` val, `178` test)
  - **`Defect` (`1`)**: `3.351` kotak (`2.992` train, `226` val, `133` test)

## 4. Kelas Objek
- `0`: **`Good`** — Biji jagung utuh, sehat, berwarna kuning cerah, tidak pecah/berjamur.
- `1`: **`Defect`** — Biji jagung cacat: pecah, retak, keriput, menghitam, atau berjamur.

## 5. Metode Anotasi
Anotasi dilakukan menggunakan **Roboflow** dalam format **YOLOv8 Object Detection** (bounding box ternormalisasi `<class_id> <cx> <cy> <w> <h>` pada rentang `[0.0, 1.0]`).

## 6. Pembagian Dataset
- **Training**: `329` gambar (`ml/dataset_lokal_aug/images/train/`)
- **Validation**: `23` gambar (`ml/dataset_lokal_aug/images/val/`)
- **Testing**: `12` gambar (`ml/dataset_lokal_aug/images/test/`)
- *Catatan*: Seluruh duplikasi lintas split sudah diaudit (`0` kebocoran *hash* gambar antar `train`, `val`, dan `test`), dan notebook Colab juga menyediakan opsi pembagian grup `70% / 20% / 10%`.

## 7. Preprocessing dan Augmentasi
- **Preprocessing**: *Letterbox resize* ke **`640 × 640`** (menjaga rasio aspek dengan padding abu-abu `RGB 114`) dan normalisasi piksel RGB ke `[0.0, 1.0]` (`/ 255.0f`) di [LetterboxPreprocessor.kt](app/src/main/java/zoya/arimbi/uaskb/ml/LetterboxPreprocessor.kt).
- **Augmentasi**: *Horizontal/Vertical Flip*, *Rotation* (`90°`, `180°`, `270°`), penyesuaian *Brightness/HSV*, *Scaling*, *Translation*, serta *Mosaic Augmentation* bawaan Ultralytics.

## 8. Arsitektur Model (`YOLOv8n`)
Menggunakan **YOLOv8n** (*nano*, ~3,01 juta parameter, 72 layer terfusi) dari Ultralytics yang berbasis arsitektur **CNN** (*C2f* backbone, *SPPF*, dan *PAN/FPN* neck + *decoupled detection head*) dengan *transfer learning* dari bobot `yolov8n.pt`.
- **Input Tensor TFLite**: `[1, 640, 640, 3]` (`float32`, NHWC)
- **Output Tensor TFLite**: `[1, 6, 8400]` (`float32`, `nms=False` — *Non-Maximum Suppression* dijalankan di [YoloV8PostProcessor.kt](app/src/main/java/zoya/arimbi/uaskb/ml/YoloV8PostProcessor.kt))

## 9. Konfigurasi Training
- **Library**: Ultralytics YOLOv8 (`8.3.253`)
- **Konfigurasi**: `epochs=50` (training Colab `cornguard_final` mencapai konvergensi tinggi pada epoch 38, serta `cornguard_lokal_v3` pada lokal CPU), `imgsz=640`, `batch=16` (Colab T4 GPU) / `batch=8` (CPU), optimizer `AdamW`, `patience=20`.

## 10. Hasil Evaluasi Aktual (Model TFLite `yolov8n_corn.tflite` pada Data Test)
Hasil evaluasi langsung `app/src/main/assets/yolov8n_corn.tflite` menggunakan `YOLO(...).val(split="test")` pada **`12` gambar testing (`311` objek biji jagung)**:

| Kelas | Jumlah Objek | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Semua (`all`)** | `311` | **`92,2%`** | **`87,4%`** | **`95,6%`** | **`84,7%`** |
| `Good` (`0`) | `178` | `91,9%` | `89,8%` | `96,0%` | `83,2%` |
| `Defect` (`1`) | `133` | `92,5%` | `85,0%` | `95,1%` | `86,2%` |

- **Confusion Matrix & Kurva Evaluasi**:
  - `Good` benar (`TP`): `161` | `Defect` benar (`TP`): `115` (Akurasi klasifikasi objek terdeteksi `Good` vs `Defect`: **`93,6%`**)
  - Detail lengkap & analisis contoh benar/salah tersedia di [docs/TESTING.md](docs/TESTING.md).

![Confusion Matrix Test](runs/detect/ml/runs/tflite_test_eval/confusion_matrix.png)
![Kurva Precision-Recall](runs/detect/ml/runs/tflite_test_eval/BoxPR_curve.png)
![Kurva Training Loss & Metrik](ml/runs/cornguard_lokal_v3/results.png)

## 11. Contoh Hasil Deteksi
Perbandingan ground-truth dan hasil prediksi aktual model pada data testing:

![Ground Truth Test](runs/detect/ml/runs/tflite_test_eval/val_batch0_labels.jpg)
![Prediksi Test](runs/detect/ml/runs/tflite_test_eval/val_batch0_pred.jpg)

## 12. Cara Menjalankan Google Colab
1. Buka notebook [CornGuard_UAS_KB_v2_1.ipynb](CornGuard_UAS_KB_v2_1.ipynb) di Google Colab (`Runtime -> Change runtime type -> T4 GPU`).
2. Jalankan cell secara berurutan dari **Bagian 1** hingga **Bagian 18** (clone repo, cek dataset & anotasi, training YOLOv8n, evaluasi `test`, upload uji citra baru, export TFLite, dan uji kesetaraan PyTorch vs TFLite).

## 13. Cara Menjalankan Aplikasi Android
1. Buka folder proyek di **Android Studio** (atau gunakan CLI Gradle dengan JDK 11+ / JBR).
2. Pastikan model berada di `app/src/main/assets/yolov8n_corn.tflite` (sudah tersedia di repo).
3. Jalankan unit test dan build APK:
   ```powershell
   .\gradlew.bat testDebugUnitTest assembleDebug
   ```
4. Install [app-debug.apk](app/build/outputs/apk/debug/app-debug.apk) ke HP Android (`minSdk 31`), lalu gunakan **Ambil Foto** (CameraX) atau **Galeri** untuk memeriksa kualitas biji jagung.

## 14. Inovasi Project
- **Deteksi multi-biji dalam 1 frame** (*Object Detection*) dibandingkan klasifikasi 1 gambar penuh.
- **Identifikasi langsung 2 kelas (`Good` vs `Defect`)** dengan kotak warna kontras (`#2E7D32` hijau / `#C62828` merah) dan label ringkas (`L` / `TL`) untuk tampilan padat.
- **Penghitungan otomatis & keputusan kelayakan batch (`>= 80,0%` Layak)**.
- **Inferensi 100% offline di Android** menggunakan **YOLOv8n TFLite** (ringan, tanpa koneksi internet, aman privasi).
- **Dukungan arsitektur *SAHI-lite 2x2 Tiling*** di layer ML ([TileSplitter.kt](app/src/main/java/zoya/arimbi/uaskb/ml/TileSplitter.kt)) untuk skenario biji berukuran sangat kecil.

## 15. Keterbatasan & Rencana Pengembangan
- **Keterbatasan**:
  - Sensitivitas terhadap *domain shift* (perbedaan varietas jagung, pencahayaan sangat menyilaukan/pantulan meja mengkilap, atau latar yang belum ada di data latih).
  - Biji yang menumpuk berlapis-lapis dapat saling menutupi sehingga menurunkan akurasi hitung.
- **Rencana Pengembangan**:
  - Menambah variasi foto kamera HP asli dari berbagai varietas jagung lokal dan kondisi pencahayaan.
  - Menambahkan kelas cacat spesifik (`Berjamur`, `Pecah`, `Benda Asing`) serta ekspor riwayat pemeriksaan ke CSV/PDF.

## 16. Dokumentasi Teknis
- [Dokumen Hasil Pengujian (`docs/TESTING.md`)](docs/TESTING.md)
- [Product Requirements Document (`docs/PRD.md`)](docs/PRD.md)
- [System Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [ML Training & Export Guide (`ml/README.md`)](ml/README.md)
