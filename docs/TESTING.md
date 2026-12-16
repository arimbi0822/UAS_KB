# Dokumen Hasil Pengujian — CornGuard (YOLOv8n + Android TFLite)

## 1. Pengujian Model TFLite (`app/src/main/assets/yolov8n_corn.tflite`) pada Data Testing

Evaluasi dijalankan menggunakan `YOLO("app/src/main/assets/yolov8n_corn.tflite", task="detect").val(data="ml/dataset_lokal_aug.yaml", split="test", imgsz=640)` pada **`12` gambar test (`311` objek biji jagung)** yang terpisah dari data training.

### Metrik Evaluasi Aktual
| Kelas | Gambar | Objek | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Semua (`all`)** | `12` | `311` | **`0,922` (`92,2%`)** | **`0,874` (`87,4%`)** | **`0,956` (`95,6%`)** | **`0,847` (`84,7%`)** |
| `Good` (`0`) | `9` | `178` | `0,919` (`91,9%`) | `0,898` (`89,8%`) | `0,960` (`96,0%`) | `0,832` (`83,2%`) |
| `Defect` (`1`) | `9` | `133` | `0,925` (`92,5%`) | `0,850` (`85,0%`) | `0,951` (`95,1%`) | `0,862` (`86,2%`) |

### Ringkasan Confusion Matrix (`runs/detect/ml/runs/tflite_test_eval/confusion_matrix.png`)
- **Benar `Good` (`TP`)**: `161`
- **Benar `Defect` (`TP`)**: `115`
- **`Good` salah diprediksi `Defect`**: `11`
- **`Defect` salah diprediksi `Good`**: `8`
- **Objek tidak terdeteksi (`FN`)**: `6` `Good`, `10` `Defect`
- **Deteksi latar palsu (`FP`)**: `18` `Good`, `23` `Defect`
- **Akurasi klasifikasi pada objek terdeteksi**: `(161 + 115) / (161 + 8 + 11 + 115) = 276 / 295 = 93,6%`

### Analisis Contoh Deteksi Benar & Salah
- **Deteksi Benar**: Pada foto dengan biji jagung tersebar (`val_batch0_pred.jpg`), biji kuning utuh terdeteksi akurat sebagai `Good` (`0,85–0,98`) dan biji pecah/menghitam terdeteksi sebagai `Defect` (`0,80–0,98`).
- **Deteksi Salah / Terlewat**: Kesalahan terjadi terutama pada biji yang berada di tepi frame atau saling berhimpitan rapat, serta biji cacat dengan retakan kecil di sisi bawah yang terlihat mirip biji utuh.

---

## 2. Pengujian Kontrak Tensor & Inferensi TFLite
- **Input Tensor**: `[1, 640, 640, 3]` (`float32`, NHWC, RGB ternormalisasi `[0.0, 1.0]`)
- **Output Tensor**: `[1, 6, 8400]` (`float32`, format `[cx, cy, w, h, score_good, score_defect]`)
- **Waktu Inferensi Rata-rata (CPU Laptop / XNNPACK)**: `132,4 ms` per gambar (`preprocess 3,6 ms`, `postprocess 3,9 ms`).

---

## 3. Pengujian Aplikasi Android (Unit Test & Build APK)
- **Unit Test JVM (`.\gradlew.bat testDebugUnitTest`)**: `13` test (`BatchQualityEvaluatorTest`, `LetterboxPreprocessorTest`, `TileSplitterTest`, `YoloV8PostProcessorTest`, `ExampleUnitTest`) — **100% PASS**.
- **Build APK (`.\gradlew.bat assembleDebug`)**: **BUILD SUCCESSFUL**, menghasilkan `app/build/outputs/apk/debug/app-debug.apk`.
- **Fitur Terverifikasi di Perangkat Android**:
  - Input Kamera (CameraX) dan Galeri (`PickVisualMedia`).
  - Rendering *bounding box* hijau (`Layak` / `L`) & merah (`Tidak Layak` / `TL`) + skor confidence.
  - Perhitungan jumlah `Layak`, `Tidak Layak`, `Total`, `Layak %`, dan badge `LAYAK (Batch Memenuhi Syarat)` / `TIDAK LAYAK`.
