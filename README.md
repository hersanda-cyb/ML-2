<div align="center">

# 🎯 ML-2: Deteksi Objek, Transfer Learning, dan Pengenalan Wajah

**Dari melatih Faster R-CNN, menjadikannya API, sampai mengenali wajah lewat webcam.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)

<img src="assets/demo-deteksi.jpg" alt="Hasil deteksi orang (merah) dan sepeda (hijau)" width="850">

<sub>Hasil deteksi model Lab 1 pada gambar validasi Pascal VOC 2012</sub>

</div>

## ✨ Isi proyek

| Lab | Yang dibuat | Teknologi |
|---|---|---|
| 🚲 **Lab 1** | Fine-tuning Faster R-CNN untuk mendeteksi orang dan sepeda | PyTorch, Pascal VOC 2012 |
| 🌐 **Lab 2** | API deteksi objek dan aplikasi desktop-nya | FastAPI, Tkinter |
| 🙂 **Lab 3** | Pengenalan wajah dari foto atau webcam | InsightFace, OpenCV |

Ada juga tiga analisis: ResNet-18 vs EfficientNet-B0, linear probing vs full fine-tuning, dan detection head yang memprediksi orientasi objek.

## 📊 Hasil Lab 1

Faster R-CNN dilatih 5 epoch dengan 500 gambar (400 latih, 100 validasi) dan mencapai **mAP@0.5 sekitar 0,77** di epoch ke-2. Setelah itu mAP sedikit turun walaupun loss latih terus mengecil, tanda awal overfitting.

![Grafik loss dan mAP](files/lab1_fasterrcnn_results.png)

> [!NOTE]
> Grafik ini dari versi kode sebelumnya. Versi sekarang memakai rumus AP standar VOC dan menyimpan model dari epoch terbaik, jadi angkanya bisa sedikit berbeda kalau dilatih ulang.

## ⚙️ Alur Lab 2

```mermaid
flowchart LR
    A[Aplikasi desktop<br/>Tkinter] -->|kirim gambar| B[API<br/>FastAPI]
    B --> C[Faster R-CNN<br/>COCO]
    C --> B
    B -->|kotak, label, skor| A
```

## 🚀 Coba sendiri

```bash
git clone https://github.com/hersanda-cyb/ML-2.git
cd ML-2
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cd files
```

**Lab 1: latih model deteksi**

```bash
python 06_lab1_faster_rcnn.py
```

**Lab 2: API dan aplikasi desktop**

```bash
uvicorn lab2_server:app --port 8000     # terminal 1
python lab2_gui.py                      # terminal 2
```

API bisa dicoba juga lewat browser di http://localhost:8000/docs.

**Lab 3: pengenalan wajah**

```bash
python 08_lab3_face_recognition.py
```

Isi dulu `files/known_faces/<nama>/` dengan foto. Panduan lengkap semua script ada di [`files/README.md`](files/README.md).

<details>
<summary><b>Menjalankan analisis</b></summary>

<br>

| Perintah | Isi |
|---|---|
| `python 03_analysis_A1_backbone_compare.py` | Parameter, FLOPs, dan latensi dua backbone |
| `python 04_analysis_A2_freezing_compare.py` | Linear probing vs full fine-tuning |
| `python 05_analysis_A3_detection_head_orientation.py` | Detection head dengan prediksi orientasi |

Lab 1 dan analisis A2 mengunduh Pascal VOC 2012 (sekitar 2 GB) sekali saja.

</details>

## 🔒 Privasi

Foto wajah dan `face_db.pkl` adalah data biometrik, jadi keduanya sengaja tidak disertakan di repo ini. Gunakan hanya foto orang yang sudah memberi izin.

Sistem di Lab 3 dibuat untuk belajar dan belum punya deteksi *liveness*, jadi bisa tertipu foto cetak. Jangan dipakai untuk keamanan sungguhan.

---

<div align="center">

Proyek praktikum Machine Learning oleh [**@hersanda-cyb**](https://github.com/hersanda-cyb)

</div>
