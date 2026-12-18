# ECG-analyzer
# Multi-Label 12-Lead ECG Arrhythmia Classification (1D-CNN Ensemble)

Exporecerca Jove kapsamında geliştirilen, 12 derivasyonlu EKG sinyallerinden çok etiketli (multi-label) aritmi ve dalga/segment sınıflandırması yapan PyTorch tabanlı 1D-CNN ensemble projesi.

**Yazarlar:** Ahmed Furkan Kadan, Yakuphan Öncü  
**Kurum:** Teknopark İstanbul Mesleki ve Teknik Anadolu Lisesi, Türkiye

---

## Öne Çıkan Özellikler

* **Ağırlıklı 1D-CNN Ensemble:** `EfficientNetB0` (0.40), `MobileNetV3` (0.35) ve `MnasNetA1` (0.25) modellerinin olasılık çıktılarının birleştirilmesi.
* **11 Sınıflı Çok Etiketli Yapı:** Tek kayıtta birden fazla bulgunun aynı anda tespit edilebilmesi için sınıf bazlı bağımsız eşik kalibrasyonu (`.npy` eşik dosyaları).
* **Ön İşleme ve Görselleştirme:** `clean.py` ile sinyal filtreleme/temizleme, `dataset.py` ile veri yükleme, `train.py` ile eğitim, `D_inf_multilabel.py` ile çıkarım ve `gradcam.py` ile Grad-CAM tabanlı açıklanabilirlik.

---

## Gerekli Kütüphaneler

Proje Python 3.12 / 3.14 ve CUDA destekli PyTorch ortamında (örneğin `torch-2.14.1+cu130`, NVIDIA RTX 4050 ile test edilmiştir) çalışacak şekilde yapılandırılmıştır.

### Temel Kütüphaneler
* **`torch` (PyTorch):** 1D-CNN mimarileri, eğitim döngüsü (`train.py`), GPU/CUDA çıkarımı ve model ağırlıklarının yüklenmesi.
* **`numpy`:** `.npy` temiz sinyal dizilerinin, eşik vektörlerinin okunması ve vektör işlemleri.
* **`pandas`:** `liste_multilabel.csv` etiket haritasının okunması ve satır bazlı işlenmesi.
* **`scikit-learn`:** Label accuracy, exact match, sample-wise Jaccard, precision, recall ve Macro F1 metrikleri.

### Sinyal İşleme ve Yardımcı Kütüphaneler
* **`scipy`:** `clean.py` içinde bant geçiren (bandpass) filtreleme ve sinyal ön işleme adımları.
* **`matplotlib`:** `gradcam.py` ile ısı haritalarının ve grafik çıktılarının görselleştirilmesi.
* **`wfdb`:** Ham PhysioNet (`.mat`/`.hea`) kayıtlarıyla çalışıldığında okuma desteği (isteğe bağlı).

Kurulum için:

```bash
pip install torch numpy pandas scikit-learn scipy matplotlib
```

