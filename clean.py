import wfdb
import numpy as np
import os
from scipy.signal import butter, filtfilt

# --- ADIM 1: Filtre Fonksiyonu ---
def bandpass_filter(data, lowcut=0.5, highcut=45.0, fs=500, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

# --- ADIM 2: Klasör Yollarını Ayarla ---
kaynak_klasor = "D:/WFDBRecords"
hedef_klasor = "C:/Users/AFK/Desktop/temiz"

if not os.path.exists(hedef_klasor):
    os.makedirs(hedef_klasor)
    print(f"Klasör oluşturuldu: {hedef_klasor}")

# --- ADIM 3: Tüm Dosyaları Tara ve İşle ---
dosya_bilgileri = []
for root, dirs, files in os.walk(kaynak_klasor):
    for file in files:
        if file.endswith('.hea'):
            base_name = file.replace('.hea', '')
            tam_yol_base = os.path.join(root, base_name)
            dosya_bilgileri.append((tam_yol_base, base_name))

print(f"Toplam {len(dosya_bilgileri)} dosya bulundu. İşlem başlıyor...")

# --- ADIM 4: Döngü ve Kayıt ---
for tam_yol, dosya_adi in dosya_bilgileri:
    try:
        # 1. Veriyi Oku
        record = wfdb.rdrecord(tam_yol)
        ham_sinyal = record.p_signal   
        
        # 2. Temizle (Filtrele)
        # ham_sinyal ile aynı boyutta boş bir matris oluşturuyoruz
        temiz_sinyal = np.zeros_like(ham_sinyal)
        
        # 12 kanalın her birini tek tek filtrele
        for i in range(ham_sinyal.shape[1]): # Sütun sayısı kadar (genelde 12)
            temiz_sinyal[:, i] = bandpass_filter(ham_sinyal[:, i])
            
        # 3. Yeni Klasöre Kaydet
        yeni_kayit_yolu = os.path.join(hedef_klasor, dosya_adi + "_temiz.npy")
        np.save(yeni_kayit_yolu, temiz_sinyal)
        
        print(f"Başarılı: {dosya_adi}")

    except Exception as e:
        print(f"Hata oluştu ({dosya_adi}): {e}")

print("\n--- TÜM İŞLEMLER TAMAMLANDI ---")