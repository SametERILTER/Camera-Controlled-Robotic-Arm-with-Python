# Kameradan Kol Eklemi Tespiti ile 3D Robot Kol Kontrolü

Derin Öğrenme dersi dönem projesi olarak hazırlanan bu çalışmada, hazır iskelet kütüphaneleri (MediaPipe, OpenPose vb.) kullanılmadan, kendi eğittiğimiz CNN modelleriyle kamera görüntüsünden insan kol eklemleri (Omuz, Dirsek, Bilek) ve el durumu (Açık El / Yumruk) tespit edilmektedir. Elde edilen koordinatlar 2 boyutlu ters kinematik hesaplamalarından geçirilerek MuJoCo 3D fizik motorundaki 4 eksenli robot kolu gerçek zamanlı olarak kontrol etmektedir.

![Canlı Demo Önizlemesi](outputs/canli_demo_preview.png)

## Projenin Amacı ve Çalışma Mantığı

Sistem uçtan uca dört ana aşamadan oluşur:

1. **Kol Eklemi Tespiti (CNN):** Kameradaki mavi çerçeve içinden alınan görüntü `256x256` boyutuna getirilir ve eğitilen Encoder-Decoder Heatmap CNN modeline verilir. Model omuz, dirsek ve bilek noktalarını piksel koordinatı olarak çıkarır.
2. **El Durumu Tespiti (Kıskaç Kontrolü):** Bulunan dirsek ve bilek noktaları kullanılarak el bölgesi (`96x96`) otomatik kırpılır. İkinci bir hafif CNN sınıflandırıcı elin açık mı yoksa yumruk mu olduğunu anlayarak robotun kıskacını açıp kapatır.
3. **Ters Kinematik ve Titreme Filtresi:** Elde edilen 2D noktalardan bileğin sağ-sol konumu taban dönüşüne, yüksekliği ve kol açıklığı ise 2-eklem düzlemsel ters kinematik ile omuz ve dirsek açılarına çevrilir. Kareler arası titremeyi azaltmak için EMA filtresi (`0.7 * eski + 0.3 * tahmin`) uygulanır.
4. **3D Fizik Simülasyonu (Sim-to-Real):** Hesaplanan açılar MuJoCo sahnesindeki robot kola gönderilir. Kontrolcü sınıfı (`RobotArmController`) `MODE="SIM"` veya `MODE="ARDUINO"` seçeneğiyle gerçek seri port haberleşmesine de hazır yapıdadır.

## Veri Seti ve Ön İşleme

Kol eklemi tespiti için **MPII Human Pose** veri seti kullanılmıştır. Ham fotoğraflarda birden fazla kişi ve geniş arka planlar bulunduğu için eğitim öncesinde `scripts/preprocess_mpii.py` ile ön işleme yapılmıştır:

- `.mat` etiket dosyasından `Omuz`, `Dirsek` ve `Bilek` eklemlerinin üçü de görünür (`is_visible == 1`) olan kişiler filtrelenmiştir.
- Sol kol örnekleri yatay aynalanarak tüm veri tek anatomik standartta toplanmıştır.
- Her kişi üst gövdesini kapsayacak şekilde `256x256` kare formatında kırpılmıştır.
- Aynı videodan gelen kareler aynı grupta tutularak veri sızıntısı olmadan ayrım yapılmıştır: **28.389 Eğitim**, **3.567 Doğrulama**, **3.737 Test** (toplam **35.693** örnek).

![MPII Veri Ön İşleme](outputs/preprocessing_showcase.png)

Kıskaç kontrolü için ise kameradan toplanan **928 Açık El** ve **927 Yumruk** (toplam **1.855** adet `96x96`) görüntüsünden oluşan veri seti kullanılmıştır.

## Kullanılan Modeller ve Karşılaştırma Sonuçları

Kol eklemi tespiti için iki farklı CNN yaklaşımı aynı veri seti üzerinde eğitilip karşılaştırılmıştır:

| Model | Mimari | Çıktı Türü | PCK@0.2 (%) | PCK@0.5 (%) | PCK@15px (%) | Ortalama Hata (MAE) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Model 1 (Baseline)** | MobileNetV2 + FC Regresyon | Doğrudan `(x, y)` koordinatları | %70.27 | %95.37 | %82.13 | 11.13 px |
| **Model 2 (Önerilen)** | ResNet18 Encoder + 3x Deconv | `3 x 64 x 64` 2D Isı Haritası | **%84.56** | %95.05 | **%89.58** | **8.57 px** |

Encoder-Decoder Heatmap modeli, eklemleri doğrudan koordinat yerine uzamsal olasılık haritası üzerinden bulduğu için özellikle hassas eşik değerinde (`PCK@0.2`) Baseline modele göre 14.29 puan daha yüksek başarı sağlamıştır.

![Model Eğitim ve Karşılaştırma Grafikleri](outputs/training_curves_comparison.png)

![Test Seti Tahmin ve Isı Haritası Örnekleri](outputs/test_predictions_comparison.png)

El durumu sınıflandırıcısı (`HandGripperCNN`, MobileNetV2 tabanlı) doğrulama setinde **%100.0 Accuracy** ve **%100.0 F1-Skoru** elde etmiştir.

![El CNN Değerlendirme Sonuçları](outputs/hand_cnn_evaluation.png)

## Klasör Yapısı

```text
DerinOgrenmeProje/
├── assets/
│   └── robot_arm_scene.xml         # 4 eksen + kıskaçlı robot kol, küpler ve yeşil hedef sepeti
├── scripts/
│   ├── preprocess_mpii.py          # MPII 256x256 kırpma ve görünürlük filtreleme
│   ├── collect_hand_data.py        # Kameradan açık el / yumruk veri toplama aracı
│   └── train_hand_cnn.py           # El durumu sınıflandırıcı eğitimi
├── src/
│   ├── data/mpii_dataset.py        # PyTorch Dataset, veri çoğaltma ve Gauss ısı haritası üretimi
│   ├── models/
│   │   ├── baseline_cnn.py         # Model 1: Doğrudan koordinat regresyon CNN
│   │   ├── heatmap_cnn.py          # Model 2: ResNet18 + Deconv ısı haritası CNN
│   │   ├── hand_cnn.py             # El ROI kesimi ve Açık/Yumruk CNN
│   │   ├── metrics.py              # PCK ve MAE hesaplamaları
│   │   └── predictor.py            # Canlı kamera GPU çıkarım sınıfı
│   └── simulation/
│       ├── arm_controller.py       # MuJoCo ve Arduino (pyserial) kontrol sınıfı
│       └── kinematics.py           # 2B Ters Kinematik ve EMA filtresi
├── outputs/                        # Eğitilmiş modeller (.pth), grafikler ve önizlemeler
├── train.py                        # Kol modellerinin eğitimi ve karşılaştırma çıktıları
├── sim_test.py                     # Kamerasız 3D simülasyon ve fizik testi
├── canli_demo.py                   # Ana canlı kamera + 3D robot kol uygulaması
└── requirements.txt                # Gerekli Python kütüphaneleri
```

## Kurulum ve Çalıştırma

Proje sanal ortamı (`.venv`) içinde bağımlılıklar kuruludur. Sıfırdan kurulum için:

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 1. Canlı Kamera + 3D Robot Kol Demosunu Başlatma

Klasördeki `baslat_canli_demo.bat` dosyasına çift tıklayabilir veya terminalden çalıştırabilirsiniz:

```powershell
.\.venv\Scripts\python.exe canli_demo.py
```

**Canlı Demo Kısayolları:**
- `C`: Canlı CNN modunu açar
- `A`: Sağ / Sol kol yönünü (`AUTO`, `R`, `L`) değiştirir
- `G`: El kıskaç CNN kontrolünü açıp kapatır
- `V`: Modelin odaklandığı 2D ısı haritasını kamera üstünde gösterir
- `H`: Ters ışık / gölge dengelemeyi (CLAHE) açıp kapatır
- `E`: EMA titreme önleme filtresini açıp kapatır
- `+` / `-`: Algılama karesini büyütüp küçültür
- `SPACE`: Kıskacı manuel açıp kapatır
- `R`: Sahneyi ve küpleri başlangıç konumuna sıfırlar
- `M`: Fare ile test iskeleti moduna geçer
- `Q` / `ESC`: Çıkış

### 2. Sadece 3D Simülasyon Testi (Kamerasız)

`baslat_simulasyon.bat` dosyasıyla veya terminalden çalıştırılabilir:

```powershell
.\.venv\Scripts\python.exe sim_test.py
```

![3D Simülasyon Küp İtme Testi](outputs/sim_push_preview.png)

### 3. Modelleri Yeniden Eğitmek İçin

- Kol modelleri (MPII): `egitimi_baslat.bat` (veya `.\.venv\Scripts\python.exe train.py --model both --epochs 20 --batch-size 48 --workers 0`)
- El kıskaç verisi ve eğitimi: sırasıyla `el_verisi_topla.bat` ve `el_modeli_egit.bat`
