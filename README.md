# Bir Veri Kümesi, Üç Problem: Sınıflandırma, Regresyon ve Kümeleme

**BMM4111 Makine Öğrenmesi – Dönem Ödevi**
Balıkesir Üniversitesi, Bilgisayar Mühendisliği Bölümü
Öğrenci: Ahmet İlker Kahraman

Bu depo, aynı e-ticaret müşteri veri kümesi üzerinde üç farklı makine öğrenmesi problemini çözen kodu içerir:

| Problem | Hedef | Birincil metrik | En iyi model (test) |
|---|---|---|---|
| Sınıflandırma | `Churn` (müşteri kaybı, 0/1) | F1 | XGBoost – F1 = 0.92 |
| Regresyon | `CashbackAmount` (sürekli) | RMSE | XGBoost – RMSE = 8.09, R² = 0.97 |
| Kümeleme | Etiketsiz müşteri segmentleri | Silhouette, dirsek, dendrogram | K-Means, k = 3 |

## Veri kümesi

- **Ad:** E-Commerce Customer Churn Analysis and Prediction
- **Kaynak:** Kaggle – https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction
- **Dosya:** `E Commerce Dataset.xlsx`, sayfa adı `E Comm`
- **Boyut:** 5630 gözlem, 20 sütun

Veri dosyası depoda yoksa Kaggle'dan indirip kodla aynı klasöre koyun.

## Depo içeriği

| Dosya | Açıklama |
|---|---|
| `main.py` | Tüm akış: veri tanıma, ön işleme, sınıflandırma, regresyon ve kümeleme |
| `E Commerce Dataset.xlsx` | Veri kümesi |
| `README.md` | Bu dosya |

## Kurulum

Python 3.10 veya üzeri önerilir.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost shap scipy openpyxl
```

## Çalıştırma

1. Depoyu indirin veya klonlayın:
   ```bash
   git clone https://github.com/ahmetilkr/Machine_Learning_Project.git
   cd Machine_Learning_Project
   ```
2. `main.py` içindeki veri yolunun veri dosyasını gösterdiğinden emin olun:
   ```python
   dff = pd.read_excel("E Commerce Dataset.xlsx", sheet_name="E Comm")
   ```
3. Çalıştırın:
   ```bash
   python main.py
   ```

Kod, sonuç tablolarını konsola yazar ve grafikleri ekranda gösterir. GridSearchCV ve SHAP adımları nedeniyle çalışma süresi bilgisayara göre birkaç dakika sürebilir. Tüm rastgele işlemler `random_state=17` ile sabitlenmiştir, sonuçlar tekrar üretilebilir.

**Google Colab'da çalıştırmak için:** Yeni bir defter açın, veri dosyasını sol paneldeki Dosyalar bölümüne yükleyin, `main.py` içeriğini bir hücreye yapıştırıp çalıştırın (`shap` ve `xgboost` Colab'da yoksa önce `!pip install shap xgboost`).

## Yöntem özeti

### Deney tasarımı ve veri sızıntısının önlenmesi
- Veri, **her şeyden önce** %80 eğitim / %20 test olarak ayrılır (`Churn`'e göre stratified, `random_state=17`).
- Eksik değer doldurma (medyan), aykırı değer sınırları (IQR, %5–%95), log dönüşümü seçimi, etiket/one-hot kodlama ve `StandardScaler` **yalnızca eğitim verisinden öğrenilir**, test verisine sadece uygulanır.
- `CustomerID` bilgi taşımadığı için çıkarılır.
- Görevler arası sızıntı: regresyon hedefi `CashbackAmount` ve ondan türetilen değişkenler sınıflandırmada kullanılmaz; `Churn` ve ondan türetilen değişkenler regresyon ve kümelemede kullanılmaz.
- Model ve hiperparametre seçimi yalnızca eğitim verisinde 5 katlı çapraz doğrulama ile yapılır; test seti sadece en sonda bir kez kullanılır.

### Sınıflandırma (`Churn`)
- Modeller: Lojistik Regresyon, KNN, SVC, Karar Ağacı, Random Forest, AdaBoost, Gradient Boosting, XGBoost ve yapay sinir ağı (MLP).
- Baseline: `DummyClassifier` (çoğunluk sınıfı).
- Random Forest, XGBoost ve ANN için GridSearchCV ile hiperparametre araması yapılır.
- Karar eşiği, eğitim verisinde `cross_val_predict` ile incelenir; belirgin kazanç sağlanmadığı için tüm modellerde 0.5 kullanılmıştır.
- Karmaşıklık matrisleri ve SHAP ile model yorumlama.

### Regresyon (`CashbackAmount`)
- Aynı model ailesinin regresyon sürümleri ve yapay sinir ağı (MLPRegressor).
- Baseline: `DummyRegressor` (ortalama).
- Metrikler: MAE, MSE, RMSE, R². Eğitim ve test sonuçları birlikte verilir. Hedefte sıfıra yakın değerler olduğu için MAPE kullanılmamıştır.
- Gerçek–tahmin grafikleri ve SHAP analizi.

### Kümeleme
- Ölçeklenmiş özelliklerle K-Means ve hiyerarşik kümeleme (Ward).
- Küme sayısı dirsek yöntemi, silhouette skoru ve dendrogram ile seçilmiştir: **k = 3**.
- İki yöntemin uyumu Adjusted Rand Index ile karşılaştırılır; kümeler değişken ortalamaları ve churn oranlarıyla yorumlanır.

## Sonuçlar

**Sınıflandırma (test seti)**

| Model | F1 |
|---|---|
| XGBoost | 0.9215 |
| Random Forest | 0.8957 |
| ANN (MLP) | 0.8413 |
| Baseline | 0.0000 (accuracy 0.8313) |

**Regresyon (test seti)**

| Model | RMSE |
|---|---|
| XGBoost | 8.09 (R² = 0.969) |
| Random Forest | 8.96 |
| ANN (MLP) | 14.44 |
| Baseline | 46.21 |

**Kümeleme (k = 3):** küme büyüklükleri 938 / 1770 / 1796, K-Means silhouette 0.126, hiyerarşik kümeleme silhouette 0.083, ARI 0.42.

Ayrıntılı yorumlar ve tüm grafikler el yazısı raporda ve ek şekillerde yer almaktadır.
