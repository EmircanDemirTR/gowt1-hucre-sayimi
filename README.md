# Fluo-N2DH-GOWT1 hücre sayımı

Sayısal Görüntü İşleme ara sınav projesi. Floresan mikroskop görüntülerindeki çekirdekleri klasik yöntemlerle ayırıp kare başına sayıyorum.

## Çalıştırma

1. [CTC eğitim arşivini](https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip) açıp `Fluo-N2DH-GOWT1/` klasörünü `main.ipynb` ile aynı dizine yerleştir.
2. Python 3.12 sanal ortamını etkinleştir ve `python -m pip install -r requirements.txt` çalıştır.
3. `python -m jupyterlab` ile [main.ipynb](main.ipynb), [development.ipynb](development.ipynb) ve [validation.ipynb](validation.ipynb) sırasını izle. Son notebook beş doğrulama karesini karşılaştırır ve test tahminlerini kilitler.

Kareleri seçen kodu tek başına çalıştırmak için `python frame_selection.py` kullanılabilir. Seed, öğrenci numarasının son beş hanesine 2026 eklenerek hesaplandı (`09006 + 2026 = 11032`). Sekans 01'den 10 geliştirme ve 5 doğrulama karesi, Sekans 02'den üç ardışık beşli test bloğu seçildi. Beş karelik boşluk, iki uç kare arasında kalan beş kare olarak uygulandı.

## Nihai pipeline

E67 sırasıyla CLAHE (clip limit 2,0, 8×8 tile), Gaussian 5×5, adaptif Gaussian eşik (151×151, C = −8) ve 5×5 eliptik closing uygular. Son maskede 8 komşulukla etiketlenen en az 50 piksel² alanlı bileşenleri sayar.

Test değerlendirmesinden önce `python evaluation.py` ile yayımlanmış kilit ve 15 karenin iki sayımı doğrulanabilir. Bu kontrol yalnız ham test görüntülerini okur.

## Çıktılar

- `selected_frames.csv` — 30 karenin dosya adı, indeksi, grubu, test bloğu ve seed.
- `reference_counts.csv` — geliştirme ve doğrulama için pozitif TRA kimliği sayıları.
- `baseline_results.csv` — Otsu, 8 komşuluk ve sabit 50 piksel² minimum alanla elde edilen sayımlar, kaçan ve bölünen TRA işaretleri ile işaretsiz bileşen sayıları.
- `experiments.csv` — alan, yoğunluk, filtre, eşikleme ve morfoloji deneyleri. Her satırda ayarlar, kontrol deneyi, sayım hatası ve bulunan TRA işareti sayısı var.
- `development_results.csv` — her deney için 10 karenin sayımı ve TRA örtüşme sonuçları.
- `fixed_threshold_sweep.csv` — Gaussian 5×5 sonrasında farklı maske üreten eşiklerin sayım hatası. En düşük MAE'ye 0,5 içinde kalan eşiklerde TRA örtüşmesi de ölçülür.
- `candidate_pipelines.json` — geliştirme MAE'si ve TRA örtüşmesine göre belirlenen üç adayın ayarları.
- `validation_results.csv` — üç adayın doğrulama MAE, RMSE ve işlem süreleriyle nihai seçim.
- `final_pipeline.json` — seçilen yöntemin ve E03 baseline'ın kilitli ayarları, ilgili dosyaların SHA-256 özetleri.
- `test_predictions_locked.csv` — 15 test karesinin iki yöntemle sayım tahminleri ve işlem süreleri.
- `outputs/` — yerel görseller, baseline alan denemeleri ve ölçülen ortalama işlem süreleri.

Test referansları, nihai pipeline ve test tahminleri GitHub'a ayrı bir commit ile kaydedildikten sonra açılacak.

Veri kaynağı [Cell Tracking Challenge](https://celltrackingchallenge.net/2d-datasets/). Veri setinin tanımı için [Maška vd., Nature Methods, 2023](https://doi.org/10.1038/s41592-023-01879-y).
