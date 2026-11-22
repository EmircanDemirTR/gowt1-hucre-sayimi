# Fluo-N2DH-GOWT1 hücre sayımı

Sayısal Görüntü İşleme ara sınav projesi. Floresan mikroskop görüntülerindeki çekirdekleri klasik yöntemlerle ayırıp kare başına sayıyorum.

## Çalıştırma

1. [CTC eğitim arşivini](https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip) açıp `Fluo-N2DH-GOWT1/` klasörünü `main.ipynb` ile aynı dizine yerleştir.
2. Python 3.12 sanal ortamını etkinleştir ve `python -m pip install -r requirements.txt` çalıştır.
3. `python -m jupyterlab` ile önce [main.ipynb](main.ipynb), sonra [development.ipynb](development.ipynb) dosyasındaki hücreleri çalıştır. İlki veri seçimi ve baseline, ikincisi geliştirme deneyleri için.

Kareleri seçen kodu tek başına çalıştırmak için `python frame_selection.py` kullanılabilir. Seed, öğrenci numarasının son beş hanesine 2026 eklenerek hesaplandı (`09006 + 2026 = 11032`). Sekans 01'den 10 geliştirme ve 5 doğrulama karesi, Sekans 02'den üç ardışık beşli test bloğu seçildi. Beş karelik boşluk, iki uç kare arasında kalan beş kare olarak uygulandı.

## Çıktılar

- `selected_frames.csv` — 30 karenin dosya adı, indeksi, grubu, test bloğu ve seed.
- `reference_counts.csv` — geliştirme ve doğrulama için pozitif TRA kimliği sayıları.
- `baseline_results.csv` — Otsu, 8 komşuluk ve sabit 50 piksel² minimum alanla elde edilen sayımlar, kaçan ve bölünen TRA işaretleri ile işaretsiz bileşen sayıları.
- `experiments.csv` — alan, yoğunluk, filtre, eşikleme ve morfoloji deneyleri. Her satırda ayarlar, kontrol deneyi ve geliştirme metrikleri var.
- `development_results.csv` — her deney için 10 karenin sayımı ve TRA örtüşme sonuçları.
- `fixed_threshold_sweep.csv` — Gaussian 5×5 sonrasında farklı maske üreten sabit eşik adaylarının sonuçları.
- `candidate_pipelines.json` — doğrulamaya girecek üç adayın ayarları.
- `outputs/` — yerelde üretilen görüntüler, histogramlar ve baseline alan denemelerinin kısa tablosu.

Test referansları, nihai pipeline ve test tahminleri GitHub'a ayrı bir commit ile kaydedildikten sonra açılacak.

Veri kaynağı [Cell Tracking Challenge](https://celltrackingchallenge.net/2d-datasets/). Veri setinin tanımı için [Maška vd., Nature Methods, 2023](https://doi.org/10.1038/s41592-023-01879-y).
