# Fluo-N2DH-GOWT1 hücre sayımı

Sayısal Görüntü İşleme ara sınav projesi. Floresan mikroskop görüntülerindeki çekirdekleri klasik yöntemlerle ayırıp kare başına sayıyorum.

**Teknik rapor:** [Goruntu_Isleme_Teknik_Rapor_Emircan_Demir.pdf](rapor/Goruntu_Isleme_Teknik_Rapor_Emircan_Demir.pdf). STIX'e yüklenen PDF ile aynı dosya.

## Çalıştırma

1. [CTC eğitim arşivini](https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip) açıp `Fluo-N2DH-GOWT1/` klasörünü `main.ipynb` ile aynı dizine yerleştir.
2. Python 3.12 sanal ortamını etkinleştir ve `python -m pip install -r requirements.txt` çalıştır.
3. `python -m jupyterlab` ile [main.ipynb](main.ipynb), [development.ipynb](development.ipynb), [validation.ipynb](validation.ipynb) ve [test_evaluation.ipynb](test_evaluation.ipynb) sırasını izle. Doğrulama notebook'u üç adayı karşılaştırır. Test notebook'u yayımlanmış kilidi ve sayımları doğruladıktan sonra TRA referanslarını okur.
4. Birim testleri için depo kökünde `python -m unittest discover -s tests` çalıştır.

Kareleri seçen kodu tek başına çalıştırmak için `python frame_selection.py` kullanılabilir. Seed, öğrenci numarasının son beş hanesine 2026 eklenerek hesaplandı (`09006 + 2026 = 11032`). Sekans 01'den 10 geliştirme ve 5 doğrulama karesi, Sekans 02'den üç ardışık beşli test bloğu seçildi. Beş karelik boşluk, iki uç kare arasında kalan beş kare olarak uygulandı.

## Nihai pipeline

E67 sırasıyla CLAHE (clip limit 2,0, 8×8 tile), Gaussian 5×5, adaptif Gaussian eşik (151×151, C = −8) ve 5×5 eliptik closing uygular. Son maskede 8 komşulukla etiketlenen en az 50 piksel² alanlı bileşenleri sayar.

Test değerlendirmesinden önce `python evaluation.py` ile yayımlanmış kilit ve 15 karenin iki sayımı doğrulanabilir. Bu kontrol yalnız ham test görüntülerini okur.

## Depo düzeni

| Aşama | Notebook | Kod |
|---|---|---|
| Veri seçimi ve baseline | `main.ipynb` | `frame_selection.py`, `cell_counting.py` |
| Geliştirme deneyleri | `development.ipynb` | `pipelines.py`, `development_experiments.py` |
| Doğrulama ve test kilidi | `validation.ipynb` | `validation.py` |
| Bağımsız test | `test_evaluation.ipynb` | `evaluation.py` |

- `tests/` dört birim testi dosyası.
- `rapor/` teknik rapor PDF'i, onu üreten iki betik ve raporun ek gereksinimi.

Kod ve sonuç dosyaları kökte duruyor. `final_pipeline.json`, kilit anındaki beş kod dosyasının, `requirements.txt`'nin ve üç girdi dosyasının SHA-256 özetlerini tutuyor. `evaluation.py` bu dosyaları kökte arıyor. Bu nedenle `2b75459` kilidine giren dosyalar taşınmadı ve değiştirilmedi.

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
- `test_results.csv` — 15 test karesinin gerçek sayıları, kilitli tahminleri ve mutlak hataları.
- `test_metrics.csv` — E03 ve E67 için MAE, RMSE, bias, tam doğru sayım oranı (0–1) ve ortalama işlem süresi.
- `outputs/` — yerel görseller, baseline alan denemeleri, ölçülen ortalama işlem süreleri ve rapor PDF'i. GitHub'a yüklenmez.

Test referansları, nihai pipeline ve iki yöntemin tahminleri GitHub'a `2b75459` commit'i ile kaydedildikten sonra açıldı. Test notebook'u üç ayrı zaman grafiğini (`test_blok_1.png`–`test_blok_3.png`), bunların ortak görünümünü (`test_zamansal_bloklar.png`) ve örnek sayım görsellerini (`test_sayim_ornekleri.png`) `outputs/` dizinine yazar.

## Teknik rapor

Rapor PDF'i `rapor/` klasöründe duruyor ve STIX üzerinden de teslim edilir. Dört notebook çalıştırıldıktan sonra aynı PDF şu komutlarla `outputs/` klasöründe yeniden üretilir:

```
python -m pip install -r rapor/requirements.txt
python rapor/rapor_sekilleri.py
python rapor/teknik_rapor.py
```

`reportlab` yalnız rapor için gerekiyor. Kilide giren `requirements.txt` değişmesin diye `rapor/requirements.txt` içinde ayrıca listelendi.

Veri kaynağı [Cell Tracking Challenge](https://celltrackingchallenge.net/2d-datasets/). Veri setinin tanımı için [Maška vd., Nature Methods, 2023](https://doi.org/10.1038/s41592-023-01879-y).
