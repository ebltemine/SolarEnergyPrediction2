# SolarEnergyPredict

Danışmana sunulabilecek kapsamlı yöntem ve dosya yapısı açıklaması için
[`docs/tez_proje_ozet_raporu.md`](docs/tez_proje_ozet_raporu.md) dosyasına bakın.

## Google Colab ile çalıştırma

[`notebooks/solar_energy_colab.ipynb`](notebooks/solar_energy_colab.ipynb)
dosyasını Google Colab'da açıp hücreleri sırayla çalıştırın. Notebook bağımsızdır;
depoyu klonlamak veya diğer betikleri çalıştırmak gerekmez. Drive'ı bağladıktan
sonra ilk kod hücresindeki `DATA_DIR` ve `OUTPUT_DIR` yollarını düzenleyin.
Veri klasöründe `Ankara.csv`, `Bursa.csv` ve `Canakkale.csv` bulunmalıdır.
Farklı dosya adları, CSV kodlaması ve diğer deney ayarları aynı hücreden değiştirilebilir.

## Yöntem

Her şehir için **üç mimari × üç eğitim/arama yaklaşımı ve bir kalıcılık referansı**
karşılaştırılır:

| Grup | Modeller | Hiperparametreler |
|---|---|---|
| Standart (GA'sız) | LSTM, BiLSTM, CNN-LSTM | Sabit: 64 birim, 0,2 dropout, 0,001 öğrenme hızı, 64 batch; CNN-LSTM için 32 filtre |
| GA ile optimize | GA-LSTM, GA-BiLSTM, GA-CNN-LSTM | Her şehir–mimari çifti için ayrı GA aramasıyla seçilir |
| Rastgele arama | Random-LSTM, Random-BiLSTM, Random-CNN-LSTM | GA ile aynı ayrık arama alanı ve aynı sayıda benzersiz aday değerlendirmesi |
| Kalıcılık referansı | Persistence-24 | 24 kayıt önceki GSI değeri; eğitim veya GA yok |

Standart, GA ve rastgele arama grupları aynı veri bölmesi, mimari, tohum, epoch
ve erken durdurma ayarlarını kullanır. GA tamamlandıktan sonra rastgele arama
aynı sayıda **benzersiz** adayı değerlendirir; iki aramanın ilk adayı standart
hiperparametrelerdir. Böylece GA ve rastgele arama aynı aday sayısıyla kıyaslanır.
Standart parametreler
`src/genetic_search.py` içindeki `STANDARD_PARAMS` sözlüğünde tanımlıdır. GA ve
rastgele arama adayları LSTM birim sayısı
(32, 64, 96), dropout (0,1–0,3), öğrenme hızı (0,0003–0,003) ve batch
büyüklüğünü (32, 64, 128); CNN-LSTM ayrıca filtre sayısını (16, 32, 64) seçer.
GA ve rastgele arama standart parametreleri ortak aday olarak içerir; doğrulama
kümesinde değerlendirilen adaylar arasından en düşük RMSE seçilir. Yeniden
eğitimde rastgelelik sonuçları etkileyebilir; test başarımı da farklı olabilir.
Turnuva seçimi, tekdüze
çaprazlama, gen başına mutasyon ve elitizm kullanılır; amaç doğrulama RMSE'sini
en aza indirmektir. En iyi aday seçildikten sonra yeniden eğitilir ve test edilir.

Varsayılan tek deneyde veri kronolojik olarak %70 eğitim, %15 doğrulama, %15 test
diye bölünür. Özellik eksikleri yalnızca geçmiş gözlemlerle ileri doldurulur;
başlangıçta geçmiş değeri olmayan özellik pencereleri değerlendirmeye alınmaz.
GSI hedefi hiçbir bölümde doldurulmaz; etiketi eksik örnekler eğitim, doğrulama
ve test dizilerinden çıkarılır. Ölçekleyiciler yalnızca eğitim özelliklerine ve
gözlenmiş eğitim hedeflerine uyarlanır. Test karşılaştırmaları, geçerli özellik
penceresi ve gözlenmiş `GSI(t)` ile birlikte Persistence-24 için gözlenmiş
`GSI(t-24)` bulunan ortak hedef kayıtlarında yapılır. GA ve rastgele arama
test metriklerini aday seçimi için kullanmaz. 24 kayıtlık pencere ancak veriler düzenli ve saatlikse
24 saate karşılık gelir. Kaynak projedeki MAPE hesabı sıfıra yakın hedeflerde
aşırı büyüyebilir; RMSE ve MAE ile birlikte yorumlanmalıdır. Kaynak projedeki
zaman dönüşümü korunur: saat 24 aynı günün 00:00 saatine çevrilir ve yinelenen
zamanlardan sonuncusu Colab'da tutulur; veri sağlayıcısının saat tanımı doğrulanmalıdır.

Persistence-24, her test hedefi için 24 kayıt önceki **gözlenmiş** GSI
değerini kullanır ve diğer modellerle aynı ortak geçerli test kayıtlarında
değerlendirilir. Hedef veya 24 kayıt önceki GSI eksikse hedef tüm modellerin
karşılaştırmasından çıkarılır; eksik hedef doldurulmaz. Geçmiş GSI'nın tahmin
anında erişilebilir olması gerekir. Bu referans yalnızca veri düzenli ve saatlikse
önceki günün aynı saatine karşılık gelir; düzensiz kayıtlarda zaman aralığı
farklı olabilir. `processed/*_split.json`, gözlenen hedef sayılarını ve ortak
geçerli test hedefi sayısını içerir.

Varsayılan 10 aday ve 5 nesil, 3 şehir × 3 mimaride GA için en fazla 450 ve
eşit bütçeli rastgele arama için en fazla 450 aday eğitimi; ayrıca her arama için
9 nihai GA modeli, 9 rastgele arama modeli ve 9 standart model eğitimi
gerektirebilir. Gerçek sayı GA'daki tekrar eden adaylara bağlı olarak daha düşük
olabilir. GPU önerilir; Colab süresi yeterli olmayabilir. Arama sonuçları Drive'da
aday değerlendirmelerinden sonra saklanır ve aynı ayarlarla yeniden başlatıldığında
kullanılır. Ayarlar değiştiğinde yeni bir `OUTPUT_DIR` seçin.

Ön işlenmiş veriler, eğitilmiş modeller ve ölçekleyiciler, tahminler, GA kontrol
noktaları, en iyi parametreler, nesil geçmişi ve raporlar sonuç klasörüne yazılır.
Standart modeller `standard_*`, GA modelleri `ga_*`, rastgele arama modelleri
`random_*` klasörlerine kaydedilir. Arama geçmişleri `ga_search/` ve
`random_search/` altındadır. `persistence_24/` referans tahminlerini kaydeder.
`model_comparison.csv` dokuz ağ modeli ve referansın test metriklerini;
`reports/ga_vs_standard_improvement.csv`
her şehir ve mimari için GA'nın standart modele göre RMSE/MAE iyileşme yüzdesini
(pozitif = GA daha iyi) ve R² farkını; `ga_vs_random_improvement.csv` eşit aday
bütçeli rastgele aramaya göre aynı metrikleri içerir. Önceki, GA kullanmayan
karşılaştırmanın CSV'si `results/archive/` altında tarihsel kayıt olarak
saklanmıştır; güncel deney girdisi değildir. Yerel sonuçlar
`results/comparison/` altına yazılır. GA kullanımı
tek başına bilimsel özgünlük veya daha iyi performans garanti etmez. Arama kontrol
noktasından devam edildiğinde `search_seconds` boş bırakılır; o koşunun toplam
arama süresi yeniden ölçülemez.
Önceki notebook çalıştırmalarından kalan çıktıların yeni raporlarla
karışmaması için yeni bir `OUTPUT_DIR` kullanın.

### Colab ve yerel çalıştırma

Colab'da [`notebooks/solar_energy_colab.ipynb`](notebooks/solar_energy_colab.ipynb)
dosyasını açın, ilk hücrede Drive veri/çıktı yollarını ayarlayın ve hücreleri sırayla
çalıştırın. Varsayılan arama, 3 şehir × 3 mimari için toplamda en fazla 900
benzersiz aday eğitimi ve 27 nihai sinir ağı eğitimi gerektirebilir; GPU önerilir.

**Çoklu dönem ve tohum:** Colab'ın ilk hücresinde `RUN_ROLLING = True` seçin
veya yerelde `python src/train.py --rolling` çalıştırın. Üç genişleyen eğitim
penceresi ve her biri için 42, 43, 44 tohumları kullanılır:

| Dönem | Eğitim | Doğrulama | Test |
|---|---|---|---|
| 1 | %0–55 | %55–70 | %70–80 |
| 2 | %0–65 | %65–80 | %80–90 |
| 3 | %0–75 | %75–90 | %90–100 |

Yüzdeler her şehrin sıralanmış kayıt sayısı üzerindendir. Her bölüm kendi içinde
pencere oluşturduğundan test dönemlerinin ilk `LOOKBACK` kaydı değerlendirilmez;
eksik hedefi, eksik özellik geçmişi veya gözlenmemiş 24-kayıt gecikmeli GSI
değeri olan diğer hedefler de tüm modellerin ortak karşılaştırmasından çıkarılır.
Önceki test dönemlerindeki geçmiş gözlemler sonraki dönemlerin eğitim veya
doğrulamasında kullanılabilir; sonuçlar birbirinden bağımsız örnekler değildir.
Her şehir/dönem için test bölümünde pencere sonrasında en az iki hedef gerekir.

Çıktılar `rolling/fold_XX/seed_XX/` altında ayrılır; `processed/*_split.json`
gerçek tarih sınırlarını ve kayıt sayılarını içerir. `rolling_comparison.csv`
tüm dönem/tohum sonuçlarını, `rolling_by_fold.csv`, `rolling_by_seed.csv` ve
`rolling_summary.csv` metriklerin betimsel ortalama ve örnek standart sapmasını,
`rolling_ga_vs_random.csv` ise aynı şehir/dönem/tohum için eşleştirilmiş
GA–rastgele farklarını içerir. Referans her tohumda aynı tahmini üretir.
Çoklu mod varsayılan aramada en fazla **8.100 aday** ve 243 nihai ağ eğitimi
gerektirebilir; önce küçük bir bütçeyle deneyin.

Yerel çalıştırma için `config/data_paths.yaml` içindeki CSV yollarını düzenledikten
sonra `python src/train.py` komutunu kullanın. Arama bütçesi CLI seçenekleriyle
ayarlanabilir; `python src/train.py --help` seçenekleri gösterir. Belirli bir
mimari için `--model LSTM`, `--model BiLSTM` veya `--model CNN-LSTM`
kullanılabilir; seçilen mimarinin üç sürümü eğitilir.
Standart sinir ağlarını atlamak için `--skip-standard` eklenebilir; GA modelleri
ve kalıcılık referansı yine değerlendirilir.

Ana deney mantığı `src/genetic_search.py` ve `src/run_ga_experiments.py`
dosyalarındadır. Notebook, `tools/build_colab_notebook.py` ile bu mantığın
kendi içinde çalışabilen sürümünden üretilir. Rapor üretmek için
`python src/report_results.py`; testler için `python -m unittest discover -s tests`
çalıştırılır.

## Dosya yapısı

- `notebooks/solar_energy_colab.ipynb`: Drive üzerinden dokuz ağ modeli ve kalıcılık referansını karşılaştıran bağımsız notebook.
- `notebooks/00_colab_setup.ipynb`: Colab çalışma dizinini ayarlamak için yardımcı notebook.
- `src/genetic_search.py`: standart parametreler, GA/rastgele arama, model kurucuları, kronolojik bölme ve metrikler.
- `src/run_ga_experiments.py`: standart, GA ve rastgele arama deneylerinin yerel çalıştırıcısı.
- `src/train.py`: yerel çalıştırma için CLI giriş noktası; deney çalıştırıcısını çağırır.
- `src/data_loader.py`: YAML yapılandırması ve şehir CSV dosyalarını yükler.
- `src/preprocess.py`: ayrı kullanılabilen ön işleme/özet aracı; ana GA akışı kendi bölme güvenli ön işlemesini kullanır.
- `src/report_results.py`: dokuz ağ modeli ve referans için tabloları/grafikleri; GA–standart ve GA–rastgele iyileşme karşılaştırmalarını üretir.
- `tools/build_colab_notebook.py`: model/GA kaynak kodunu bağımsız Colab notebook'una aktarır.
- `tests/`: GA araması, bölme güvenliği, standart+GA çıktıları ve raporları doğrular.
- `results/archive/`: önceki GA'sız CSV'yi yalnızca tarihsel referans olarak saklar.
