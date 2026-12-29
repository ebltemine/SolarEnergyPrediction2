# Yüksek Lisans Tez Çalışması — Proje Özeti ve Yöntem Raporu

**Proje:** SolarEnergyPredict
**Raporun kapsamı:** Depodaki deney uygulaması
**İncelenen sürüm:** Standart, GA, rastgele arama, Persistence-24 ve isteğe bağlı çoklu dönem/tohum
**Rapor tarihi:** 7 Aralık 2026
**Durum:** Standart, GA, eşit aday bütçeli rastgele arama ve Persistence-24 için gerçek veri deneyleri henüz depoda bulunmamaktadır.

## 1. Yönetici özeti

Bu proje, meteorolojik zaman serilerinden güneş ışınımını temsil eden `GSI`
değerini tahmin etmeyi ve üç derin öğrenme mimarisini (LSTM, BiLSTM ve
CNN-LSTM) standart hiperparametrelerle, genetik algoritma (GA) ve eşit aday
bütçeli rastgele aramayla eğiterek **9 ağ sonucu** karşılaştırmayı
hedeflemektedir. Persistence-24 referansı da aynı test kayıtlarında
değerlendirilir. GA ve rastgele arama aynı ayrık hiperparametre alanını,
şehir/mimari verisini ve doğrulama RMSE ölçütünü kullanır; rastgele aramanın
benzersiz aday bütçesi tamamlanan GA aramasındaki benzersiz aday sayısına
eşitlenir. Test kümesi aramalarda aday seçimine katılmaz.

Kod ve sentetik verilerle iş akışı doğrulanmıştır; ancak kullanıcıya ait gerçek
şehir CSV dosyalarıyla deneyler çalıştırılmamıştır. Bu nedenle bu raporda
standart, GA ve rastgele arama modellerine ait gerçek test başarımı, en iyi hiperparametreler veya şehir bazlı
nihai model sonucu sunulamaz. Depoda bulunan eski karşılaştırma CSV'si GA
kullanmayan önceki deneye aittir ve yalnızca tarihsel referans olarak
arşivlenmiştir; güncel yöntemin sonucu olarak yorumlanmamalıdır.

## 2. Amaç ve araştırma çerçevesi

### 2.1 Amaç

Ankara, Bursa ve Çanakkale'ye ait meteorolojik gözlemlerden `GSI` tahmini
yapmak; LSTM, BiLSTM ve CNN-LSTM mimarilerinin her birini standart
hiperparametrelerle, GA ile ve eşit bütçeli rastgele aramayla eğiterek dokuz
ağ sonucunu ve Persistence-24 referansını aynı zaman temelli test yaklaşımıyla
değerlendirmek.

### 2.2 Önerilen araştırma soruları

1. GA ile hiperparametre optimizasyonu, aynı mimarinin standart
   hiperparametrelerle eğitilmiş sürümüne göre test RMSE/MAE ve R² değerlerini
   ne ölçüde iyileştirmektedir?
2. Eşit sayıda benzersiz aday değerlendirmesinde GA, rastgele aramaya göre test
   başarımını ne ölçüde iyileştirir ve ek duvar saati maliyeti getirir mi?
3. Derin öğrenme modelleri Persistence-24 tahmininden daha başarılı mıdır?
4. GA/rasgele arama iyileşmesi mimariler ve şehirler arasında farklılık
   göstermekte midir?
5. Aynı mimarinin şehirler arasındaki başarım farkları veri özellikleri,
   gözlem sıklığı veya meteorolojik dağılımlarla ne ölçüde ilişkilidir?

Bu sorular deneylerle yanıtlanması gereken hedeflerdir; mevcut kod tek başına
herhangi bir mimarinin üstün olduğunu göstermemektedir.

## 3. Veri ve girdi değişkenleri

Deney çalıştırıcısı, yapılandırmada tanımlanan şehir CSV dosyalarını okur.
Projede beklenen üç şehir Ankara, Bursa ve Çanakkale'dir. Zaman bilgisi CSV'deki
`YIL`, `AY`, `GUN` ve `SAAT` alanlarından oluşturulur. Hedef değişken
yapılandırmada seçilen `GSI` sütunudur. Varsayılan özellik adayları:

- `SICAKLIK` — sıcaklık
- `NISPI_NEM_%` — bağıl nem
- `HIZI_m_sn` — rüzgâr hızı
- `AKTUEL_BASINC_hPa` — atmosfer basıncı
- `GSI60` — veri setindeki ilgili ışınım ölçümü

Bir şehirde yapılandırılmış özelliklerden bazıları bulunmuyorsa çalıştırıcı
uyarı verir ve mevcut olanları kullanır; hiçbir aday özellik yoksa hata verir.
CSV ayırıcı, ondalık biçimi ve kodlama `src/data_loader.py` tarafından
yapılandırmadan alınır. Veri dosyaları depoda tutulmamakta, Colab akışında
Google Drive'dan sağlanmaktadır.

**Tez açısından doğrulanması gereken nokta:** `GSI60` değerinin tahmin anında
gerçekten erişilebilir olup olmadığı ve hedef `GSI` kullanılarak türetilip
türetilmediği veri kaynağından doğrulanmalıdır. Hedeften türetilen veya tahmin
anından sonra oluşan bir girdinin kullanılması bilgi sızıntısına yol açabilir.

## 4. Kullanılan yöntem

### 4.1 Zaman damgası ve veri hazırlama

1. Tarih parçalarından zaman damgası oluşturulur; geçersiz zaman kayıtları atılır
   ve kayıtlar kronolojik sıralanır.
2. `SAAT=24`, aynı takvim gününün `00:00` değeri olarak yorumlanır. Aynı zaman
   damgası tekrar oluşursa sıralamadan sonra son kayıt tutulur. Veri sağlayıcısının
   saat tanımı teyit edilmelidir; aksi durumda gün sınırındaki kayıtlar yanlış
   eşleşebilir.
3. Özellikler ve hedef sayısal biçime çevrilir. Özellik eksikleri yalnızca
   önceki gözlemlerle ileri doldurulur; geçmiş değeri olmayan başlangıç
   kayıtları doldurulmaz ve eksik özellik penceresi içeren diziler dışlanır.
   Doldurma kronolojik sırada yapılır; gelecek gözlemler özellikleri doldurmak
   için kullanılmaz.
4. Eksik `GSI` hedefleri hiçbir şekilde doldurulmaz. Etiketi eksik kayıtlar
   eğitim, doğrulama ve test örneklerinden çıkarılır. Ölçekleyiciler yalnızca
   tam özellik geçmişine sahip eğitim satırları ve gözlenmiş eğitim hedefleriyle
   uyarlanır.
5. Negatif, gözlenmiş `GSI` değerleri sıfıra kırpılır.
6. Varsayılan tek deneyde veri kronolojik olarak **%70 eğitim, %15 doğrulama,
   %15 test** şeklinde bölünür. `MinMaxScaler` yalnızca eğitim verisine
   uyarlanır; doğrulama ve test aynı ölçekleyiciyle dönüştürülür.
7. Girdi dizileri, önceki **24 kayıt** kullanılarak oluşturulur. Bu pencere
   yalnızca gözlemler düzenli ve saatlikse 24 saate karşılık gelir. Kod,
   dizileri her veri bölümü içinde ayrı oluşturur; bölümler arasında pencere
   taşınmaz. Test ölçütleri; geçerli özellik penceresi, gözlenmiş hedef ve
   gözlenmiş 24-kayıt gecikmeli GSI gerektiren Persistence-24 ile tüm modeller
   için ortak hedef kayıtlarında hesaplanır.

İsteğe bağlı çoklu dönem/tohum deneyinde her şehir ayrı sıralanır ve aşağıdaki
genişleyen pencereler kullanılır (yüzdeler o şehrin toplam kayıt sayısındandır):

| Dönem | Eğitim | Doğrulama | Test |
|---|---|---|---|
| 1 | %0–55 | %55–70 | %70–80 |
| 2 | %0–65 | %65–80 | %80–90 |
| 3 | %0–75 | %75–90 | %90–100 |

Her dönem 42, 43 ve 44 tohumlarıyla ayrı eğitilir; her dönem/tohum için ayrı GA
ve eşit aday bütçeli rastgele arama yürütülür. Her test bölümünün ilk 24 kaydı
(veya seçilen `lookback`) dizi oluşturma nedeniyle değerlendirilmez; eksik
hedef, geçerli geçmiş özellik veya gözlenmiş Persistence-24 gecikmesi olmayan
diğer test hedefleri de tüm modellerin ortak karşılaştırmasından çıkarılır. Önceki test
dönemlerinin gözlemleri sonraki dönemin eğitim veya doğrulamasına girebilir;
buna karşılık her dönemde aday seçimi kendi test bölümünden önce yapılır.
Pencereler ve tohum tekrarları bağımsız istatistiksel örnekler değildir.

### 4.2 Modeller

| Model | Uygulanan mimari |
|---|---|
| LSTM | Ardışık 2 LSTM katmanı (ilk katmanda `units`, ikincide `units/2`), aralarda dropout ve tek değer üreten Dense katmanı |
| BiLSTM | Her iki LSTM katmanı çift yönlü sarılır; dropout ve Dense çıkış katmanı kullanılır |
| CNN-LSTM | 1B evrişim (kernel boyutu 3, ReLU), max-pooling, LSTM, dropout, 32 birimli ReLU Dense ve tek değerli çıkış katmanı |

Modeller Adam optimizasyonu ve MSE kayıp fonksiyonuyla eğitilir. En fazla 30
epoch çalışılır; doğrulama kaybında 5 epoch iyileşme olmazsa erken durdurma
uygulanır ve en iyi doğrulama ağırlıkları geri yüklenir. Eğitim sırasında
`shuffle=False` kullanılır.

### 4.3 Referans modeller

Üç standart ağ, üç GA ağı ve üç rastgele arama ağına ek olarak,
**Persistence-24** referansı her test hedefi için 24 kayıt önceki gözlenmiş
GSI değerini tahmin olarak kullanır.
Eğitim gerektirmez; geçmiş GSI'nın tahmin anında bilindiği varsayılır. Veri
düzenli ve saatlik değilse 24 kayıt önceki değer, önceki günün aynı saati
olarak yorumlanamaz. Hedef veya 24 kayıt önceki GSI eksikse ilgili hedef,
Persistence-24 dahil tüm modellerin test karşılaştırmasından çıkarılır. Bu
sayede metrikler yalnızca ölçülmüş hedeflere ve referansın gerçek geçmiş
gözlemine dayanır; ortak geçerli hedef sayısı `*_split.json` dosyasına yazılır.

Her şehir ve mimari için GA'dan bağımsız bir standart model, sabit
hiperparametrelerle (`STANDARD_PARAMS`) bir kez eğitilir:

| Parametre | Standart değer |
|---|---|
| LSTM birim sayısı (`units`) | 64 |
| Dropout oranı | 0,2 |
| Öğrenme hızı | 0,001 |
| Batch büyüklüğü | 64 |
| CNN-LSTM filtre sayısı | 32 |

Standart modeller arama tabanlı ağlarla aynı veri bölmesi, ölçekleme, mimari, tohum
(varsayılan tek deneyde 42), en fazla 30 epoch ve 5 epoch sabırlı erken durdurma ayarlarını kullanır.
Sonuçlar `LSTM`, `BiLSTM` ve `CNN-LSTM` etiketleriyle; GA sonuçları ise `GA-`
önekiyle raporlanır.

### 4.4 Genetik algoritma ve rastgele arama

Her şehir ve mimari için **ayrı** bir GA araması yapılır. Kromozom, modelin
hiperparametre değerlerini içerir:

| Parametre | Arama değerleri |
|---|---|
| LSTM birim sayısı (`units`) | 32, 64, 96 |
| Dropout oranı | 0,1; 0,2; 0,3 |
| Öğrenme hızı | 0,0003; 0,001; 0,003 |
| Batch büyüklüğü | 32, 64, 128 |
| CNN-LSTM filtre sayısı | 16, 32, 64 |

GA'nın uygulama ayarları:

- Popülasyon: **10** aday; nesil sayısı: **5**
- Elitizm: her nesilde en iyi **2** aday korunur
- Seçim: en çok 3 aday arasından turnuva seçimi
- Çaprazlama: her gen için ebeveynlerden birinin değerini rastgele seçen tekdüze çaprazlama
- Mutasyon: her gen için **0,2** olasılıkla arama uzayından yeniden örnekleme
- Sabit rastgelelik tohumu: **42**
- Uygunluk: doğrulama kümesindeki, özgün `GSI` birimlerine geri dönüştürülmüş **RMSE'nin en aza indirilmesi**

İlk popülasyonda standart modelin hiperparametrelerinden oluşan bir kromozom
bulunur. GA en düşük doğrulama RMSE'sine sahip adayı seçer. Sonrasında rastgele
arama aynı arama uzayında, standart hiperparametreleri ortak aday olarak
değerlendirir. Rastgele aramanın bütçesi GA'nın **benzersiz aday
değerlendirme sayısına** eşittir; tekrarlanan GA bireyleri yeni eğitim sayılmaz.
Her iki yöntemde aynı tohum kullanılır ve aday skorları ayrı kontrol noktalarına
yazılır.

Üç şehir ve üç mimaride varsayılan ayarlarla en fazla 450 GA adayı ve eşit
bütçeli rastgele aramada en fazla 450 aday değerlendirilebilir. Bunlara ek olarak
9 GA, 9 rastgele arama ve 9 standart nihai model eğitilir. Aday sayısı eşitliği,
eğitim süresinin kesin eşitliğini garanti etmez; arama duvar saati
`search_seconds` olarak kaydedilir; kontrol noktasından devam edilen aramalarda
eksik önceki süre nedeniyle bu alan boş bırakılır. Nihai modeller aynı eğitim ayarlarıyla
yeniden eğitilir; bu yeniden eğitim arama bütçesine dahil değildir.

GA ve rastgele arama en iyi adaylarını doğrulama RMSE'siyle seçtikten sonra
modelleri aynı eğitim ve doğrulama bölümleri üzerinde yeniden eğitir. Test
kümesi nihai metrikleri hesaplamak için yalnızca bu aşamadan sonra kullanılır;
iki arama da test sonuçlarını aday seçiminde kullanmaz.

### 4.5 Değerlendirme ölçütleri

- **MAE:** Tahmin ve gerçek değer arasındaki mutlak hataların ortalaması; düşük olması tercih edilir.
- **RMSE:** Büyük hataları daha fazla cezalandıran karekök ortalama kare hata; düşük olması tercih edilir ve her iki aramanın uygunluk ölçütüdür.
- **R²:** Açıklanan değişkenliği özetler; yüksek olması tercih edilir, ancak test verisinde negatif de olabilir.
- **MAPE:** Yüzde mutlak hata. Kod sıfıra yakın hedeflerde paydada küçük bir `epsilon` kullanır. `GSI` sıfıra yakın olabildiğinden MAPE aşırı büyüyebilir ve tek başına yorumlanmamalıdır.
- **GA iyileşmesi:** Her şehir ve mimari için `(standart − GA) / standart × 100` biçiminde RMSE ve MAE iyileşme yüzdesi (pozitif = GA daha iyi) ile `GA R² − standart R²` farkı `ga_vs_standard_improvement.csv` dosyasında raporlanır.
- **GA–rastgele farkı:** Aynı ölçütler `ga_vs_random_improvement.csv` dosyasında eşit aday bütçeli rastgele aramaya göre raporlanır. `search_evaluations` aday sayısını, `search_seconds` arama duvar saatini verir.

## 5. Sonuçların mevcut durumu

### 5.1 Güncel standart, GA ve rastgele arama deneyleri

Gerçek Drive verileriyle deney yürütülmediği için standart, GA ve rastgele arama
yöntemleriyle eğitilen dokuz ağ sonucu için şu anda raporlanabilir test
metrikleri yoktur; Persistence-24 için de gerçek veri
sonucu henüz yoktur. Arama bütçesi, en iyi parametreler, gerçek tahmin grafikleri
ve test sonuçları üretilip depolanana kadar performans veya üstünlük iddiası
kurulmamalıdır.

Kod doğrulaması bilimsel deney sonucu değildir: sentetik verilerle küçük bütçeli
akış test edilmiş (3 şehir × 3 GA modeli; 2 aday, 1 nesil, 1 epoch), yerel
çalıştırıcı için de tek mimarili kısa bir sentetik deneme yapılmıştır. Bunlar
yalnızca kodun çalıştığını doğrular; gerçek veri performansını göstermez.

### 5.2 Arşivdeki önceki sonuçlar — güncel GA sonucu değildir

`results/archive/pre_ga_model_comparison.csv` önceki **GA'sız** çalıştırmanın
dokuz satırlık karşılaştırmasını saklar. Aşağıdaki özet bu CSV'den hesaplanmıştır;
tezde GA sonuçları gibi sunulmamalıdır. Güncel standart modeller yeni veri
hazırlama akışıyla yeniden eğitildiğinden, GA ile karşılaştırmada arşivdeki
değerler yerine yeni koşudaki standart model sonuçları kullanılmalıdır.

| Önceki model | Ortalama MAE | Ortalama RMSE | Ortalama R² |
|---|---:|---:|---:|
| LSTM | 74,427 | 117,829 | 0,833 |
| BiLSTM | 73,317 | 112,911 | 0,848 |
| CNN-LSTM | 73,736 | 118,253 | 0,834 |

Eski CSV'deki en düşük RMSE'li model her şehir için: Ankara — LSTM (102,525);
Bursa — BiLSTM (127,312); Çanakkale — BiLSTM (107,969). Eski CSV'de MAPE
ortalaması modeller için yaklaşık `2,36–2,58 × 10^9` düzeyindedir; bu da
sıfıra yakın hedef değerlerinde MAPE'nin kullanılabilir olmadığını gösterir.

## 6. Depo yapısı ve dosyaların görevleri

| Yol | Görevi |
|---|---|
| `README.md` | Yöntem, parametre aralığı, Colab/yerel çalıştırma ve sınırlamaların kısa kullanım belgesi |
| `config/` | Yerel CSV ve deney yapılandırma alanı |
| `config/.gitkeep` | Boş yapılandırma klasörünün Git'te korunmasını sağlar |
| `config/data_paths.yaml` | `src/data_loader.py` tarafından okunan çalışma zamanı veri/yapılandırma dosyası |
| `notebooks/00_colab_setup.ipynb` | Colab çalışma dizinini ayarlamak için yardımcı notebook |
| `notebooks/solar_energy_colab.ipynb` | Google Drive'dan veri alıp standart model eğitimi, GA ve eşit bütçeli rastgele arama ile dokuz ağ sonucu ve Persistence-24 değerlendirmesini yapan bağımsız notebook |
| `results/archive/README.md` | Arşivdeki eski CSV'nin GA dışı ve güncel deneyin parçası olmadığını açıklar |
| `results/archive/pre_ga_model_comparison.csv` | Önceki GA'sız deneyin tarihsel karşılaştırma tablosu |
| `src/data_loader.py` | YAML ayarlarını yükler, şehir CSV dosyalarını okur ve tarih sütununu oluşturur |
| `src/genetic_search.py` | Veri bölme/ölçekleme, üç mimari, standart parametreler, GA ve rastgele arama, aday puanlama ve metrikler |
| `src/run_ga_experiments.py` | Standart eğitim, GA ve eşit benzersiz aday bütçeli rastgele arama, nihai modeller ve artefaktları kaydetme |
| `src/train.py` | `src/run_ga_experiments.py` için komut satırı giriş noktası |
| `src/preprocess.py` | Ayrı kullanılabilen eski ön işleme/özet aracı; ana GA deney akışı bunu çağırmaz |
| `src/report_results.py` | Dokuz ağ sonucu ve Persistence-24 için tabloları/grafikleri; GA–standart ve GA–rastgele fark raporlarını üretir |
| `requirements.txt` | Python bağımlılıkları: pandas, NumPy, PyYAML, scikit-learn, matplotlib, TensorFlow ve joblib |
| `tests/test_genetic_search.py` | GA/rastgele arama bütçesi ve önbellek devamı, arama uzayı ve bölme güvenliği kontrolleri |
| `tests/test_report_results.py` | Raporlayıcının model etiketlerini ve GA iyileşmelerini doğru hesapladığını kontrol eder |
| `tests/test_run_ga_experiments.py` | Standart, GA, rastgele arama ve Persistence-24 sonuçlarını doğrular |
| `tools/build_colab_notebook.py` | Kaynak model/GA kodundan bağımsız çalıştırılabilir Colab notebook'unu üretir |

Şehir CSV dosyaları ve yeni çalıştırmanın çıktıları depoya ekli değildir.
Colab'da veri ve sonuçlar Google Drive'da; yerel çalıştırmada yapılandırmada
belirtilen konumlarda tutulur.

## 7. Çalıştırma ve üretilen çıktılar

### Colab

1. `notebooks/solar_energy_colab.ipynb` dosyasını Colab'da açın.
2. Drive'ı bağlayın; ilk hücrede `DATA_DIR`, `OUTPUT_DIR` ve gerekiyorsa CSV ad/kodlamasını güncelleyin.
3. Ankara, Bursa ve Çanakkale CSV dosyalarını gösterilen veri klasörüne yerleştirin.
4. Çoklu dönem/tohum için `RUN_ROLLING = True` seçin; varsayılan `False` tek deneydir.
5. Hücreleri sırasıyla çalıştırın. Çoklu deney varsayılan bütçede en fazla 8.100
   aday ve 243 nihai ağ eğitimi gerektirebilir; önce küçük bütçeyle deneyin.

Colab notebook'u `src/genetic_search.py` içeriğinin bağımsız kopyasını taşır.
Kaynak GA kodu değişirse `python tools/build_colab_notebook.py` ile notebook
yeniden üretilmelidir.

### Yerel

`config/data_paths.yaml` dosyasını yerel CSV yollarınıza göre ayarladıktan sonra:

```bash
python src/train.py --help
python src/train.py
python src/train.py --rolling
python src/report_results.py
```

Popülasyon, nesil, mutasyon, elit sayısı, epoch, sabit tohum ve model seçimi
komut satırı argümanlarıyla değiştirilebilir; `--skip-standard` standart sinir
ağlarını atlar, GA/rastgele arama modelleri ve kalıcılık referansı kalır. Varsayılan çıktı
klasörü `results/comparison/`'dır. GA kontrol noktaları şehir ve model alt klasörlerinde
saklanır; sonuç dosyaları şunları kapsar:

- `processed/`: GA akışının kullandığı temizlenmiş şehir verileri ve özet
- `ga_search/<şehir>/<model>/`: aday puan önbelleği, nesil geçmişi ve en iyi parametreler
- `random_search/<şehir>/<model>/`: eşit bütçeli aday puanları, değerlendirme geçmişi ve en iyi parametreler
- `standard_lstm/`, `standard_bilstm/`, `standard_cnn_lstm/`: standart modellerin Keras modeli, ölçekleyicileri, tahminleri, eğitim geçmişi ve parametre dosyası
- `ga_lstm/`, `ga_bilstm/`, `ga_cnn_lstm/`: GA modellerinin aynı artefaktları
- `random_lstm/`, `random_bilstm/`, `random_cnn_lstm/`: rastgele arama modellerinin aynı artefaktları
- `persistence_24/`: 24 kayıt önceki GSI referansına ait şehir bazlı test tahminleri
- `model_comparison.csv` ve `partial_model_comparison.csv`: tamamlanan modellerin ve referansın test metrikleri (`search_evaluations`, `search_seconds` dahil)
- `reports/`: metrik tabloları, GA–standart ve GA–rastgele fark tabloları ve grafikler
- `rolling/fold_XX/seed_XX/`: her dönem ve tohum için bağımsız deney çıktıları ve gerçek tarih sınırları (`processed/*_split.json`)
- `rolling/rolling_comparison.csv`: tüm dönem/tohum sonuçları; `rolling_by_fold.csv`, `rolling_by_seed.csv`, `rolling_summary.csv`: betimsel ortalama/örnek standart sapma ve sayılar
- `rolling/rolling_ga_vs_random.csv`: aynı şehir, mimari, dönem ve tohum için GA–rastgele metrik farkları

Arama ayarları veya veri değiştiğinde farklı bir çıktı klasörü seçmek, eski
kontrol noktalarının yeni koşuda kullanılmasını önler.

## 8. Sınırlamalar ve tez için sonraki doğrulamalar

1. **Gerçek deney sonuçları eksik:** Gerçek CSV'lerle tam arama tamamlanıp tüm
   çıktılar arşivlenmeden performans sonucu/tez bulgusu yazılamaz.
2. **Tek zaman bölmesi varsayılanı:** İsteğe bağlı üç dönem/üç tohum deneyi
   sonuç değişkenliğini gösterir; ancak bu tekrarlar bağımsız örnekler değildir
   ve tek başına güven aralığı veya istatistiksel anlamlılık oluşturmaz.
3. **Karşılaştırmanın kapsamı:** Sabit standart model ve eşit benzersiz aday
   bütçeli rastgele arama, GA için iki ayrı referans sağlar. Aday sayısı
   eşitliği duvar saati/eğitim maliyetinin kesin eşitliğini garanti etmez.
4. **Arama alanı sınırlı:** GA yalnızca kodda tanımlı ayrık `units`, `dropout`,
   `learning_rate`, `batch_size` ve CNN filtre değerlerini arar; pencere boyu,
   özellik seçimi, mimari derinliği ve diğer eğitim ayarları optimize edilmez.
5. **MAPE uygunluğu:** Sıfıra yakın GSI değerleri MAPE'yi büyütür. MAE/RMSE/R²
   ile birlikte değerlendirme yapılmalı; gerekiyorsa sıfırları ele alan uygun
   alternatif metrik önceden tanımlanmalıdır.
6. **Veri semantiği:** `SAAT=24` dönüşümü, tekrar eden saatler, zaman dilimi ve
   örnekleme aralığı veri kaynağıyla doğrulanmalıdır. Özellikle 24 adımın 24 saat
   olduğu varsayımı gözlem sıklığına bağlıdır.
7. **Bilimsel özgünlük:** GA ile mevcut ağ mimarilerinin hiperparametrelerini
   aramak tek başına literatürde özgünlük kanıtı değildir. Özgün katkı, ilgili
   literatür taraması, araştırma boşluğu, yöntemsel fark ve gerçek sonuçlarla
   savunulmalıdır.
8. **Ayrı ön işleme aracı:** `src/preprocess.py` ana GA akışında kullanılmaz ve
   ana akıştan farklı eksik değer doldurma davranışına sahiptir. Tez analizinde
   kullanılan veri, `src/genetic_search.py` içindeki bölme öncesi/sonrası
   kurallarla tanımlanmalıdır.

## 9. Danışmana sunulabilecek kısa açıklama

> Bu tez çalışmasında Ankara, Bursa ve Çanakkale için meteorolojik zaman
> serilerinden GSI tahmini hedeflenmektedir. LSTM, çift yönlü LSTM (BiLSTM) ve
> CNN-LSTM mimarilerinin hiperparametreleri her şehir için ayrı çalışan,
> elitizmli genetik algoritma ve eşit sayıda benzersiz aday değerlendiren
> rastgele arama ile optimize edilmekte; aynı mimarilerin standart
> hiperparametrelerle eğitilmiş sürümleri ve Persistence-24 ile karşılaştırılarak
> dokuz ağ sonucu değerlendirilmektedir. Aday seçimi kronolojik
> eğitim/doğrulama/test ayrımında yalnızca doğrulama RMSE'sine dayanır; test
> kümesi nihai değerlendirme için ayrılmıştır. Gerçek veri deneyleri henüz
> yürütülmediğinden performans veya GA üstünlüğü hakkında sonuç iddiası
> bulunmamaktadır.
