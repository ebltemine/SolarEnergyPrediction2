"""Rebuild the self-contained Colab notebook after changing the shared model/GA code."""

import json
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": textwrap.dedent(text).strip().splitlines(True)}


cells = [
    markdown("""
    # Güneş ışınımı tahmini: standart ve genetik algoritma ile optimize edilmiş modeller

    Google Drive'dan verileri okuyup her şehir için 9 ağ sonucu ve bir referansı karşılaştırır:
    standart hiperparametrelerle eğitilen LSTM, BiLSTM ve CNN-LSTM ile genetik
    algoritma (GA) veya eşit aday bütçeli rastgele arama ile optimize edilen
    modeller ve 24 kayıt önceki GSI değerini kullanan Persistence-24. Notebook
    bağımsızdır; depoyu klonlamak gerekmez. Hücreleri sırasıyla çalıştırın.
    """),
    code("""
    from pathlib import Path
    from google.colab import drive

    drive.mount('/content/drive')
    DATA_DIR = Path('/content/drive/MyDrive/SolarEnergyPredict/data')
    OUTPUT_DIR = Path('/content/drive/MyDrive/SolarEnergyPredict/comparison_results')
    CITY_FILES = {
        'ankara': DATA_DIR / 'Ankara.csv',
        'bursa': DATA_DIR / 'Bursa.csv',
        'canakkale': DATA_DIR / 'Canakkale.csv',
    }
    CSV_ENCODING, CSV_SEPARATOR, CSV_DECIMAL = 'cp1254', ',', '.'
    TARGET = 'GSI'
    FEATURES = ['SICAKLIK', 'NISPI_NEM_%', 'HIZI_m_sn', 'AKTUEL_BASINC_hPa', 'GSI60']
    LOOKBACK, SEED = 24, 42
    RUN_ROLLING = False  # True: 3 expanding folds x seeds 42, 43 and 44
    POPULATION_SIZE, GENERATIONS = 10, 5
    ELITE_COUNT, MUTATION_RATE = 2, 0.2
    EPOCHS, PATIENCE = 30, 5

    missing = [str(path) for path in CITY_FILES.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('CSV dosyaları bulunamadı: ' + ', '.join(missing))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print('Veri:', DATA_DIR, '\\nSonuçlar:', OUTPUT_DIR)
    """),
    markdown("""
    ## Bağımlılıklar, model ve GA tanımları

    Colab'da NumPy, pandas, scikit-learn, matplotlib, joblib ve TensorFlow bulunmalıdır.
    Eksikse `%pip install numpy pandas scikit-learn matplotlib joblib tensorflow`
    çalıştırın ve gerekirse çalışma zamanını yeniden başlatın.

    Aşağıdaki hücre depodaki `src/genetic_search.py` dosyasından oluşturulmuştur;
    notebook çalıştırılırken harici dosyaya erişim gerektirmez.
    """),
    code((ROOT / "src/genetic_search.py").read_text(encoding="utf-8")),
    markdown("""
    ## Veriyi yükleme ve ön işleme

    Varsayılan olarak veriler kronolojik %70 eğitim, %15 doğrulama, %15 test
    bölünür. `RUN_ROLLING = True` seçilirse 3 genişleyen eğitim penceresi ve
    42, 43, 44 tohumları kullanılır. Test dönemleri sırasıyla %70–80, %80–90 ve
    %90–100, her birinden önceki doğrulama dönemi %15'tir.
    Özellik eksikleri yalnızca geçmiş gözlemlerle ileri doldurulur; geçmiş değeri
    olmayan ilk kayıtlar doldurulmaz ve eksik özellik pencereleri içeren örnekler
    kullanılmaz. GSI hedefleri hiçbir zaman doldurulmaz; etiketi eksik örnekler
    eğitim, doğrulama ve testten çıkarılır. Ölçekleyiciler yalnızca eğitim
    özelliklerine ve gözlenmiş eğitim hedeflerine uyarlanır. 24 kayıt ancak veri
    düzenli ve saatlikse 24 saate karşılık gelir. Persistence-24, yalnızca gözlenmiş
    24-kayıt gecikmeli GSI değeri için tahmin üretir. Test metrikleri bütün modeller
    için ortak geçerli hedeflerde hesaplanır: hedef, özellik geçmişi ve Persistence-24
    gecikmesi gözlenmiş olmalıdır. Bu hedef sayıları split metadata dosyasına yazılır.
    """),
    code("""
    import joblib
    import matplotlib.pyplot as plt

    def load_city(path, city):
        df = pd.read_csv(path, sep=CSV_SEPARATOR, decimal=CSV_DECIMAL, encoding=CSV_ENCODING)
        required = ['YIL', 'AY', 'GUN', 'SAAT', TARGET]
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f'{city}: gerekli sütunlar eksik: {missing}')
        parts = pd.DataFrame({
            'year': pd.to_numeric(df['YIL'], errors='coerce'),
            'month': pd.to_numeric(df['AY'], errors='coerce'),
            'day': pd.to_numeric(df['GUN'], errors='coerce'),
            'hour': pd.to_numeric(df['SAAT'], errors='coerce').fillna(0).clip(0, 24).replace(24, 0),
        })
        df['datetime'] = pd.to_datetime(parts, errors='coerce')
        feature_cols = [col for col in FEATURES if col in df.columns]
        if not feature_cols:
            raise ValueError(f'{city}: kullanılabilir özellik sütunu bulunamadı.')
        missing_features = [col for col in FEATURES if col not in df.columns]
        if missing_features:
            print(f'Uyarı: {city} için özellik sütunları eksik: {missing_features}')
        columns = list(dict.fromkeys([TARGET] + feature_cols))
        df = df.dropna(subset=['datetime'])[['datetime'] + columns].copy()
        df = df.sort_values('datetime').drop_duplicates('datetime', keep='last').reset_index(drop=True)
        df.insert(1, 'city', city)
        return df, feature_cols

    city_frames, summary = {}, []
    for city, path in CITY_FILES.items():
        df, features = load_city(path, city)
        city_frames[city] = (df, features)
        if RUN_ROLLING:
            for fold in range(1, len(ROLLING_FOLDS) + 1):
                prepare_data(df, features, TARGET, LOOKBACK, fold=fold)
        summary.append({'city': city, 'rows': len(df), 'start': df['datetime'].min(),
                        'end': df['datetime'].max(), 'features': ','.join(features)})
    summary_df = pd.DataFrame(summary)
    processed_dir = OUTPUT_DIR / 'processed'
    processed_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(processed_dir / 'summary.csv', index=False)
    display(summary_df)
    """),
    markdown("""
    ## Standart modeller, GA ve eşit bütçeli rastgele arama

    Her şehir–mimari çifti için önce GA'sız **standart** model `STANDARD_PARAMS`
    değerleriyle eğitilir. Ardından GA ve rastgele arama aynı mimari/arama alanında
    çalışır. Rastgele aramanın bütçesi, GA'nın değerlendirdiği benzersiz aday
    sayısına eşitlenir; standart ayar iki aramada da ortak adaydır. Kromozomlar LSTM birim sayısı,
    dropout, öğrenme hızı ve batch büyüklüğünü; CNN-LSTM için ayrıca filtre sayısını
    içerir. Turnuva seçimi, tekdüze çaprazlama, gen başına mutasyon ve elitizm kullanılır.
    Uygunluk doğrulama RMSE'sidir; test verisi aday seçimine girmez.

    Varsayılan 10 aday × 5 nesil, 9 GA araması ve aynı bütçeli 9 rastgele arama için
    toplamda en fazla 900 aday eğitimi ve 27 nihai ağ eğitimi anlamına gelir.
    Çoklu dönem/tohum seçeneği bu bütçeyi en fazla 9 katına çıkarabilir.
    GPU ile bile uzun sürebilir. Aday skorları Drive'a kaydedilir. Kesintiden sonra aynı ayarlarla
    hücreleri yeniden çalıştırmak tamamlanan adayları kullanır. Veri veya eğitim
    ayarları değişirse yeni bir `OUTPUT_DIR` seçin.
    """),
    code("def run_comparison(city_data, OUTPUT_DIR, SEED):\n" + textwrap.indent(textwrap.dedent("""
    import json
    from time import perf_counter

    def save_result(city, model_name, label, optimization, params, model, history, data,
                    features, val_rmse, search_evaluations=None, search_seconds=None):
        prefix = {'ga': 'ga', 'standard': 'standard', 'random': 'random'}[optimization]
        result_dir = OUTPUT_DIR / f"{prefix}_{model_name.lower().replace('-', '_')}"
        result_dir.mkdir(parents=True, exist_ok=True)
        metrics, actual, predicted = evaluate_test(model, data)
        pd.DataFrame({'datetime': data['test_times'], 'y_true': actual, 'y_pred': predicted}
                     ).to_csv(result_dir / f'{city}_predictions.csv', index=False)
        pd.DataFrame(history.history).to_csv(result_dir / f'{city}_history.csv', index=False)
        model.save(result_dir / f'{city}_model.keras')
        joblib.dump({'x_scaler': data['x_scaler'], 'y_scaler': data['y_scaler'],
                     'features': features, 'target': TARGET, 'lookback': LOOKBACK},
                    result_dir / f'{city}_scalers.joblib')
        with (result_dir / f'{city}_parameters.json').open('w', encoding='utf-8') as file:
            json.dump({'parameters': params, 'validation_rmse': val_rmse, 'seed': SEED,
                       'epochs': EPOCHS, 'patience': PATIENCE}, file, indent=2)
        return {'model': label, 'base_model': model_name, 'optimization': optimization,
                'city': city, **metrics, 'validation_rmse': val_rmse, 'lookback': LOOKBACK,
                'features': ','.join(features), 'parameters': json.dumps(params, sort_keys=True),
                'search_evaluations': search_evaluations, 'search_seconds': search_seconds}

    results = []
    for city, (data, features) in city_data.items():
        metrics, actual, predicted = evaluate_persistence(data, TARGET)
        persistence_dir = OUTPUT_DIR / 'persistence_24'
        persistence_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'datetime': data['test_times'], 'y_true': actual, 'y_pred': predicted}
                     ).to_csv(persistence_dir / f'{city}_predictions.csv', index=False)
        results.append({'model': PERSISTENCE_MODEL, 'base_model': PERSISTENCE_MODEL,
                        'optimization': 'baseline', 'city': city, **metrics,
                        'validation_rmse': None, 'lookback': PERSISTENCE_LAG,
                        'features': TARGET,
                        'parameters': json.dumps({'lag_records': PERSISTENCE_LAG}, sort_keys=True)})
        pd.DataFrame(results).to_csv(OUTPUT_DIR / 'partial_comparison.csv', index=False)
        for model_name in MODEL_NAMES:
            print(f'\\nStandart eğitim (GA yok): {city} / {model_name}')
            std_params = dict(STANDARD_PARAMS[model_name])
            std_model, std_history, std_val = fit_candidate(
                model_name, std_params, data, SEED, EPOCHS, PATIENCE)
            results.append(save_result(city, model_name, model_name, 'standard', std_params,
                                       std_model, std_history, data, features, std_val))
            del std_model
            pd.DataFrame(results).to_csv(OUTPUT_DIR / 'partial_comparison.csv', index=False)

            print(f'\\nGA optimizasyonu: {city} / {model_name}')
            space = search_space(model_name)
            search_settings = {
                'population_size': POPULATION_SIZE,
                'generations': GENERATIONS,
                'elite_count': ELITE_COUNT,
                'mutation_rate': MUTATION_RATE,
            }
            fingerprint = data_fingerprint(
                data, model_name, space, SEED, EPOCHS, PATIENCE, search_settings)
            search_dir = OUTPUT_DIR / 'ga_search' / city / model_name.lower().replace('-', '_')
            def fitness(params):
                candidate, _, val_rmse = fit_candidate(model_name, params, data, SEED, EPOCHS, PATIENCE)
                del candidate
                return val_rmse
            ga_resumed = (search_dir / 'checkpoint.json').exists()
            ga_started = perf_counter()
            best, best_score, ga_history, cache = genetic_search(
                model_name, fitness, SEED, POPULATION_SIZE, GENERATIONS,
                search_dir / 'checkpoint.json', fingerprint, ELITE_COUNT, MUTATION_RATE)
            ga_search_seconds = None if ga_resumed else perf_counter() - ga_started
            pd.DataFrame(ga_history).to_csv(search_dir / 'generations.csv', index=False)
            with (search_dir / 'best.json').open('w', encoding='utf-8') as file:
                json.dump({'parameters': best, 'search_validation_rmse': best_score,
                           'population_size': POPULATION_SIZE, 'generations': GENERATIONS,
                           'elite_count': ELITE_COUNT, 'mutation_rate': MUTATION_RATE,
                           'seed': SEED, 'epochs': EPOCHS, 'patience': PATIENCE,
                           'unique_evaluations': ga_history[-1]['unique_evaluations'],
                           'cached_candidates': len(cache),
                           'search_seconds': ga_search_seconds}, file, indent=2)
            best_model, best_history, final_val = fit_candidate(
                model_name, best, data, SEED, EPOCHS, PATIENCE)
            results.append(save_result(city, model_name, 'GA-' + model_name, 'ga', best,
                                       best_model, best_history, data, features, final_val,
                                       ga_history[-1]['unique_evaluations'], ga_search_seconds))
            del best_model
            pd.DataFrame(results).to_csv(OUTPUT_DIR / 'partial_comparison.csv', index=False)

            random_budget = ga_history[-1]['unique_evaluations']
            random_settings = {'method': 'random', 'evaluation_budget': random_budget,
                               'population_size': POPULATION_SIZE, 'generations': GENERATIONS}
            random_fingerprint = data_fingerprint(
                data, model_name, space, SEED, EPOCHS, PATIENCE, random_settings)
            random_dir = OUTPUT_DIR / 'random_search' / city / model_name.lower().replace('-', '_')
            random_dir.mkdir(parents=True, exist_ok=True)
            print(f'\\nRastgele arama: {city} / {model_name} ({random_budget} benzersiz aday)')
            random_resumed = (random_dir / 'checkpoint.json').exists()
            random_started = perf_counter()
            random_best, random_score, random_history, random_cache = random_search(
                model_name, fitness, SEED, random_budget,
                random_dir / 'checkpoint.json', random_fingerprint)
            random_search_seconds = None if random_resumed else perf_counter() - random_started
            pd.DataFrame(random_history).to_csv(random_dir / 'evaluations.csv', index=False)
            with (random_dir / 'best.json').open('w', encoding='utf-8') as file:
                json.dump({'parameters': random_best, 'search_validation_rmse': random_score,
                           'evaluation_budget': random_budget,
                           'unique_evaluations': random_history[-1]['unique_evaluations'],
                           'cached_candidates': len(random_cache), 'seed': SEED,
                           'epochs': EPOCHS, 'patience': PATIENCE,
                           'search_seconds': random_search_seconds}, file, indent=2)
            random_model, random_fit_history, random_val = fit_candidate(
                model_name, random_best, data, SEED, EPOCHS, PATIENCE)
            results.append(save_result(
                city, model_name, 'Random-' + model_name, 'random', random_best,
                random_model, random_fit_history, data, features, random_val,
                random_budget, random_search_seconds))
            del random_model
            pd.DataFrame(results).to_csv(OUTPUT_DIR / 'partial_comparison.csv', index=False)

    comparison = pd.DataFrame(results).sort_values(['city', 'rmse']).reset_index(drop=True)
    comparison.to_csv(OUTPUT_DIR / 'model_comparison.csv', index=False)
    return comparison
    """).strip(), "    ") + "\n\n" + textwrap.dedent("""
    runs = []
    plans = [(fold, seed) for fold in range(1, len(ROLLING_FOLDS) + 1)
             for seed in ROLLING_SEEDS] if RUN_ROLLING else [(None, SEED)]
    for fold, seed in plans:
        run_dir = OUTPUT_DIR / 'rolling' / f'fold_{fold:02d}' / f'seed_{seed}' if RUN_ROLLING else OUTPUT_DIR
        processed_dir = run_dir / 'processed'
        processed_dir.mkdir(parents=True, exist_ok=True)
        city_data = {}
        for city, (df, features) in city_frames.items():
            data = prepare_data(df, features, TARGET, LOOKBACK, fold=fold)
            city_data[city] = (data, features)
            data['clean'].to_csv(processed_dir / f'{city}_clean.csv', index=False)
            with (processed_dir / f'{city}_split.json').open('w', encoding='utf-8') as file:
                json.dump(data['split_metadata'], file, indent=2)
        comparison = run_comparison(city_data, run_dir, seed)
        runs.append((fold, seed, run_dir, comparison))
        if RUN_ROLLING:
            partial = pd.concat([frame.assign(fold=f, seed=s) for f, s, _, frame in runs],
                                ignore_index=True)
            partial.to_csv(OUTPUT_DIR / 'rolling' / 'rolling_partial.csv', index=False)
    if RUN_ROLLING:
        summarize_rolling_results(partial, OUTPUT_DIR / 'rolling')
        print('Çoklu dönem/tohum özeti:', OUTPUT_DIR / 'rolling' / 'rolling_summary.csv')
    else:
        display(comparison)
    """)),
    markdown("""
    ## Raporlar

    RMSE ve MAE düşük, R² yüksek olduğunda sonuç daha iyidir. Kaynak projedeki MAPE
    tanımı sıfıra yakın GSI değerlerinde aşırı büyüyebilir; tek başına kullanmayın.
    GA sonuçları test kümesine göre değil, doğrulama kümesine göre seçilmiştir.
    `ga_vs_standard_improvement.csv` her şehir ve mimari için GA'nın standart modele
    göre; `ga_vs_random_improvement.csv` ise aynı aday bütçeli rastgele aramaya
    göre RMSE/MAE iyileşme yüzdesini (pozitif = GA daha iyi) ve R² farkını verir.
    Tek bir çalışma veya GA kullanımı bilimsel özgünlük ya da üstünlük garantilemez.
    """),
    code("def generate_reports(comparison, OUTPUT_DIR):\n" + textwrap.indent(textwrap.dedent("""
    reports_dir = OUTPUT_DIR / 'reports'
    reports_dir.mkdir(parents=True, exist_ok=True)
    best_per_city = comparison.loc[comparison.groupby('city')['rmse'].idxmin()].sort_values('city')
    averages = comparison.groupby('model', as_index=False)[['mae', 'rmse', 'mape', 'r2']].mean().sort_values('rmse')
    best_per_city.to_csv(reports_dir / 'best_model_per_city.csv', index=False)
    averages.to_csv(reports_dir / 'average_metrics_by_model.csv', index=False)
    model_order = [m for m in MODEL_NAMES + tuple('GA-' + m for m in MODEL_NAMES)
                   + tuple('Random-' + m for m in MODEL_NAMES) + (PERSISTENCE_MODEL,)
                   if m in set(comparison['model'])]
    for metric in ['mae', 'rmse', 'mape', 'r2']:
        comparison.pivot(index='city', columns='model', values=metric)[model_order].to_csv(
            reports_dir / f'pivot_{metric}.csv')
    neural_results = comparison[comparison['optimization'].isin(['standard', 'ga', 'random'])]
    def compare_groups(reference, candidate):
        wide = neural_results[neural_results['optimization'].isin([reference, candidate])].pivot_table(
            index=['city', 'base_model'], columns='optimization', values=['mae', 'rmse', 'r2'])
        result = pd.DataFrame(index=wide.index)
        for metric in ['mae', 'rmse', 'r2']:
            result[f'{reference}_{metric}'] = wide[(metric, reference)]
            result[f'{candidate}_{metric}'] = wide[(metric, candidate)]
        for metric in ['mae', 'rmse']:
            result[f'{metric}_improvement_%'] = (
                (result[f'{reference}_{metric}'] - result[f'{candidate}_{metric}'])
                / result[f'{reference}_{metric}'].replace(0, np.nan) * 100)
        result['r2_change'] = result[f'{candidate}_r2'] - result[f'{reference}_r2']
        return result.reset_index()

    standard_vs_ga = compare_groups('standard', 'ga')
    ga_vs_random = compare_groups('random', 'ga')
    standard_vs_ga.to_csv(reports_dir / 'ga_vs_standard_improvement.csv', index=False)
    ga_vs_random.to_csv(reports_dir / 'ga_vs_random_improvement.csv', index=False)
    plt.style.use('seaborn-v0_8-whitegrid')
    ax = averages.plot.bar(x='model', y='rmse', legend=False, title='Average RMSE by Model', figsize=(10, 5))
    ax.set_ylabel('RMSE')
    ax.figure.tight_layout()
    ax.figure.savefig(reports_dir / 'avg_rmse_by_model.png', dpi=150)
    plt.show()
    for metric in ['rmse', 'r2']:
        ax = comparison.pivot(index='city', columns='model', values=metric)[model_order].plot.bar(
            title=f'{metric.upper()} by City and Model', figsize=(12, 6), rot=0)
        ax.set_ylabel(metric.upper())
        ax.figure.tight_layout()
        ax.figure.savefig(reports_dir / f'{metric}_by_city_model.png', dpi=150)
        plt.show()
    ax = standard_vs_ga.pivot(index='city', columns='base_model', values='rmse_improvement_%').plot.bar(
        title='RMSE Improvement of GA over Standard Models (%)', figsize=(10, 6), rot=0)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_ylabel('RMSE improvement (%)')
    ax.figure.tight_layout()
    ax.figure.savefig(reports_dir / 'ga_rmse_improvement.png', dpi=150)
    plt.show()
    ax = ga_vs_random.pivot(index='city', columns='base_model', values='rmse_improvement_%').plot.bar(
        title='RMSE Improvement of GA over Equal-Budget Random Search (%)',
        figsize=(10, 6), rot=0)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_ylabel('RMSE improvement (%)')
    ax.figure.tight_layout()
    ax.figure.savefig(reports_dir / 'ga_vs_random_rmse_improvement.png', dpi=150)
    plt.show()
    print('Şehir bazında en iyi modeller:')
    display(best_per_city)
    print('Model bazında ortalama metrikler:')
    display(averages)
    print('GA ile standart modellerin karşılaştırması:')
    display(standard_vs_ga)
    print('GA ile eşit bütçeli rastgele arama karşılaştırması:')
    display(ga_vs_random)
    print('Sonuçlar:', OUTPUT_DIR)
    """).strip(), "    ") + "\n\n" + textwrap.dedent("""
    for fold, seed, run_dir, comparison in runs:
        print(f'Dönem: {fold}, tohum: {seed}')
        generate_reports(comparison, run_dir)
    if RUN_ROLLING:
        display(pd.read_csv(OUTPUT_DIR / 'rolling' / 'rolling_summary.csv'))
    """)),
]

notebook = {
    "cells": cells,
    "metadata": {"colab": {"provenance": []},
                 "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 4,
}
(ROOT / "notebooks/solar_energy_colab.ipynb").write_text(
    json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
