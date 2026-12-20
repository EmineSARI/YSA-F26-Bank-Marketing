# Yapay Sinir Ağları F26 — Dönem ödevi
# Emine SARI
# Bank Marketing: vadeli mevduat aboneliğinin tahmin edilmesi
# Veri seti: UCI Machine Learning Repository, bank-full.csv
# Amaç: Müşterinin vadeli mevduat ürününe abone olup olmayacağını
# görüşme öncesinde bilinebilen bilgilerden tahmin etmek (ikili sınıflandırma).
# Yönerge: en az beş farklı algoritma ailesi; altı algoritma ve yedi model:
# LR (istatistiksel/doğrusal), DT ve RF (ağaç ve ağaç topluluğu),
# SVM (marj tabanlı), KNN (komşuluk/uzaklık), ANN (sinir ağı).
# Her model aynı 70/15/15 veri bölünmesi ve aynı ön işlemeyi kullanır.
# ANN'nin iki mimarisi tek algoritma ailesinin iki ayrı denemesidir.



# ================================================================
# 1. Kütüphanelerin içe aktarılması
# ================================================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import sklearn
import platform
import json

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# ================================================================
# 2. Veri setinin okunması ve problem tanımı
# ================================================================

# Python dosyasının konumunu veya Notebook'un çalışma klasörünü kullan.
P = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()

# bank-full.csv dosyasında ayraç olarak noktalı virgül kullanılır.
data_file = P / 'bank-full.csv'
if not data_file.is_file():
    raise FileNotFoundError(f"Veri dosyası bulunamadı: {data_file}")
df = pd.read_csv(data_file, sep=';')
if not {'y', 'duration'}.issubset(df.columns):
    raise ValueError("Beklenen UCI Bank Marketing sütunları bulunamadı.")
if set(df['y'].unique()) != {'yes', 'no'}:
    raise ValueError("Hedef değişken yalnızca yes/no olmalıdır.")
# NaN ve birebir aynı kayıtların sayısı. 'unknown' ayrı bir kategoridir.
print("Veri boyutu:", df.shape)
print("Sütun türleri:\n", df.dtypes)
print("İlk 5 kayıt:\n", df.head())
print("NaN sayısı:", df.isna().sum().sum())
print("Tam tekrar sayısı:", df.duplicated().sum())
print("Kategorik alanlarda unknown sayısı:\n",
      df.select_dtypes(include='object').eq('unknown').sum())
print("Sayısal alanların özeti:\n", df.describe().round(2))
# Eğitim öncesi veri kalitesi özeti; hedef veya duration eğitim girdisi olmaz.
if df.isna().any().any():
    raise ValueError("Beklenmeyen NaN bulundu; veri ön işleme yeniden incelenmeli.")

# Hedef değişken: yes = 1 (abone), no = 0 (abone değil).
y = df.y.eq('yes').astype(int)

# Tahmin görüşme öncesinde yapıldığı için görüşme süresini çıkar.
# Hedef sütunun da girdi matrisinden çıkarılması gerekir.
X = df.drop(columns=['y', 'duration'])
print("Hedef dağılımı:\n", y.value_counts())
print("Hedef oranları (%):\n", (100 * y.value_counts(normalize=True)).round(2))
assert 'duration' not in X.columns and 'y' not in X.columns


# ================================================================
# 3. Eğitim, doğrulama ve test kümelerinin oluşturulması
# ================================================================

# İlk ayrım: %70 eğitim, %30 geçici değerlendirme kümesi.
# stratify, dengesiz hedef sınıf oranlarını yaklaşık olarak korur.
a, b = train_test_split(
    np.arange(len(df)),
    test_size=.30,
    random_state=42,
    stratify=y,
)

# Geçici kümeyi eşit iki parçaya böl: %15 validation, %15 test.
v, t = train_test_split(
    b,
    test_size=.5,
    random_state=42,
    stratify=y.iloc[b],
)


# Kümelerin çakışmadığını ve tüm kayıtları kapsadığını kontrol et.
assert not (set(a) & set(v) or set(a) & set(t) or set(v) & set(t))
assert len(a) + len(v) + len(t) == len(df)
for split, idx in [('train', a), ('val', v), ('test', t)]:
    print(split, len(idx), y.iloc[idx].value_counts().sort_index().to_dict())
# Orijinal satır numaraları ile deneyi yeniden üretmek mümkün.
pd.DataFrame({'satir_indeksi': np.concatenate([a, v, t]),
              'kume': np.repeat(['train', 'val', 'test'], [len(a), len(v), len(t)])
              }).to_csv(P / 'veri_ayrimi.csv', index=False)

# ================================================================
# 4. Ortak veri ön işleme (preprocessing)
# ================================================================

# Kategorik ve sayısal sütunları belirle.
# "unknown" değerleri ayrı kategori olarak korunur.
cat = X.select_dtypes(include='object').columns
num = X.columns.difference(cat)

# Sayısal özellikleri standartlaştır; kategorik özellikleri
# one-hot encoding ile ayrı ikili sütunlara dönüştür.
pre = ColumnTransformer([
    ('num', StandardScaler(), num),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
])

# Dönüşüm parametreleri SADECE eğitim verisinden öğrenilir.
# Validation ve test verisi yalnızca aynı dönüşümden geçirilir.
A = pre.fit_transform(X.iloc[a])
V = pre.transform(X.iloc[v])
T = pre.transform(X.iloc[t])
print("Sayısal sütunlar:", list(num))
print("Kategorik sütunlar:", list(cat))
print("Ortak dönüştürülmüş matris boyutları:", A.shape, V.shape, T.shape)
pd.Series(pre.get_feature_names_out(), name='model_girdisi').to_csv(
    P / 'ozellikler.csv', index=False)
assert A.shape[1] == V.shape[1] == T.shape[1]


# ================================================================
# 5. Makine öğrenmesi modelleri ve ANN mimarileri
# ================================================================

# Altı algoritma, yedi model yapılandırması; geniş sınıflandırmada en az beş ayrı aile.
# İlk dört modelde sınıf dengesizliğine karşı dengeli ağırlıklar
# kullanılır. KNN ve ANN modellerinde sınıf ağırlığı kullanılmaz.
models = {

    # Model 1: Lojistik regresyon — doğrusal sınıflandırıcı.
    'LR': LogisticRegression(
        class_weight='balanced',
        max_iter=500,
    ),

    # Model 2: Karar ağacı — maksimum derinlik 7.
    'DT': DecisionTreeClassifier(
        max_depth=7,
        class_weight='balanced',
        random_state=42,
    ),

    # Model 3: Rastgele orman — 80 ağaçtan oluşan topluluk.
    'RF': RandomForestClassifier(
        n_estimators=80,
        max_depth=12,
        class_weight='balanced',
        random_state=42,
        n_jobs=2,
    ),

    # Model 4: Doğrusal destek vektör makinesi.
    'SVM': LinearSVC(
        class_weight='balanced',
        dual=False,
        random_state=42,
    ),

    # Model 5: K-En Yakın Komşu (KNN) — örnek/uzaklık tabanlı öğrenme.
    # k=15 önceden sabitlenir; test verisine göre ayarlanmaz.
    # Öklid (p=2) uzaklığı ve mesafe ağırlıklı komşu oylaması.
    # Bu yöntem eğitim örneklerini saklar, parametre öğrenmez.
    # Standardizasyon, farklı ölçeklerdeki sayısal girdilerin uzaklığa
    # orantısız biçimde hâkim olmasını azaltır. Sınıf ağırlığı yoktur.
    'KNN': KNeighborsClassifier(
        n_neighbors=15,
        weights='distance',
        metric='minkowski',
        p=2,
        algorithm='brute',
        n_jobs=2,
    ),

    # Model 6 / ANN denemesi 1: 32 nöronlu tek gizli katman.
    # Varsayılan aktivasyon ReLU, optimizasyon Adam.
    'ANN-32': MLPClassifier(
        hidden_layer_sizes=(32,),
        max_iter=40,
        random_state=42,
    ),

    # Model 6 / ANN denemesi 2: 64 ve 32 nöronlu iki gizli katman.
    # Aynı ANN ayarları; yalnızca gizli katman mimarisi farklı.
    'ANN-64-32': MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=40,
        random_state=42,
    ),
}


# ================================================================
# 6. Model eğitimi ve performans ölçütlerinin hesaplanması
# ================================================================

# rows: metrikler; scores: test skorları; preds: test etiketleri.
# KNN'nin eğitimi örnekleri saklar; tahmin sırasında mesafe hesaplar.
# Diğer modeller fit() sırasında katsayıları, ağları veya ağaçları öğrenir.
rows = []
scores = {}
preds = {}
metrics_columns = ['model', 'split', 'accuracy', 'precision', 'recall', 'f1', 'auc']

def evaluate(name, m, split, Z, idx):
    """Aynı işlemlerle her sınıflandırıcının ilgili kümedeki 5 ölçütünü hesapla."""
    actual = y.iloc[idx]
    # predict(): sınıf etiketi (0 hayır, 1 evet).
    p = m.predict(Z)
    # predict_proba(): pozitif sınıf skoru; SVM için decision_function.
    # AUC skorlarla, diğer ölçütler varsayılan eşikte sınıf etiketleriyle ölçülür.
    s = (
        m.predict_proba(Z)[:, 1]
        if hasattr(m, 'predict_proba')
        else m.decision_function(Z)
    )
    rows.append([
        name, split,
        accuracy_score(actual, p),                      # Doğru tahmin / toplam
        precision_score(actual, p, zero_division=0),   # TP / (TP + FP)
        recall_score(actual, p, zero_division=0),       # TP / (TP + FN)
        f1_score(actual, p, zero_division=0),          # Precision/recall harmonik ort.
        roc_auc_score(actual, s),                      # Skorların sıralama başarısı
    ])
    if split == 'test':
        scores[name] = s
        preds[name] = p

# AŞAMA A: Eğitim ve doğrulama. Teste henüz başvurulmaz.
for name, m in models.items():
    print("Eğitiliyor:", name, flush=True)
    m.fit(A, y.iloc[a])
    evaluate(name, m, 'val', V, v)
    if name.startswith('ANN'):
        print("ANN iterasyon sayısı:", m.n_iter_,
              "Son eğitim kaybı:", round(m.loss_, 6))

# AŞAMA B: En iyi model yalnızca doğrulama başarısıyla seçilir.
validation = pd.DataFrame(rows, columns=metrics_columns)
best = validation.sort_values('f1', ascending=False).iloc[0].model
print("Doğrulama F1 ile seçilen model:", best)

# AŞAMA C: Ayarlar artık sabittir; bütün adaylar testte karşılaştırılır.
# Test sonuçlarından yeni model/hiperparametre seçilmez.
for name, m in models.items():
    evaluate(name, m, 'test', T, t)


# ================================================================
# 7. Sonuç tablosunun kaydedilmesi ve veri keşfi özeti
# ================================================================

# Her model için validation ve test olmak üzere iki satır oluşturulur.
r = pd.DataFrame(
    rows,
    columns=metrics_columns,
)

# Önceki raporlarla aynı satır sırasını kullan.
r['model'] = pd.Categorical(r['model'], categories=list(models), ordered=True)
r['split'] = pd.Categorical(r['split'], categories=['val', 'test'], ordered=True)
r = r.sort_values(['model', 'split']).reset_index(drop=True)
# Her aday ve her küme için sonuçların varlığını doğrula.
assert len(r) == 2 * len(models)
assert r[['accuracy', 'precision', 'recall', 'f1', 'auc']].notna().all().all()
r.to_csv(P / 'sonuclar.csv', index=False)
for split, label in [('val', 'dogrulama'), ('test', 'test')]:
    r[r.split == split].drop(columns='split').to_csv(P / f'{label}_sonuclari.csv', index=False)
# Testte tüm modellerin TN/FP/FN/TP sayıları ve gerçek skorları saklanır.
matrix_rows = []
pred_table = pd.DataFrame({'satir_indeksi': t, 'gercek_y': y.iloc[t].to_numpy()})
for name in models:
    tn, fp, fn, tp = confusion_matrix(y.iloc[t], preds[name], labels=[0,1]).ravel()
    matrix_rows.append([name, tn, fp, fn, tp])
    pred_table[f'{name}_etiket'] = preds[name]
    pred_table[f'{name}_skor'] = scores[name]
pd.DataFrame(matrix_rows, columns=['model','TN','FP','FN','TP']).to_csv(
    P / 'karmasiklik_matrisleri.csv', index=False)
pred_table.to_csv(P / 'test_tahminleri.csv', index=False)
# Deneyin yeniden üretilmesine yardımcı olan yazılım sürümleri.
metadata = {
    'python': platform.python_version(), 'numpy': np.__version__,
    'pandas': pd.__version__, 'scikit-learn': sklearn.__version__,
    'matplotlib': matplotlib.__version__, 'seed': 42,
    'veri_boyutu': list(df.shape), 'girdi_boyutu': A.shape[1],
    'train_val_test': [len(a), len(v), len(t)],
    'secilen_model': str(best), 'secim_olcutu': 'validation F1',
    'KNN': {'k': 15, 'weights': 'distance', 'metric': 'euclidean'},
}
(P / 'deney_bilgileri.json').write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
print(r.to_string(index=False))

# Ham veri boyutu, sınıf sayıları, küme sayıları, eksik değerler,
# yinelenen satırlar ve dönüştürülmüş eğitim matrisi boyutu.
print(
    df.shape,
    y.value_counts(),
    len(a),
    len(v),
    len(t),
    df.isna().sum().sum(),
    df.duplicated().sum(),
    A.shape,
    flush=True,
)


# ================================================================
# 8. Grafikler için çıktı klasörü ve yardımcı fonksiyon
# ================================================================

G = P / 'Grafikler'
G.mkdir(exist_ok=True)


def save(n):
    # Aktif grafiği 600 DPI çözünürlükle kaydet ve kapat.
    plt.tight_layout()
    plt.savefig(G / (n + '.png'), dpi=600)
    plt.close()


# ================================================================
# 9. Grafik 1: Hedef değişkenin sınıf dağılımı
# ================================================================

y.value_counts().sort_index().plot.bar(rot=0)
plt.xticks([0, 1], ['Hayır', 'Evet'])
plt.ylabel('Gözlem')
save('01_dagilim')


# ================================================================
# 10. Grafik 2: Test kümesindeki F1 ve ROC-AUC karşılaştırması
# ================================================================

r[r.split == 'test'].set_index('model')[['f1', 'auc']].plot.bar(
    rot=20, figsize=(8, 4.5), color=['#215b8b', '#e09f3e'])
plt.ylabel('Metrik değeri')
plt.legend(['F1', 'ROC-AUC'], loc='upper center', bbox_to_anchor=(0.5, 1.13), ncol=2)
plt.xlabel('Model')
plt.ylim(0, 1)
save('02_performans')


# ================================================================
# 11. Grafik 3: Modellerin test ROC eğrileri
# ================================================================

# Her modelin gerçek test skorlarından ROC eğrisini hesapla.
plt.figure(figsize=(7, 5.2))
for n, s in scores.items():
    fpr, tpr, _ = roc_curve(y.iloc[t], s)
    auc = roc_auc_score(y.iloc[t], s)
    plt.plot(fpr, tpr, label=f'{n} ({auc:.3f})', linewidth=1.7)

# Rastgele sıralayıcının referans çizgisi.
plt.plot([0, 1], [0, 1], '--')
plt.xlabel('Yanlış pozitif oranı')
plt.ylabel('Doğru pozitif oranı')
plt.legend(loc='lower right', fontsize=8)
save('03_roc')


# ================================================================
# 12. Model seçimi ve grafik 4: Karmaşıklık matrisi
# ================================================================

# En iyi modeli TEST verisine göre değil, VALIDATION F1 skoruna
# göre seç. Seçilen modelin test sonuçlarını ayrıca göster.
# Seçim 6. bölümde doğrulama üzerinden yapıldı; yeniden seçim yapılmaz.
ConfusionMatrixDisplay(
    confusion_matrix(y.iloc[t], preds[best])
).plot()

plt.title(best)
save('04_matris')

# Seçilen model ve test karmaşıklık matrisi.
print('BEST', best, confusion_matrix(y.iloc[t], preds[best]))

# ================================================================
# 13. Ek grafikler: tüm ölçütler ve ANN mimari karşılaştırması
# ================================================================
test_metrics = r[r.split == 'test'].set_index('model')
test_metrics[['accuracy','precision','recall','f1','auc']].plot.bar(
    rot=25, figsize=(10, 5))
plt.ylim(0, 1)
plt.ylabel('Metrik değeri')
plt.xlabel('Model')
plt.legend(['Accuracy','Precision','Recall','F1','ROC-AUC'], fontsize=8)
save('05_tum_test_metrikleri')

test_metrics.loc[['ANN-32','ANN-64-32'], ['precision','recall','f1']].plot.bar(
    rot=0, color=['#215b8b','#e09f3e','#3a8c72'], figsize=(6,4))
plt.ylim(0, 1)
plt.ylabel('Metrik değeri')
plt.xlabel('ANN mimarisi')
save('06_ann_karsilastirma')

print("\nAnaliz tamamlandı. Tablolar ve 600 DPI grafikler kaydedildi.")
