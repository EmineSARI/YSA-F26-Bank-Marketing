# Yapay Sinir Ağları F26 — Dönem ödevi
# Emine SARI
# Bank Marketing: vadeli mevduat aboneliğinin tahmin edilmesi
# Veri seti: UCI Machine Learning Repository, bank-full.csv



# ================================================================
# 1. Kütüphanelerin içe aktarılması
# ================================================================

from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier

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
df = pd.read_csv(P / 'bank-full.csv', sep=';')

# Hedef değişken: yes = 1 (abone), no = 0 (abone değil).
y = df.y.eq('yes').astype(int)

# Tahmin görüşme öncesinde yapıldığı için görüşme süresini çıkar.
# Hedef sütunun da girdi matrisinden çıkarılması gerekir.
X = df.drop(columns=['y', 'duration'])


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


# ================================================================
# 5. Makine öğrenmesi modelleri ve ANN mimarileri
# ================================================================

# Beş algoritma ailesi, altı model yapılandırması.
# İlk dört modelde sınıf dengesizliğine karşı dengeli ağırlıklar
# kullanılır. ANN modellerinde önceki deneydeki gibi kullanılmaz.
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

    # Model 5 / ANN denemesi 1: 32 nöronlu tek gizli katman.
    # Varsayılan aktivasyon ReLU, optimizasyon Adam.
    'ANN-32': MLPClassifier(
        hidden_layer_sizes=(32,),
        max_iter=40,
        random_state=42,
    ),

    # Model 5 / ANN denemesi 2: 64 ve 32 nöronlu iki gizli katman.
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
rows = []
scores = {}
preds = {}

# Her model AYNI eğitim, doğrulama ve test kümelerini kullanır.
for name, m in models.items():
    m.fit(A, y.iloc[a])
    print(name, flush=True)

    # Doğrulama: model karşılaştırması; test: sonuç değerlendirmesi.
    for split, Z, idx in [('val', V, v), ('test', T, t)]:

        # p: modelin tahmin ettiği 0/1 sınıf etiketi.
        p = m.predict(Z)

        # ROC-AUC için pozitif sınıf olasılığı kullanılır.
        # LinearSVC olasılık üretmediği için karar skoru kullanılır.
        s = (
            m.predict_proba(Z)[:, 1]
            if hasattr(m, 'predict_proba')
            else m.decision_function(Z)
        )

        # Pozitif sınıfa yönelik metrikler: precision, recall, F1.
        # Accuracy tek başına dengesiz veriyi açıklamaya yetmez.
        rows.append([
            name,
            split,
            accuracy_score(y.iloc[idx], p),
            precision_score(y.iloc[idx], p, zero_division=0),
            recall_score(y.iloc[idx], p),
            f1_score(y.iloc[idx], p),
            roc_auc_score(y.iloc[idx], s),
        ])

        # ROC eğrisi ve karmaşıklık matrisi için test çıktılarını sakla.
        if split == 'test':
            scores[name] = s
            preds[name] = p


# ================================================================
# 7. Sonuç tablosunun kaydedilmesi ve veri keşfi özeti
# ================================================================

# Her model için validation ve test olmak üzere iki satır oluşturulur.
r = pd.DataFrame(
    rows,
    columns=['model', 'split', 'accuracy', 'precision', 'recall', 'f1', 'auc'],
)

# Sonuçları dosyaya kaydet ve ekrana yazdır.
r.to_csv(P / 'sonuclar.csv', index=False)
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

r[r.split == 'test'].set_index('model')[['f1', 'auc']].plot.bar(rot=20)
plt.ylim(0, 1)
save('02_performans')


# ================================================================
# 11. Grafik 3: Modellerin test ROC eğrileri
# ================================================================

# Her modelin gerçek test skorlarından ROC eğrisini hesapla.
for n, s in scores.items():
    fpr, tpr, _ = roc_curve(y.iloc[t], s)
    plt.plot(fpr, tpr, label=n)

# Rastgele sıralayıcının referans çizgisi.
plt.plot([0, 1], [0, 1], '--')
plt.xlabel('Yanlış pozitif oranı')
plt.ylabel('Doğru pozitif oranı')
plt.legend()
save('03_roc')


# ================================================================
# 12. Model seçimi ve grafik 4: Karmaşıklık matrisi
# ================================================================

# En iyi modeli TEST verisine göre değil, VALIDATION F1 skoruna
# göre seç. Seçilen modelin test sonuçlarını ayrıca göster.
best = r[r.split == 'val'].sort_values('f1', ascending=False).iloc[0].model

ConfusionMatrixDisplay(
    confusion_matrix(y.iloc[t], preds[best])
).plot()

plt.title(best)
save('04_matris')

# Seçilen model ve test karmaşıklık matrisi.
print('BEST', best, confusion_matrix(y.iloc[t], preds[best]))
