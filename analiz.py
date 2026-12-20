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
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,roc_curve,confusion_matrix,ConfusionMatrixDisplay
P=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
df=pd.read_csv(P/'bank-full.csv',sep=';'); y=df.y.eq('yes').astype(int); X=df.drop(columns=['y','duration']); a,b=train_test_split(np.arange(len(df)),test_size=.30,random_state=42,stratify=y); v,t=train_test_split(b,test_size=.5,random_state=42,stratify=y.iloc[b]); cat=X.select_dtypes(include='object').columns; num=X.columns.difference(cat); pre=ColumnTransformer([('num',StandardScaler(),num),('cat',OneHotEncoder(handle_unknown='ignore'),cat)]); A=pre.fit_transform(X.iloc[a]); V=pre.transform(X.iloc[v]); T=pre.transform(X.iloc[t]); models={'LR':LogisticRegression(class_weight='balanced',max_iter=500),'DT':DecisionTreeClassifier(max_depth=7,class_weight='balanced',random_state=42),'RF':RandomForestClassifier(n_estimators=80,max_depth=12,class_weight='balanced',random_state=42,n_jobs=2),'SVM':LinearSVC(class_weight='balanced',dual=False,random_state=42),'ANN-32':MLPClassifier(hidden_layer_sizes=(32,),max_iter=40,random_state=42),'ANN-64-32':MLPClassifier(hidden_layer_sizes=(64,32),max_iter=40,random_state=42)}
rows=[]; scores={}; preds={}
for name,m in models.items():
 m.fit(A,y.iloc[a]); print(name,flush=True)
 for split,Z,idx in [('val',V,v),('test',T,t)]:
  p=m.predict(Z); s=m.predict_proba(Z)[:,1] if hasattr(m,'predict_proba') else m.decision_function(Z); rows.append([name,split,accuracy_score(y.iloc[idx],p),precision_score(y.iloc[idx],p,zero_division=0),recall_score(y.iloc[idx],p),f1_score(y.iloc[idx],p),roc_auc_score(y.iloc[idx],s)])
  if split=='test': scores[name]=s; preds[name]=p
r=pd.DataFrame(rows,columns=['model','split','accuracy','precision','recall','f1','auc']); r.to_csv(P/'sonuclar.csv',index=False); print(r.to_string(index=False)); print(df.shape,y.value_counts(),len(a),len(v),len(t),df.isna().sum().sum(),df.duplicated().sum(),A.shape,flush=True)
G=P/'Grafikler'; G.mkdir(exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(G/(n+'.png'),dpi=600); plt.close()
y.value_counts().sort_index().plot.bar(rot=0); plt.xticks([0,1],['Hayır','Evet']); plt.ylabel('Gözlem'); save('01_dagilim')
r[r.split=='test'].set_index('model')[['f1','auc']].plot.bar(rot=20); plt.ylim(0,1); save('02_performans')
for n,s in scores.items():
 fpr,tpr,_=roc_curve(y.iloc[t],s); plt.plot(fpr,tpr,label=n)
plt.plot([0,1],[0,1],'--'); plt.xlabel('Yanlış pozitif oranı'); plt.ylabel('Doğru pozitif oranı'); plt.legend(); save('03_roc')
best=r[r.split=='val'].sort_values('f1',ascending=False).iloc[0].model; ConfusionMatrixDisplay(confusion_matrix(y.iloc[t],preds[best])).plot(); plt.title(best); save('04_matris'); print('BEST',best,confusion_matrix(y.iloc[t],preds[best]))
