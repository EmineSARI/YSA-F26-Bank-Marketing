from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
root=Path(__file__).resolve().parent
fig, ax=plt.subplots(figsize=(7.1,4.05)); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis('off')
def block(x,y,w,h,lines,fill='#eef2f4'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=0.1',facecolor=fill,edgecolor='#526671',linewidth=1))
    ax.text(x+w/2,y+h/2,lines,ha='center',va='center',fontsize=10.0,color='#202a30')
def arrow(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',color='#526671',lw=1.2,shrinkA=3,shrinkB=3))
block(2.7,5.05,4.6,.65,'45.211 kayıt • hedef: y')
block(2.7,3.95,4.6,.65,'duration çıkarılır • 15 girdi')
arrow(5,5.05,5,4.60)
for x,lines in [(0.2,'Eğitim (%70)\n31.647 kayıt'),(3.55,'Doğrulama (%15)\n6.782 kayıt'),(6.9,'Test (%15)\n6.782 kayıt')]:
    block(x,2.8,2.9,.7,lines, '#dce9f0')
    arrow(5,3.95,x+1.45,3.5)
block(.2,1.55,2.9,.75,'Ön işlemi öğren\n50 dönüştürülmüş özellik')
block(3.55,1.55,2.9,.75,'Aynı dönüşümü uygula\nF1 ile model seç')
block(6.9,1.55,2.9,.75,'Aynı dönüşümü uygula\nTest metriklerini hesapla')
for x in [1.65,5,8.35]:arrow(x,2.8,x,2.3)
block(.65,.25,8.7,.65,'6 algoritma • 7 yapılandırma • ortak değerlendirme','#f2f2f2')
for x in [1.65,5,8.35]: arrow(x,1.55,x,.9)
fig.tight_layout(pad=.35); fig.savefig(root/'Grafikler/07_veri_akis.png',dpi=600,bbox_inches='tight'); plt.close(fig)
