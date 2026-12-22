from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter
R=Path(__file__).resolve().parents[1]/'results'
out=R/'gambar'
out.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#172d40','axes.labelcolor':'#20394e','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#324b60','ytick.color':'#324b60'})
blue,green,red='#123A57','#007767','#B74324'
def finish(f,file):
    f.savefig(out/file,dpi=260,facecolor='white',bbox_inches='tight',pad_inches=.06)
    plt.close(f)
def axes():
    f,a=plt.subplots(figsize=(7.6,2.75))
    a.grid(axis='y',color='#d8e1e7',lw=.65)
    a.tick_params(length=0,pad=5)
    a.set_axisbelow(True)
    return f,a
def main():
    f,a=plt.subplots(figsize=(8,3.68))
    a.set(xlim=(0,10),ylim=(0,5.05))
    a.axis('off')
    for i,(left,right) in enumerate([
      ('Periksa data BPS','46 bulan lengkap dan satuan konsisten'),
      ('Bandingkan 8 model','22 prediksi per model dan audit 16 + 6 bulan'),
      ('Ramal volume bulanan','Model dengan MAE terendah dan proyeksi November'),
      ('Simulasikan 4 strategi','200 pasangan perbandingan dan uji sensitivitas'),
      ('Pilih strategi','Paparan turun, P95 dan jumlah tertinggal tidak naik')]):
        y=4.62-i*1.04
        a.add_patch(Rectangle((.02,y-.335),3.95,.67,color=blue if i!=4 else green))
        a.text(2,y,left,ha='center',va='center',color='white',weight='bold',size=10)
        a.text(4.20,y,right,ha='left',va='center',size=10)
        if i<4:a.add_patch(FancyArrowPatch((2,y-.335),(2,y-.71),arrowstyle='-|>',mutation_scale=13,color=blue,lw=1.4))
    finish(f,'pjj_alur.png')
    x=pd.read_csv(R/'prediksi_uji_bergulir.csv')
    x=x[x.model=='Regresi Tren-Musiman'].reset_index(drop=True)
    print((x.prediksi>x.aktual).sum(),(x.prediksi-x.aktual).mean())
    f,a=axes()
    a.axvspan(15.5,21.45,facecolor='#e2f1ed',zorder=0)
    for col,color,label,m in [('aktual',blue,'Aktual BPS','o'),('prediksi',red,'Prediksi regresi','s')]:
        a.plot(x.index,x[col]/1e6,color=color,lw=1.65,marker=m,ms=3.8,label=label)
    a.set_xticks([0,3,6,9,12,15,18,21],['Jan 25','Apr 25','Jul 25','Okt 25','Jan 26','Apr 26','Jul 26','Okt 26'])
    a.set_ylabel('Juta perjalanan')
    a.set_xlim(-.35,21.45)
    a.legend(loc='lower left',bbox_to_anchor=(0,1.0),frameon=False,ncol=2)
    a.text(18.48,27.1,'Uji akhir',ha='center',color=green,weight='bold')
    finish(f,'pjj_regresi.png')
    x=pd.read_csv(R/'simulasi_ringkasan.csv')
    f,a=axes()
    vals=x.penumpang_menit_sesak/1000
    a.bar(range(4),vals,width=.62,color=[blue,'#467798','#467798',green])
    a.set_xticks(range(4),['Awal','Panduan','Selang merata','Kombinasi'])
    a.set_ylabel('Ribu penumpang-menit')
    a.set_ylim(0,401)
    for i,v in enumerate(vals):a.text(i,v+9,f'{v:.1f}'.replace('.',','),ha='center',weight='bold')
    finish(f,'pjj_sesak.png')
if __name__=='__main__':
    main()
