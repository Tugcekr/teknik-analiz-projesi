import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from scipy.signal import find_peaks
from datetime import datetime, timedelta
import pytz
from io import StringIO
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import warnings
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore")
import yfinance as yf

def SMA(series,window,min_periods=None): #rolling kullanıcaz belirli pencere boyunca ortalama hesaplar. series kapanış fiyatı
    if min_periods is None:
        min_periods =window
    return series.rolling(window,min_periods=min_periods).mean() #window kaç günlük ortalamanın alınacağı.

def EMA(series, window):
    if not isinstance(series,pd.Series):
        try:
            series =pd.Series(series)
        except Exception:
            series=pd.Series(list(series))
    return series.ewm(span=window,adjust=False).mean() #ewm üssel ağırlıklı ortalamadır

def MACD(close_series,fast=12,slow=26,signal=9):
    ema_fast =EMA(close_series,fast)
    ema_slow =EMA(close_series,slow)
    macd=ema_fast-ema_slow
    macd_signal=EMA(macd,signal)
    hist =macd-macd_signal
    return macd,macd_signal,hist

def RSI(series,period=14):
    delta =series.diff() #ardışık farkı verir diff. son günle bir öncekinin farkını al.
    up=delta.clip(lower=0) #clip alt ve üst sınırlama yapar, lower negatifler sıfırlar. upper pozitifleri sıfırlar.
    down=-1 * delta.clip(upper=0)
    ma_up= up.ewm(com=period-1,adjust=False).mean() ## Üstel hareketli ortalama alıyoruz çünkü yeni veriler daha önemli
    ma_down= down.ewm(com=period-1,adjust=False).mean()
    rs =ma_up/ma_down
    return 100-(100 /(1+rs))

def ADX(df,period=14):
    high= df['High']
    low= df['Low']
    close= df['Close'] 
    tr1=high- low #3 farklı ihtimal hesaplanır. en büyük olanı al.
    tr2=(high -close.shift()).abs()
    tr3=(low-close.shift()).abs()
    tr=pd.concat([tr1,tr2,tr3],axis=1).max(axis=1)
    atr=tr.rolling(period).mean()   #atr:volatilite ölçümü 
    up_move=high -high.shift()
    down_move =low.shift()- low
    plus_dm= np.where((up_move >down_move) & (up_move >0), up_move,0) #pozitif yönlü hareketler
    minus_dm= np.where((down_move > up_move)& (down_move > 0), down_move, 0) #negatif yönlü hareketler
    
    plus_dm=pd.Series(plus_dm,index=df.index)
    minus_dm=pd.Series(minus_dm,index=df.index)
    
    plus_di=100 *EMA(plus_dm,period) /atr
    minus_di= 100 *EMA(minus_dm,period) /atr
    
    denom =(plus_di +minus_di).replace(0,np.nan) #payda 0 olmasın diye nan koydum.
    dx= 100 *(plus_di- minus_di).abs()/ denom
    dx= dx.fillna(0)
    adx= EMA(dx,period)
    return adx, plus_di,minus_di

def momentum(series, period=10):
    return series-series.shift(period) #shift kaydırma yapar. şimdiki-n gün önceki fiyat

def calculate_financial_metrics(df): 
    #pct_change : bugün fiyat -dün fiyat/ dün fiyat
    #dropna ilk gün NaN olduğu için onu atar
    returns=df["Close"].pct_change().dropna()
    try: #try–except burada şunun için var:Eğer veri eksik, bozuk veya hata çıkarsa program çökmesin, doğrudan tüm verinin max/min değerini alsın.
        max_52 =df["Close"].rolling(252).max().iloc[-1] if len(df) >= 252 else df['Close'].max() ## rolling(252).max().iloc[-1] → son 252 günün en yüksek kapanış fiyatı
        min_52 =df["Close"].rolling(252).min().iloc[-1] if len(df) >= 252 else df['Close'].min()
    except Exception:
        max_52=df["Close"].max()
        min_52=df['Close'].min()
    sharpe =(returns.mean() / returns.std()* np.sqrt(252)) if returns.std()!= 0 and len(returns) > 0 else 0
    max_drawdown= (df['Close']/df['Close'].cummax()- 1).min() * 100 if len(df) > 0 else 0
    var_95= np.percentile(returns.dropna(), 5) * 100 if len(returns) > 0 else 0
    market_returns=returns
    if len(returns) >1:
        covariance=np.cov(returns,market_returns)[0, 1]  #Hisse ile piyasa arasındaki kovaryans
        variance=np.var(market_returns)
        beta=covariance /variance if variance != 0 else 0
    else:
        beta= 0

    metrics = {
        "Günlük Getiri Ortalaması": f"{(returns.mean() * 100) if len(returns)>0 else 0:.4f}%",
        "Getiri Volatilitesi (Std)": f"{(returns.std() * 100) if len(returns)>0 else 0:.4f}%",
        "Sharpe Oranı (Rf=0)": f"{sharpe:.4f}",
        "Beta Katsayısı": f"{beta:.4f}",
        "Maksimum Çekilme": f"{max_drawdown:.2f}%" if len(df)>0 else "—",
        "Value at Risk (%95)": f"{var_95:.2f}%",
        "52 Hafta En Yüksek": f"{max_52:.2f}",
        "52 Hafta En Düşük": f"{min_52:.2f}",
        "Şu an 52 Hafta Yükseğine Uzaklık": f"{((df['Close'].iloc[-1] / max_52 - 1) * 100):.2f}%" if max_52 and len(df)>0 else "—",
        "30 Günlük Ortalama İşlem Hacmi": f"{int(df['Volume'].tail(30).mean()) if len(df)>=1 else 0}"
    }
    return metrics

def determine_trend(df):
    if len(df)<20:
        return "Yetersiz veri", "-", {}
    ma5 =df["Close"].rolling(5).mean()
    ma20=df["Close"].rolling(20).mean()
    ma50 =df['Close'].rolling(50).mean()
    ma200=df["Close"].rolling(200).mean() if len(df)>= 200 else ma50

    short_trend="Yatay"
    medium_trend="Yatay"
    long_trend="Yatay"
    short_icon="➡️"; medium_icon = "➡️"; long_icon = "➡️"
    trend_strength={}

    if not np.isnan(ma5.iloc[-1]) and not np.isnan(ma20.iloc[-1]):
        if ma5.iloc[-1] > ma20.iloc[-1]:
            short_trend = "Yükseliş"; short_icon="📈"; trend_strength['short']="Kısa vadeli yükseliş trendi"
        elif ma5.iloc[-1] < ma20.iloc[-1]:
            short_trend = "Düşüş"; short_icon="📉"; trend_strength['short']="Kısa vadeli düşüş trendi"

    if not np.isnan(ma20.iloc[-1]) and not np.isnan(ma50.iloc[-1]):
        if ma20.iloc[-1] > ma50.iloc[-1]:
            medium_trend="Yükseliş"; medium_icon="📈"; trend_strength["medium"]="Orta vadeli yükseliş trendi"
        elif ma20.iloc[-1] < ma50.iloc[-1]:
            medium_trend="Düşüş"; medium_icon="📉"; trend_strength["medium"]="Orta vadeli düşüş trendi"
# Sadece veri 200 gün ve üzeriyse uzun vadeli trendi hesapla
    if len(df) >= 200 and not np.isnan(ma50.iloc[-1]) and not np.isnan(ma200.iloc[-1]):
        if ma50.iloc[-1] > ma200.iloc[-1]:
            long_trend="Yükseliş"; long_icon="📈"; trend_strength["long"]="Uzun vadeli yükseliş trendi"
        elif ma50.iloc[-1] < ma200.iloc[-1]:
            long_trend="Düşüş"; long_icon="📉"; trend_strength["long"]="Uzun vadeli düşüş trendi"
    trend_text = f"""
    **Kısa Vadeli Trend (5-20 gün)**: {short_trend} {short_icon}
    **Orta Vadeli Trend (20-50 gün)**: {medium_trend} {medium_icon}
    **Uzun Vadeli Trend (50-200 gün)**: {long_trend} {long_icon}
    """
    return trend_text,f"{short_icon}{medium_icon}{long_icon}",trend_strength

def add_statistical_features(df):# Günlük getiri (yüzde değişim)
    df["Returns"]=df["Close"].pct_change()
    #20 günlük volatilite (std), en az 5 veri olmalı
    df["Volatility"]=df["Returns"].rolling(window=20,min_periods=5).std()
    #10 ve 50 günlük hareketli ortalamalar
    df["MA_10"]=SMA(df["Close"],10,min_periods=3)
    df["MA_50"]=SMA(df["Close"],50,min_periods=10)
    #Fiyat /hareketli ortalama oranları
    df["Price_MA10_Ratio"]=df["Close"]/df["MA_10"]
    df["Price_MA50_Ratio"]=df["Close"]/df["MA_50"]
    #20 günlük Z-Score
    df["Z_Score"]=(df["Close"]-df["Close"].rolling(20,min_periods=5).mean())/df["Close"].rolling(20,min_periods=5).std()
    #70 üstü veya 30 altı ekstrem durum
    if "RSI" in df.columns:
        df["RSI_Extreme"]=((df["RSI"]>70)|(df["RSI"]<30)).astype(int)
    return df


# ---------------------- Sinyal Tespit Fonksiyonlar ----------------------

def find_macd_signals(df):
#MACD veya MACD_SIGNAL yoksa boş liste dön
    signals=[]
    if "MACD" not in df.columns or"MACD_SIGNAL" not in df.columns:
        return signals
    # shift(1) bir önceki satır değerini alır
    # macd_cross_above : MACD, MACD_SIGNAL'ı yukarı kesiyor ve MACD> 0
    macd_cross_above=(df["MACD"]>df["MACD_SIGNAL"]) & (df["MACD"].shift(1)<=df["MACD_SIGNAL"].shift(1)) & (df["MACD"]>0)
    # macd_cross_below MACD, MACD_SIGNAL'ı aşağı kesiyor
    macd_cross_below=(df["MACD"]<df["MACD_SIGNAL"]) & (df["MACD"].shift(1)>=df["MACD_SIGNAL"].shift(1))
    for idx in df[macd_cross_above].index:
        signals.append((idx, df.loc[idx,"Close"], "MACD_AL", "green"))
    for idx in df[macd_cross_below].index:
        signals.append((idx, df.loc[idx,"Close"], "MACD_SAT", "red"))
    return signals


def find_macd_above_zero_signals(df):
    signals = []
    if "MACD" not in df.columns or "MACD_SIGNAL" not in df.columns:
        return signals
    macd_cross_above=(df["MACD"]> df["MACD_SIGNAL"]) & (df["MACD"].shift(1) <= df["MACD_SIGNAL"].shift(1))
    macd_above_zero=(df['MACD']> 0)
    macd_strong_buy =macd_cross_above& macd_above_zero

    for idx in df[macd_strong_buy].index:
        signals.append((idx, df.loc[idx, 'Close'],'MACD_GÜÇLÜ_AL',"blue"))

    return signals

def find_rsi_signals(df,lower=30,upper=70):
    signals= []
    if "RSI" not in df.columns:
        return signals

    oversold = (df['RSI']< lower)& (df["RSI"].shift(1)>= lower) #çok aşağı düşünce alım sinyali
    overbought = (df['RSI']> upper)& (df["RSI"].shift(1)<= upper) #çok yukarı çıkınca sat sinyali ve shiift ile bir önceki değeri alırızki yakalamk kolay olsun

    for idx in df[oversold].index:
        signals.append((idx, df.loc[idx, "Close"], "RSI_AL", "green"))
    for idx in df[overbought].index:
        signals.append((idx, df.loc[idx, 'Close'], 'RSI_SAT', 'red'))

    return signals

def find_adx_signals(df):
    signals = []
    if "PLUS_DI" not in df.columns or "MINUS_DI" not in df.columns:
        return signals

    dmi_cross_up = (df["PLUS_DI"] > df["MINUS_DI"]) & (df["PLUS_DI"].shift(1) <= df["MINUS_DI"].shift(1))
    dmi_cross_down = (df['PLUS_DI'] < df['MINUS_DI']) & (df['PLUS_DI'].shift(1) >= df['MINUS_DI'].shift(1))

    for idx in df[dmi_cross_up].index:
        signals.append((idx, df.loc[idx,"Close"],"DMI_AL","green"))
    for idx in df[dmi_cross_down].index:
        signals.append((idx, df.loc[idx,"Close"], "DMI_SAT","red"))
    return signals

def find_momentum_signals(df):
    signals=[]
    if "MOM_10" not in df.columns:
        return signals  #yoksa boş liste döndür
# Momentum yukarı geçişi, MOM_10 0ın üzerine çıkarsa al sinyali
    momentum_up=(df["MOM_10"]>0)&(df["MOM_10"].shift(1)<=0)
#MOM_10 0ın altına düşerse sat sinyali
    momentum_down=(df["MOM_10"]<0)&(df["MOM_10"].shift(1)>=0)
    for idx in df[momentum_up].index:
        signals.append((idx,df.loc[idx,"Close"],"MOM_AL","green"))
    for idx in df[momentum_down].index:
        signals.append((idx,df.loc[idx,"Close"],"MOM_SAT","red"))

    return signals


def find_ma_signals(df):
    signals=[]
    if "SMA20" not in df.columns or "SMA50" not in df.columns:
        return signals # SMA20'nin SMA50'yi yukarı kesmesi aldır
    ma_cross_up=(df["SMA20"]>df["SMA50"])&(df["SMA20"].shift(1)<=df["SMA50"].shift(1))
    # SMA20'nin SMA50'yi aşağı kesmesi sat sinyali
    ma_cross_down=(df["SMA20"]<df["SMA50"])&(df["SMA20"].shift(1)>=df["SMA50"].shift(1))

    for idx in df[ma_cross_up].index:
        signals.append((idx,df.loc[idx,"Close"],"MA_AL","green"))
    for idx in df[ma_cross_down].index:
        signals.append((idx,df.loc[idx,"Close"],"MA_SAT","red"))
    return signals

# ---------------------- Otomatik RSI Aralık Tespiti ----------------------
def auto_detect_rsi_ranges(df,min_range=3,max_range=10,threshold=0.05):
    if "RSI" not in df.columns:
        return []
# RSI değerlerini alır ve nan olanları çıkar
    rsi_values=df["RSI"].dropna().values
#yeterli veri yoksa boş liste döndür
    if len(rsi_values)<50:
        return [] 
    #Histogram oluşturuyoruz.
    hist,bin_edges=np.histogram(rsi_values,bins=30,range=(0,100))
    
    #belirgin tepeleri bul, threshold ile filtrelıyorum
    peaks=find_peaks(hist,height=len(rsi_values)*threshold)[0]
    ranges=[]
    for peak in peaks:
# İlk ve son binleri atla:anlamlı RSI aralıkları bulunsun (çok düşük veya çok yüksek uçlar genellikle trend tespiti için kullanılmaz).
        if 1<peak<len(hist)-1:
            left=bin_edges[peak]
            right=bin_edges[peak+1]
            #sadece belirlenen min-max aralıkta olanları al
            if right-left>=min_range and right-left<=max_range:
                ranges.append((int(left),int(right)))
    
    # Aralıkları histogramdaki frekansa göre büyükten küçüğe sırala, en çok 3 aralık döndür
    # hist[(bin_edges[:-1]>=x[0]) & (bin_edges[:-1]<x[1])].sum(): bu aralıkta kaç değer var
    return sorted(ranges,key=lambda x: hist[(bin_edges[:-1]>=x[0]) & (bin_edges[:-1]<x[1])].sum(),reverse=True)[:3]
#Bu fonksiyon her aralıkta kaç RSI değeri olduğuna bakıyor ve bu sayıyı sıralama kriteri olarak kullanıyor


# ---------------------- RSI Test Tespiti ----------------------
# lookahead: test sonrası kaç periyot içinde aralığın kırılıp kırılmadığı kontrol edilecek
# ranges: test edilecek RSI aralıkları
# ---------------------- RSI Test Tespiti ----------------------
def detect_rsi_test_levels(df,ranges=None,lookahead=10,recent_window=60):
    alerts=[]
    if "RSI" not in df.columns:
        return alerts

    if ranges is None:
        ranges=[(40,45),(55,60)]

    rsi=df["RSI"]
    idxs=df.index

    for (low,high) in ranges:
        # Bu aralıkta RSI değerleri
        in_range=(rsi>=low)&(rsi<=high)
        episodes=[]
        start=None

        # Ardışık aralıkları bul
        for i,val in enumerate(in_range):
            if val and start is None:
                start=i
            if not val and start is not None:
                episodes.append((start,i-1))
                start=None
        if start is not None:
            episodes.append((start,len(in_range)-1))

        for (s,e) in episodes:
            start_date=idxs[s]; end_date=idxs[e]
            max_in_episode=float(rsi.iloc[s:e+1].max())
            look_end=min(len(rsi)-1,e+lookahead)
            max_after=float(rsi.iloc[e+1:look_end+1].max()) if e+1<=look_end else -999
            periods_from_end=(len(rsi)-1)-e
            if max_after>high:
                status="Test edildi ve kırıldı"
                explanation=f"RSI {low}-{high} aralığında deneme yapıldı ({start_date}—{end_date}) ve sonraki {lookahead} periyot içinde aralığı yukarı kırdı (max={max_after:.1f}). Bu, alım momentumunun güçlendiğine işaret edebilir."
            else:
                status="Başarısız test / direnç"
                explanation=f"RSI {low}-{high} aralığında deneme yapıldı ({start_date}—{end_date}) fakat sonraki {lookahead} periyot içinde yukarı kıramadı (en yüksek={max_after if max_after!=-999 else '—'}). Bu seviye geçilmediği için muhtemel kısa vadeli direnç gösteriyor."

            #Sadece recent_window içinde olanları ekle
            if periods_from_end<=recent_window:
                alerts.append({"range":f"{low}-{high}","start":start_date,"end":end_date,"max_in_episode":max_in_episode,"max_after":max_after,
                    "status":status,"explanation":explanation})
    return alerts



# ---------------------- MACD Sinyal Tespiti  ---------------
def detect_macd_zero_region_signals(df):
    alerts = []
    if not all(col in df.columns for col in ["MACD", "MACD_SIGNAL"]):
        return alerts

    macd=df["MACD"]
    signal=df["MACD_SIGNAL"]
    # MACD sinyal çizgisini yukarı kesiyorsa ve MACD sıfırın üzerindeyse diye ayarlıyorum
    cross_up=(macd > signal) & (macd.shift(1) <= signal.shift(1))
    zero_band=0.6  # Sıfıra yakın kabul edilen bant

    for idx in df[cross_up].index:
        try:
            if abs(macd.loc[idx]) <=zero_band and abs(signal.loc[idx])<= zero_band:
                metin = ("MACD ve sinyal çizgisi sıfıra yakın bölgede yukarı kesişme. "
                    "MACD'nin sıfırın üzerinde olması, kısa vadeli ortalamanın uzun vadeli ortalamanın üzerinde olduğunu gösterir ve bu durum yükseliş momentumunun güçlendiğini işaret eder. "
                    "Zero-band içindeki bu tip kesişmeler genellikle daha az gürültüyle gelen, anlamlı momentum değişimlerine işaret eder." )
                alerts.append((idx, "MACD_GÜÇLÜ_AL", metin))

            # MACD sıfırı yukarı kesiyorsa ama zero-band dışında
            elif macd.loc[idx] > 0 and macd.shift(1).loc[idx] <= 0:
                metin = (
                    "MACD sıfırı yukarı kesti — momentum pozitifleşiyor. "
                    "Bu, yükseliş trendinin başlangıcına işaret edebilir ancak zero-band içindeki kesişmeler daha güvenilirdir."
                )
                alerts.append((idx, "MACD_ZERO_CROSS", metin))
        except Exception:
            continue

    return alerts


# ---------------------- Backtest Fonksiyonu ----------------------
#Bu fonksiyon, bir veri çerçevesi dfyi  ve buy_signals alır. Her alım sinyalinden sonra belirli bir holding days kadar bekledikten sonra getiri hesaplar ve sonuçları özetler.
def evaluate_signals(df, buy_signals, holding_days=5):
    alerts =[]
    #eğer alım sinyali yoksa boş mesaj döndürürü
    if len(buy_signals) ==0:
        return {"message": "Sinyal yok"}, pd.DataFrame()
    results=[]
    for s in buy_signals:
        date = s[0] if isinstance(s, tuple) else s
        # Eğer tarih df'de yoksa en yakın tarihi bulsun
        if date not in df.index:
            try:
                pos=df.index.get_indexer([date], method="nearest")[0]
                date=df.index[pos]
            except Exception:
                continue
        entry_price=df.loc[date, "Close"]
        try: #Çıkış tarihi = giriş tarihinin DataFrame içindeki pozisyonu + holding_days. Eğer çıkış indeksi DataFrame sınırlarını aşarsa, o sinyali atlıyoruz.
#Çıkış tarihindeki fiyatı alıyoruz.
            exit_idx=df.index.get_loc(date) + holding_days
            if exit_idx>=len(df):
                continue
            exit_date =df.index[exit_idx]
            exit_price =df.loc[exit_date, "Close"]
            ret=(exit_price /entry_price -1)*100
            results.append({"entry":date, "exit": exit_date,"entry_p": entry_price, "exit_p": exit_price, "ret_pct": ret})
        except Exception:
            continue
    res_df=pd.DataFrame(results)
    # Eğer değerlendirme yapılabilecek sinyal yoksa mesaj döndürelim
    if res_df.empty:
        return {"message": "Değerlendirilebilir sinyal yok"},res_df
    metrics={"n_signals": len(res_df),"mean_return_pct":res_df["ret_pct"].mean(), "median_return_pct": res_df["ret_pct"].median(), "win_rate": (res_df["ret_pct"] > 0).mean() * 100, "cum_return_pct": ((res_df["ret_pct"] / 100 + 1).prod() - 1) * 100}
    return metrics, res_df #res_df: her sinyalin giriş-çıkış ve getiri bilgileri



#teknik  göstergeler grafiği
from plotly.subplots import make_subplots
import plotly.graph_objects as go

def create_technical_indicators_chart(df, signals=[]):
    # 3 satır 1 sütunlu grafik: RSI, MACD, Momentum
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("RSI", "MACD", "Momentum"), row_width=[0.3, 0.3, 0.4])

    #rsı
    if "RSI" in df.columns:
        fig.add_trace(go.Scatter(x=df.index,y=df["RSI"],name="RSI",line=dict(color="purple")), row=1, col=1)
        fig.add_hline(y=70,line_dash="dash",line_color="red",opacity=0.5, row=1, col=1)
        fig.add_hline(y=30,line_dash="dash",line_color="green", opacity=0.5, row=1, col=1)

        # RSI sinyallerini filtre yapıyrouz
        rsi_signals=[s for s in signals if s[2].startswith("RSI_")]
        buy_signals=[s for s in rsi_signals if s[2].endswith("_AL")]
        sell_signals=[s for s in rsi_signals if s[2].endswith("_SAT")]
#alış sinyalleri
        for s in buy_signals:
            date = s[0]
            fig.add_trace(go.Scatter(x=[date], y=[df.loc[date, "RSI"]], mode="markers",marker=dict(color="green", size=10, symbol="triangle-up"),showlegend=False), row=1, col=1)
#satış sinyalleri
        for s in sell_signals:
            date = s[0]
            fig.add_trace(go.Scatter(x=[date], y=[df.loc[date, "RSI"]], mode="markers",marker=dict(color="red", size=10, symbol="triangle-down"),
                                     showlegend=False), row=1, col=1)

    #macd
    if all(col in df.columns for col in ["MACD", "MACD_SIGNAL"]):
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="blue")), row=2, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD_SIGNAL"], name="Sinyal", line=dict(color="red")), row=2, col=1)
        
        # filtre
        macd_signals=[s for s in signals if s[2].startswith("MACD_")]
        buy_signals=[s for s in macd_signals if s[2].endswith("_AL")]
        sell_signals=[s for s in macd_signals if s[2].endswith("_SAT")]

        for s in buy_signals:
            date = s[0]
            fig.add_trace(go.Scatter(x=[date],y=[df.loc[date,"MACD"]], mode="markers", marker=dict(color="green", size=10, symbol="triangle-up"),
                                     showlegend=False), row=2, col=1)
        for s in sell_signals:
            date = s[0]
            fig.add_trace(go.Scatter(x=[date], y=[df.loc[date,"MACD"]], mode="markers",marker=dict(color="red", size=10, symbol="triangle-down"),showlegend=False), row=2, col=1)

        # MACD histogramı
        if "MACD_HIST" in df.columns:
            colors = ["green" if v >= 0 else "red" for v in df["MACD_HIST"]]
            fig.add_trace(go.Bar(x=df.index, y=df["MACD_HIST"], marker_color=colors, opacity=0.5, name="Histogram"), row=2, col=1)

    #momentum
    if "MOM_10" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["MOM_10"], name="Momentum", line=dict(color="orange")), row=3, col=1)
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5, row=3, col=1)

        mom_signals=[s for s in signals if s[2].startswith("MOM_")]
        buy_signals= [s for s in mom_signals if s[2].endswith("_AL")]
        sell_signals=[s for s in mom_signals if s[2].endswith("_SAT")]

        for s in buy_signals:
            date=s[0]
            fig.add_trace(go.Scatter(x=[date], y=[df.loc[date, "MOM_10"]], mode="markers",marker=dict(color="green", size=10, symbol="triangle-up"),showlegend=False), row=3, col=1)
        for s in sell_signals:
            date = s[0]
            fig.add_trace(go.Scatter(x=[date], y=[df.loc[date, "MOM_10"]], mode="markers",marker=dict(color="red", size=10, symbol="triangle-down"),showlegend=False), row=3, col=1)

    fig.update_layout(height=600,showlegend=True,title_text="Teknik Göstergeler ve Sinyaller")
    return fig


#adx
def create_adx_chart(df,signals=[]):
    #grafik boş
    fig=go.Figure()
    
    #ADX çizgisi ekle
    if "ADX" in df.columns:
        fig.add_trace(go.Scatter(x=df.index,y=df["ADX"],name="ADX",line=dict(color="purple")))
    
    # dı çzigileri
    if "PLUS_DI" in df.columns and "MINUS_DI" in df.columns:
        fig.add_trace(go.Scatter(x=df.index,y=df["PLUS_DI"],name="+DI",line=dict(color="green")))
        fig.add_trace(go.Scatter(x=df.index,y=df["MINUS_DI"],name="-DI",line=dict(color="red")))
    
    #ADX/DMI sinyallerini filtreliyorum
    adx_signals=[s for s in signals if s[2].startswith("ADX_") or s[2].startswith("DMI_")]
    buy_signals=[s for s in adx_signals if s[2].endswith("_AL")]
    sell_signals=[s for s in adx_signals if s[2].endswith("_SAT")]
    
    #Al sinyalleri ekleyelim
    if buy_signals:
        dates,prices,_,_=zip(*buy_signals)
        fig.add_trace(go.Scatter(
            x=dates,y=[25 for _ in dates],mode="markers",marker=dict(color="green",size=10,symbol="triangle-up"),name="ADX Al" ))
        
    #Sat sinyalleri ekle
    if sell_signals:
        dates,prices,_,_=zip(*sell_signals)
        fig.add_trace(go.Scatter(x=dates,y=[25 for _ in dates],mode="markers",marker=dict(color="red",size=10,symbol="triangle-down"),name="ADX Sat"))
    
    #eşik
    fig.add_hline(y=25,line_dash="dash",line_color="gray",opacity=0.5,annotation_text="Güçlü Trend Eşiği")
    fig.update_layout(height=400,title="ADX Göstergesi ve Sinyaller")
    return fig





#Portföy Optimizasyonu
def portfolio_optimization(tickers,period="2y",risk_free_rate=0.03,n_random_search=5000):
    try:
        print(f"Çekilen tickerlar: {tickers}")
        print(f"Periyot: {period}")

        # Yahoo Finance'ten kapanış verilerini çek
        data=yf.download(tickers,period=period,progress=False)["Close"]
        print(f"İndirilen veri boyutu: {data.shape}")
        print(f"İndirilen sütunlar: {data.columns.tolist()}")
        if isinstance(data,pd.Series):
            data=data.to_frame()
            print("Series DataFrame'e dönüştürüldü")

        # Tüm NaN olan sütunları çıkar
        data=data.dropna(axis=1,how="all")
        print(f"NaN'lar temizlendikten sonra boyut: {data.shape}")
        if data.empty:
            print("DataFrame boş after dropna")
            return None,None,None,None,[]

        # Minimum gözlem sayısı filtresi
        min_obs_required=20
        valid_cols=[]
        for col in data.columns:
            non_na_count=data[col].dropna().shape[0]
            print(f"{col}: {non_na_count} adet NaN olmayan veri")
            if non_na_count>=min_obs_required:
                valid_cols.append(col)
        data=data[valid_cols]
        print(f"Minimum gözlem filtresinden sonra sütunlar: {valid_cols}")

        valid_tickers=data.columns.tolist()
        print(f"Geçerli tickerlar: {valid_tickers}")
        if len(valid_tickers)<2:
            print(f"Yeterli ticker yok: {len(valid_tickers)}")
            return None,None,None,None,valid_tickers

        # Getirileri hesapla
        returns=data.pct_change().dropna()
        print(f"Getiri verisi boyutu: {returns.shape}")

        # Varyansı sıfır olan sütunları çıkar
        variance_filter=returns.var()>0
        returns=returns.loc[:,variance_filter]
        valid_tickers=returns.columns.tolist()
        print(f"Varyans filtresinden sonra tickerlar: {valid_tickers}")
        if len(valid_tickers)<2:
            print(f"Varyans filtresinden sonra yeterli ticker yok: {len(valid_tickers)}")
            return None,None,None,None,valid_tickers

        # Yıllıklandırılmış ortalama ve kovaryans
        mean_returns=returns.mean()*252
        cov_matrix=returns.cov()*252
        cov_matrix+=np.eye(len(cov_matrix))*1e-8 # Singular matrisi önlemek için

        num_assets=len(valid_tickers)
        print(f"Optimizasyona giren varlık sayısı: {num_assets}")

        # Portföy performans fonksiyonu
        def portfolio_performance(weights):
            port_return=float(np.dot(weights,mean_returns))
            port_risk=float(np.sqrt(np.dot(weights.T,np.dot(cov_matrix.values,weights))))
            sharpe=float((port_return-risk_free_rate)/port_risk) if port_risk>0 else np.nan
            return port_return,port_risk,sharpe

        # Başlangıç: eşit ağırlık
        init_guess=np.array([1.0/num_assets]*num_assets)

        # Dinamik sınırlar fonksiyonu
        def calculate_smart_bounds(num_assets):
            if num_assets<=3:
                lower=max(0.10,0.8/num_assets)
                upper=min(0.60,1.2/num_assets)
            elif num_assets<=8:
                lower=0.05
                upper=0.30
            elif num_assets<=15:
                lower=0.03
                upper=0.20
            else:
                lower=0.02
                upper=0.15
            return lower,upper

        lower_bound,upper_bound=calculate_smart_bounds(num_assets)
        bounds=tuple((lower_bound,upper_bound) for _ in range(num_assets))
        constraints=({'type':'eq','fun':lambda w: np.sum(w)-1})

        # Maksimum Sharpe optimizasyonu
        result=minimize(lambda w:-portfolio_performance(w)[2],
                        init_guess,method="SLSQP",bounds=bounds,constraints=constraints,
                        options={'maxiter':1000,'ftol':1e-9})
        print(f"Optimizasyon sonucu: {result.success}")
        if not result.success:
            print(f"Optimizasyon mesajı: {result.message}")

        # Başarısızsa fallback: rastgele portföy araması
        if not result.success or not np.isfinite(result.fun):
            print("Optimizasyon başarısız, rastgele aramaya geçiliyor...")
            best_sharpe=-np.inf
            best_w=None
            rng=np.random.default_rng(42)
            for _ in range(n_random_search):
                w=rng.random(num_assets)
                w/=w.sum()
                r,s,sh=portfolio_performance(w)
                if np.isfinite(sh) and sh>best_sharpe:
                    best_sharpe=sh
                    best_w=w
            if best_w is None:
                print("Rastgele arama da başarısız")
                return None,None,None,None,valid_tickers
            weights=best_w
            port_ret,port_risk,sharpe=portfolio_performance(weights)
        else:
            weights=result.x
            port_ret,port_risk,sharpe=portfolio_performance(weights)

        # Sonuç anlamsızsa tekrar fallback
        if not np.isfinite(sharpe) or port_risk<=0 or np.isnan(port_ret) or np.isnan(port_risk):
            print("Sonuç anlamsız, tekrar rastgele aramaya geçiliyor...")
            best_sharpe=-np.inf
            best_w=None
            rng=np.random.default_rng(42)
            for _ in range(n_random_search):
                w=rng.random(num_assets)
                w/=w.sum()
                r,s,sh=portfolio_performance(w)
                if np.isfinite(sh) and sh>best_sharpe:
                    best_sharpe=sh
                    best_w=w
            if best_w is None:
                print("İkinci rastgele arama da başarısız")
                return None,None,None,None,valid_tickers
            weights=best_w
            port_ret,port_risk,sharpe=portfolio_performance(weights)

        print(f"Optimizasyon başarılı: Sharpe={sharpe:.4f}")
        return weights,port_ret,port_risk,sharpe,valid_tickers

    except Exception as e:
        print("portfolio_optimization hatası:",str(e))
        import traceback
        traceback.print_exc()
        return None,None,None,None,[]



# ---------------------- Sektör Analizi ----------------------
def sector_analysis(period='1mo'):
    """Sektör bazlı hisse analizi (geliştirilmiş)."""
    sectors = {
        "Banka": ["AKBNK", "ALBRK", "GARAN", "HALKB", "ISCTR",
                  "SKBNK", "TSKB", "VAKBN", "YKBNK"],
        "Gıda": ["AEFES", "ALKLC", "ARMGD", "ATAKP", "AVOD",
                 "BALSU", "BANVT", "BORSK", "CCOLA", "CEMZY",
                 "DARDL", "DMRGD", "DURKN", "EFORC", "EKSUN",
                 "ELITE", "ERSU", "FADE", "FRIGO", "GOKNR",
                 "GUNDG", "KAYSE", "KRSTL", "KRVGD", "KTSKR",
                 "MERKO", "OBAMS", "OFSYM", "ORCAY", "OYLUM",
                 "PENGD", "PETUN", "PINSU", "PNSUT", "SEGMN",
                 "SELGD", "SELVA", "SOKE", "TATGD", "TBORG",
                 "TUKAS", "ULKER", "ULUUN", "VANGD", "YYLGD"],
        "Elektrik": ["A1YEN", "AHGAZ", "AKENR", "AKFYE", "AKSEN",
                     "AKSUE", "ALFAS", "ARASE", "AYDEM", "AYEN",
                     "BIGEN", "BIOEN", "CANTE", "CATES", "CONSE",
                     "CWENE", "ENJSA", "ENERY", "ENTRA", "ESEN",
                     "GWIND", "HUNER", "IZENR", "KLYPV", "LYDYE",
                     "MAGEN", "MOGAN", "NATEN", "NTGAZ", "ODAS",
                     "PAMEL", "SMRTG", "TATEN", "ZEDUR", "ZOREN"],
        "Teknoloji": ["ARDYZ", "ARENA", "ATATP", "VBTYZ", "DESPC", "DGATE", "ESCOM", "FONET", "KONTR", "MTRKS", "INDES", "PENTA", "KAREL", "KFEIN", "KRONT", "LINK", "LOGO", "NETAS", "PAPIL", "PKART", "SMART", "EDATA", "MIATK", "MOBTL", "YEOTK", "HTTBT", "OBASE", "AZTEK", "INGRM", "FORTE", "REEDR", "PATEK", "ODINE", "SKYLP", "ONRYT", "INTEK", "DOFRB"],
        "Otomotiv": ["ASUZU", "DOAS", "FROTO", "KARSN", "OTKAR", "TMSN", "TOASO", "TTRAK"],
        "İnşaat": ["GSDDE", "GSDHO", "DOGUB", "AKSA", "CEMAS",
                   "CEMTS", "CMENT", "ERBOS", "ISGYO", "KONYA"],
        "Enerji": ["SMRTG", "ALFAS", "ASTOR", "EUPWR", "CWENE", "GESAN", "YEOTK", "KONTR", "BRLSM", "ORGE", "SAYAS", "EKOS", "ONRYT", "KLYPV"],
        "Kimya": ["ACSEL", "ISKPL", "AKSA", "ALKIM", "KLKIM", "AYGAZ", "BAGFS", "BRISA", "DYOBY", "EGGUB", "EGPRO", "EKIZ", "EPLAS", "GOODY", "GUBRF", "HEKTS", "IZFAS", "KORDS", "MEGAP", "MRSHL", "PETKM", "POLHO", "SANFM", "SASA", "SEKUR", "SEYKM", "SISE", "SODSN", "TMPOL", "TRCAS", "TUPRS", "MERCN", "CASA", "ISSEN", "RNPOL", "DNISI", "KMPUR", "KOPOL", "TARKM", "EFORC", "BAHKM"],
        "Sağlık": ["DEVA", "ECILC", "GENIL", "TRILC", "LKMNH", "MPARK", "RTALB", "SELEC", "SEYKM", "EGEPO",
                   "ANGEN", "MEDTR", "ONCSM"],
        "Perakende": ["BIMAS", "MGROS", "BIZIM", "CRFSA", "GMTAS", "SOKM", "KIMMR", "MOPAS"],
        "Holdingler": ["AGHOL", "ALARK", "ATSYH", "AVHOL", "BERA", "BLCYT", "BRYAT", "COSMO", 
                       "DAGHL", "DENGE", "DOHOL", "YESIL", "ECZYT", "ECILC", "EUHOL", "GLRYH", "GLYHO", 
                       "GSDHO", "IEYHO", "IHLAS", "IHYAY", "ISBIR", "KCHOL", "KERVN", "MARKA", "METRO", 
                       "MMCAS", "MZHLD", "NTHOL", "OSTIM", "OYLUM", "POLHO", "RALYH", "SAHOL", "TKFEN", 
                       "UFUK", "VERUS", "OTTO", "INVEO", "UNLU", "HEDEF", "INVES", "IZINV", "BINHO", "TEHOL"],
        "Ulaştırma": ["CLEBI", "GSDDE", "LIDER", "PGSUS", "RYSAS", "TAVHL", "THYAO", "TLMAN", "PLTUR", "PASEU",
                      "HOROZ", "HRKET", "BINBN"],
        "Faktoring": ["CRDFA", "GARFA", "LIDFA", "ULUFA", "DSTKF"],
        "Madencilik": ["IPEKE", "KOZAA", "KOZAL", "SARKY", "CVKMD", "VSNMD", "RUZYE"],
        "Tekstil": ["DAGI", "DERIM", "DESA", "MAVI", "RODRG", "ROYAL", "SANKO", "SUWEN", "VAKKO", "KOTON"],
        "Turizm":["GRSEL", "AYCES", "KSTUR", "MAALT", "MARTI", "MERIT", "METUR", "GZNMI", "PKENT", "ZEDUR", "TUREX", "TEKTU", "ULAS", "MEPET"],
        "Aracı Kurumlar": ["OYYAT", "GEDIK", "GLBMD", "INFO", "ISMEN", "OSMEN", "TERA", "A1CAP", "SKYMD"],
        "Çimento":["AFYON", "AKCNS", "BOBET", "BASCM", "BSOKE", "BTCIM", "CIMSA", "CMBTN", "CMENT", "GOLTS", "KONYA", "NIBAS", "NUHCM", "OYAKC", "BUCIM", "MARBL", "LMKDC"],
        "Sigorta":["AKGRT", "ANSGR", "RAYSG", "TURSG"],
        "Araç Kiralama": ["LIDER", "PLTUR", "GRSEL", "TUREX", "ESCAR", "BEYAZ", "BORLS"],
        "Savunma":["ASELS","PAPIL", "SDTTR", "ALTNY"],
        "Gayrimenkul":["AGYO", "AKFGY", "AKMGY", "AKSGY", "ALGYO", "ATAGY", "AVGYO", "DGGYO", "DZGYO", "YGYO", "YGGYO", "EKGYO", "HLGYO", "IDGYO", "IHLGM", "ISGYO", "KLGYO", "KRGYO", "KUYAS", "MRGYO", "MSGYO", "NUGYO", "OZGYO", "OZKGY", "PAGYO", "PEKGY", "RYGYO", "SNGYO", "SRVGY", "TDGYO", "TRGYO", "ZRGYO", "TSGYO", "VKGYO", "KZBGY", "PSGYO", "KGYO", "DAPGM", "SEGYO", "ADESE", "EYGYO", "FZLGY", "ASGYO", "KZGYO", "ADGYO", "MHRGY", "VRGYO", "BEGYO", "SURGY", "AVPGY", "RGYAS", "PEHOL", "LYDHO", "AHSGY", "EDIP", "EGEGY"],
        "Metal": ["BRSAN", "BURCE", "BURVA", "CELHA", "CEMAS", "CEMTS", "CUSAN", "DMSAS", "DOKTA", "YKSLN", "ERBOS", "EREGL", "ISDMR", "IZMDC", "KRDMA", "KRDMB", "KRDMD", "BMSCH", "POLTK", "SARKY", "TUCLK", "ERCB", "BMSTL", "KCAER", "KBORU", "MEGMT", "KOCMT", "OZYSR"]
    }

    sector_performance = {}
    sector_details = {}

    for sector, tickers in sectors.items():
        returns = []
        successful_tickers = []
        ticker_returns = {}  # Hisse bazında getirileri saklayacağız
        
        seen = set()

        for ticker in tickers:
            t = ticker.strip().upper()
            if t in seen:
                continue
            seen.add(t)

            candidates = [t] if t.endswith('.IS') else [t + '.IS', t]

            df = None
            used_ticker = None
            for cand in candidates:
                try:
                    df = yf.download(cand, period=period, progress=False)
                    if df is not None and not df.empty and len(df) > 10:
                        used_ticker = cand
                        break
                except Exception as e:
                    df = None
                    continue

            if df is None or df.empty or len(df) <= 10:
                continue

            try:
                start_price = float(df['Close'].iloc[0])
                end_price = float(df['Close'].iloc[-1])
            except Exception:
                continue

            if start_price <= 0 or end_price <= 0 or np.isnan(start_price) or np.isnan(end_price):
                continue

            total_return = (end_price / start_price - 1) * 100
            if np.isnan(total_return):
                continue

            returns.append(float(total_return))
            successful_tickers.append(used_ticker or ticker)
            ticker_returns[used_ticker or ticker] = total_return
            print(f"✓ {used_ticker or ticker}: {total_return:.2f}%")

        if returns and len(returns) >= 2:
            # En iyi ve en kötü performans gösteren hisseleri bul
            best_ticker = max(ticker_returns, key=ticker_returns.get)
            worst_ticker = min(ticker_returns, key=ticker_returns.get)
            
            sector_performance[sector] = {
                'Ortalama Getiri': float(np.mean(returns)),
                'En İyi Getiri': float(np.max(returns)),
                'En Kötü Getiri': float(np.min(returns)),
                'Hisse Sayısı': len(tickers),
                'Başarılı Hisse Sayısı': len(successful_tickers),
                'En İyi Hisse': best_ticker,
                'En Kötü Hisse': worst_ticker,
                'En İyi Getiri (%)': ticker_returns[best_ticker],
                'En Kötü Getiri (%)': ticker_returns[worst_ticker]
            }
            
            # Detaylı bilgi için hisse bazında getirileri de sakla
            sector_details[sector] = ticker_returns

    return sector_performance, sector_details, sectors




def calculate_support_resistance_levels(df):
    """Destek ve direnç seviyelerini hesapla"""
    try:
        # Son 50 günün verileri
        recent_data = df['Close'].tail(50)
        
        # Basit destek ve direnç seviyeleri
        support_level = recent_data.rolling(20).min().iloc[-1]
        resistance_level = recent_data.rolling(20).max().iloc[-1]
        
        # Mevcut fiyat
        current_price = df['Close'].iloc[-1]
        
        # Fibonacci seviyeleri (basitleştirilmiş)
        recent_low = recent_data.min()
        recent_high = recent_data.max()
        fib_range = recent_high - recent_low
        
        fib_levels = {
            '0.0': recent_low,
            '23.6': recent_low + fib_range * 0.236,
            '38.2': recent_low + fib_range * 0.382,
            '50.0': recent_low + fib_range * 0.5,
            '61.8': recent_low + fib_range * 0.618,
            '76.4': recent_low + fib_range * 0.764,
            '100.0': recent_high
        }
        
        # Uzaklık hesaplamaları
        support_distance_pct = ((current_price - support_level) / support_level) * 100
        resistance_distance_pct = ((resistance_level - current_price) / current_price) * 100
        
        return {
            'Mevcut Fiyat': current_price,
            'Destek Seviyesi': support_level,
            'Direnç Seviyesi': resistance_level,
            'Fibonacci Seviyeleri': fib_levels,
            'Destekte Uzaklık': support_distance_pct,
            'Dirençte Uzaklık': resistance_distance_pct,
            'Destekte Mutlak Uzaklık': current_price - support_level,
            'Dirençte Mutlak Uzaklık': resistance_level - current_price
        }
    
    except Exception as e:
        return None

def analyze_fibonacci_effectiveness(df, lookback_days=100):
    try:
        data = df.tail(lookback_days).copy()  # Son lookback_days verisini al
        effectiveness = {}  #sonuçları saklayacak sözlük
        fib_levels=[0.236, 0.382, 0.5, 0.618, 0.764]  #test edilecek fibonacci seviyeleri

        for level in fib_levels:
            total_touches =0  #fibonacci seviyesine dokunma sayısı
            reactions=0      #dokunmaya tepki veren mum sayısı

            for i in range(20, len(data)):
                window= data.iloc[i-20:i]
                low =window["Low"].min()
                high =window["High"].max()
                fib_price=low + (high - low) * level  # Fibonacci fiyat seviyesi

                current = data.iloc[i]
                prev = data.iloc[i-1]

                # Fibonacci seviyesine dokunma kontrolü
                if min(current['Low'], prev['Low']) <= fib_price <= max(current['High'], prev['High']):
                    total_touches += 1
                    if i + 3 < len(data):
                        after = data.iloc[i+1:i+4]
                        price_change = after['Close'].iloc[-1] - current['Close']

                        # En az %1 hareket tepki olarak sayılır
                        if abs(price_change) > current['Close'] * 0.01:
                            reactions +=1

            #etkinlik oranı hesapla
            rate=(reactions/ total_touches*100) if total_touches> 0 else 0
            effectiveness[f'{level*100:.1f}%'] = {"Etkinlik Oranı": f"%{rate:.1f}","Toplam Dokunma": total_touches,
                "Tepki Sayısı": reactions}

        return effectiveness

    except Exception:
        return None


# ---------------------- STREAMLIT kısmı---------------------

st.set_page_config(layout="wide", page_title="Teknik Analiz ve Portföy Uygulaması")

st.sidebar.header("Ayarlar")
ticker = st.sidebar.text_input("Hisse Senedi Sembolü", value="GARAN.IS")
interval_options = ["1d", "1h", "15m"]
period_options = {
    "1d": ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
    "1h": ["1d", "5d", "1mo", "3mo", "6mo"],
    "15m": ["1d", "5d", "1mo"]
}

interval = st.sidebar.selectbox("Zaman aralığı", options=interval_options, index=0)
period = st.sidebar.selectbox("Geçmiş veri periyodu", options=period_options[interval], index=3)

st.sidebar.subheader("Grafik Gösterim Ayarları")
show_sma = st.sidebar.checkbox("SMA Göster", value=True)
show_adx = st.sidebar.checkbox("ADX Göster", value=True)
show_rsi = st.sidebar.checkbox("RSI Göster", value=True)
show_macd = st.sidebar.checkbox("MACD Göster", value=True)
show_momentum = st.sidebar.checkbox("Momentum Göster", value=True)
show_signals = st.sidebar.checkbox("Al/Sat Sinyallerini Göster", value=True)

st.sidebar.subheader("Analiz Seçenekleri")
show_technical_indicators = st.sidebar.checkbox("Teknik Göstergeleri Göster", value=True)
show_adx_chart = st.sidebar.checkbox("ADX Grafiğini Göster", value=True)

# Gelişmiş sinyal ayarları
st.sidebar.subheader("Gelişmiş Sinyal Ayarları")
auto_detect = st.sidebar.checkbox("Otomatik RSI Aralık Tespiti", value=True)
if not auto_detect:
    rsi_lower = st.sidebar.number_input("RSI Alt Eşik (alış için)", value=35, step=1)
    rsi_upper = st.sidebar.number_input("RSI Üst Eşik (satış için)", value=70, step=1)
    rsi_test_ranges = st.sidebar.multiselect("RSI Test Seviyeleri (örn: 40-45,60-64)", 
                                            options=["30-35","35-40","40-45","45-50","50-55","55-60","60-64"],
                                            default=["40-45","60-64"])
else:
    rsi_lower, rsi_upper = 30, 70  # Varsayılan değerler
rsi_lookahead = st.sidebar.number_input("RSI Lookahead (periyot sayısı)", value=10, min_value=1)
rsi_recent_window = st.sidebar.number_input("RSI Recent Window (periyot sayısı)",value=60,min_value=1)

enable_backtest = st.sidebar.checkbox("Sinyal Backtest'ini Çalıştır", value=True)
backtest_holding_periods = st.sidebar.number_input("Backtest: Holding (periyot sayısı)", value=5, min_value=1)
st.sidebar.subheader("Teknik Seviye Analizi")
enable_technical_levels = st.sidebar.checkbox("Teknik Seviyeleri Göster", value=True)
enable_fibonacci_analysis = st.sidebar.checkbox("Fibonacci Etkinlik Analizi", value=True)

#sayfa seç kısmı
page_options = ["Teknik Analiz", "Portföy Optimizasyonu", "Sektör Analizi"]
selected_page = st.sidebar.selectbox("Sayfa Seçin", page_options)

run_analysis = st.sidebar.button("Analiz Yap")

# Tüm hisseler listesi
all_tickers = """A1CAP A1YEN ACSEL ADEL ADESE ADGYO AEFES AFYON AGESA AGHOL AGROT AGYO AHGAZ AHSGY AKBNK AKCNS AKENR AKFGY AKFIS AKFYE AKGRT AKMGY AKSA AKSEN AKSGY AKSUE AKYHO ALARK ALBRK ALCAR ALCTL ALFAS ALGYO ALKA ALKIM ALKLC ALTNY ALVES ANELE ANGEN ANHYT ANSGR ARASE ARCLK ARDYZ ARENA ARMGD ARSAN ARTMS ARZUM ASELS ASGYO ASTOR ASUZU ATAGY ATAKP ATATP ATEKS ATLAS ATSYH AVGYO AVHOL AVOD AVPGY AVTUR AYCES AYDEM AYEN AYES AYGAZ AZTEK BAGFS BAHKM BAKAB BALAT BALSU BANVT BARMA BASCM BASGZ BAYRK BEGYO BERA BESLR BEYAZ BFREN BIENY BIGCH BIGEN BIMAS BINBN BINHO BIOEN BIZIM BJKAS BLCYT BMSCH BMSTL BNTAS BOBET BORLS BORSK BOSSA BRISA BRKO BRKSN BRKVY BRLSM BRMEN BRSAN BRYAT BSOKE BTCIM BUCIM BULGS BURCE BURVA BVSAN BYDNR CANTE CASA CATES CCOLA CELHA CEMAS CEMTS CEMZY CEOEM CGCAM CIMSA CLEBI CMBTN CMENT CONSE COSMO CRDFA CRFSA CUSAN CVKMD CWENE DAGI DAPGM DARDL DCTTR DENGE DERHL DERIM DESA DESPC DEVA DGATE DGGYO DGNMO DIRIT DITAS DMRGD DMSAS DNISI DOAS DOBUR DOCO DOFER DOFRB DOGUB DOHOL DOKTA DSTKF DURDO DURKN DYOBY DZGYO EBEBK ECILC ECZYT EDATA EDIP EFORC EGEEN EGEGY EGEPO EGGUB EGPRO EGSER EKGYO EKIZ EKOS EKSUN ELITE EMKEL EMNIS ENDAE ENERGY ENJSA ENKAI ENSRI ENTRA EPLAS ERBOS ERCB EREGL ERSU ESCAR ESCOM ESEN ETILR ETYAT EUHOL EUKYO EUPWR EUREN EUYO EYGYO FADE FENER FLAP FMIZP FONET FORMT FORTE FRIGO FROTO FZLGY GARAN GARFA GEDIK GEDZA GENIL GENTS GEREL GESAN GIPTA GLBMD GLCVY GLRMK GLRYH GLYHO GMTAS GOKNR GOLTS GOODY GOZDE GRNYO GRSEL GRTHO GSDDE GSDHO GSRAY GUBRF GUNDG GWIND GZNMI HALKB HATEK HATSN HDFGS HEDEF HEKTS HKTM HLGYO HOROZ HRKET HTTBT HUBVC HUNER HURGZ ICBCT ICUGS IDGYO IEYHO IHAAS IHEVA IHGZT IHLAS IHLGM IHYAY IMASM INDES INFO INGRM INTEK INTEM INVEO INVES IPEKE ISATR ISBIR ISBTR ISCTR ISDMR ISFIN ISGSY ISGYO ISKPL ISKUR ISMEN ISSEN ISYAT IZENR IZFAS IZINV IZMDC JANTS KAPLM KAREL KARSN KARTN KATMR KAYSE KBORU KCAER KCHOL KENT KERVN KFEIN KGYO KIMMR KLGYO KLKIM KLMSN KLNMA KLRHO KLSER KLSYN KLYPV KMPUR KNFRT KOCMT KONKA KONTR KONYA KOPOL KORDS KOTON KOZAA KOZAL KRDMA KRDMB KRDMD KRGYO KRONT KRPLS KRSTL KRTEK KRVGD KSTUR KTLEV KTSKR KUTPO KUVVA KUYAS KZBGY KZGYO LIDER LIDFA LILAK LINK LKMNH LMKDC LOGO LRSHO LUKSK LYDHO LYDYE MAALT MACKO MAGEN MAKIM MAKTK MANAS MARBL MARKA MARMR MARTI MAVI MEDTR MEGAP MEGMT MEKAG MEPET MERCN MERIT MERKO METRO METUR MGROS MHRGY MIATK MMCAS MNDRS MNDTR MOBTL MOGAN MOPAS MPARK MRGYO MRSHL MSGYO MTRKS MTRYO MZHLD NATEN NETAS NIBAS NTGAZ NTHOL NUGYO NUHCM OBAMS OBASE ODAS ODINE OFSYM ONCSM ONRYT ORCAY ORGE ORMA OSMEN OSTIM OTKAR OTTO OYAKC OYAYO OYLUM OYYAT OZATD OZGYO OZKGY OZRDN OZSUB OZYSR PAGYO PAMEL PAPIL PARSN PASEU PATEK PCILT PEKGY PENGD PENTA PETKM PETUN PGSUS PINSU PKART PKENT PLTUR PNLSN PNSUT POLHO POLTK PRDGS PRKAB PRKME PRZMA PSDTC PSGYO QNBFK QNBTR QUAGR RALYH RAYSG REEDR RGYAS RNPOL RODRG ROYAL RTALB RUBNS RUZYE RYGYO RYSAS SAFKR SAHOL SAMAT SANEL SANFM SANKO SARKY SASA SAYAS SDTTR SEGMN SEGYO SEKFK SEKUR SELEC SELGD SELVA SERNT SEYKM SILVR SISE SKBNK SKTAS SKYLP SKYMD SMART SMRTG SMRVA SNGYO SNICA SNKRN SNPAM SODSN SOKE SOKM SONME SRVGY SUMAS SUNTK SURGY SUWEN TABGD TARKM TATEN TATGD TAVHL TBORG TCELL TCKRC TDGYO TEHOL TEKTU TERA TEZOL TGSAS THYAO TKFEN TKNSA TLMAN TMPOL TMSN TNZTP TOASO TRCAS TRGYO TRHOL TRILC TSGYO TSKB TSPOR TTKOM TTRAK TUCLK TUKAS TUPRS TUREX TURGG TURSG UFUK ULAS ULKER ULUFA ULUSE ULUUN UMPAS UNLU USAK VAKBN VAKFN VAKKO VANGD VBTYZ VERTU VERUS VESBE VESTL VKFYO VKGYO VKING VRGYO VSNMD YAPRK YATAS YAYLA YBTAS YEOTK YESIL YGGYO YGYO YIGIT YKBNK YKSLN YONGA YUNSA YYAPI YYLGD ZEDUR ZOREN ZRGYO""".split()

    
 
# ---------------------- TEKNİK ANALİZ SAYFASI ----------------------
# ---------------------- TEKNİK ANALİZ SAYFASI ----------------------
if selected_page =="Teknik Analiz":
    st.title("Teknik Analiz ve Portföy Uygulaması")
    
    if run_analysis:
        with st.spinner("Veriler çekiliyor ve analiz yapılıyor.."):
            try:
                df = yf.download(ticker, interval=interval, period=period, progress=False)
                if df.empty:
                    st.error("Veri bulunamadı.")
                    st.stop()
            except Exception as e:
                st.error(f"Veri çekme hatası: {e}")
                st.stop()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns=[col[0] for col in df.columns]

        required_cols=['Close', 'Open', 'High', 'Low', 'Volume']
        missing_cols =[c for c in required_cols if c not in df.columns]
        if missing_cols:
            st.error(f"Eksik sütunlar: {missing_cols}.")
            st.stop()

        df = df.dropna(how='all')
        
        # İndikatör Açıklamaları
        st.subheader("İndikatör Açıklamaları")
        st.markdown(
            """
- **RSI (Relative Strength Index)**: Aşırı alım/aşırı satım durumlarını gösteren osilatör. Genelde 70 üzeri aşırı alım, 30 altı aşırı satım sinyali verir.
- **MACD (Moving Average Convergence Divergence)**: Hızlı ve yavaş üssel hareketli ortalamaların farkı. MACD/Sinyal kesişmeleri momentum değişimlerini işaret eder. Zero-band (sıfıra yakın kesişmeler) daha temiz sinyaller verebilir.
- **ADX (Average Directional Index)**: Trendin gücünü ölçer; yüksek ADX (ör. >25) güçlü trendi gösterir. Ancak al/sat kararları için biz +DI/-DI (DMI) kesişimlerini kullanıyoruz.
- **+DI / -DI (DMI)**: Yönlü hareket göstergeleri; +DI > -DI ise alım baskısı, -DI > +DI ise satış baskısı vardır. Kesişimler hızlı sinyal verir.
- **Momentum**: Fiyatın belirli periyoddaki değişimini (farkını) gösterir; sıfırın üstüne çıkış pozitif momentumu işaret eder.
- **SMA (Basit Hareketli Ortalama)**: Fiyatın belirli periyod ortalaması; farklı periyotların kesişimleri trend yönü hakkında bilgi verir.
            """
        )

        # İndikatör hesaplamaları
        if show_sma:
            df['SMA20'] = SMA(df['Close'], 20)
            df['SMA50'] = SMA(df['Close'], 50)
            df['SMA200'] = SMA(df['Close'], 200)

        if show_adx:
            df['ADX'], df['PLUS_DI'], df['MINUS_DI'] = ADX(df)

        if show_rsi:
            df['RSI'] = RSI(df['Close'])

        if show_macd:
            df['MACD'], df['MACD_SIGNAL'], df['MACD_HIST'] = MACD(df['Close'])

        if show_momentum:
            df['MOM_10'] = momentum(df['Close'], period=10)

        df = add_statistical_features(df)

        if df.empty:
            st.error("Yeterli veri yok.")
            st.stop()

        # Otomatik RSI aralık tespiti
        if auto_detect:
            rsi_ranges = auto_detect_rsi_ranges(df)
            rsi_test_ranges = [f"{low}-{high}" for low, high in rsi_ranges]
        else:
            rsi_ranges = []
            for r in rsi_test_ranges:
                try:
                    low, high = r.split('-')
                    rsi_ranges.append((int(low), int(high)))
                except:
                    pass

        # Sinyaller
        all_signals = []
        if show_signals:
            all_signals.extend(find_macd_signals(df))
            all_signals.extend(find_macd_above_zero_signals(df))
            all_signals.extend(find_rsi_signals(df, lower=rsi_lower, upper=rsi_upper))
            all_signals.extend(find_adx_signals(df))
            all_signals.extend(find_momentum_signals(df))
            all_signals.extend(find_ma_signals(df))

        #görsellik
        st.title(f"Teknik Analiz — {ticker}") 
        fig=make_subplots(rows=1, cols=1)
        fig.add_trace(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name='OHLC'))

        if show_sma:
            if "SMA20" in df.columns:
                fig.add_trace(go.Scatter(x=df.index,y=df['SMA20'], name='SMA20', line=dict(color='blue')))
            if "SMA50" in df.columns:
                fig.add_trace(go.Scatter(x=df.index,y=df['SMA50'], name='SMA50', line=dict(color='red')))
            if "SMA200" in df.columns:
                fig.add_trace(go.Scatter(x=df.index,y=df['SMA200'], name='SMA200', line=dict(color='purple')))
        fig.update_layout(height=600, xaxis_rangeslider_visible=False, title=f"{ticker} Teknik Analiz")
        st.plotly_chart(fig, use_container_width=True)

        # ADX grafiği
        if show_adx_chart and "ADX" in df.columns:
            st.subheader("ADX Göstergesi")
            adx_fig=create_adx_chart(df, all_signals)
            st.plotly_chart(adx_fig, use_container_width=True)
            # Teknik göstergeler grafiği
        if show_technical_indicators:
            st.subheader("Teknik Göstergeler ve Sinyaller")
            tech_fig=create_technical_indicators_chart(df, all_signals)
            st.plotly_chart(tech_fig, use_container_width=True)
        st.subheader("Finansal Metrikler ve Risk Analizi")
        metrics = calculate_financial_metrics(df)
        cols =st.columns(4)
        for i, (k, v) in enumerate(metrics.items()):
            with cols[i % 4]: #with, şu bağlamda/alan içinde çalış demektir. ve burda 4 sütuna böldük.
                st.metric(k, v)

        # Risk metrikleri yorumu
        def safe_float(x):
            try:
                return float(str(x).strip("%"))
            except Exception:
                return 0.0

        sharpe_value=safe_float(metrics.get("Sharpe Oranı (Rf=0)", 0))
        max_drawdown=safe_float(metrics.get("Maksimum Çekilme", "0%"))
        var_95=safe_float(metrics.get("Value at Risk (%95)", "0%"))
        volatility=safe_float(metrics.get("Getiri Volatilitesi (Std)", "0%"))
        col1, col2, col3, col4=st.columns(4)

        with col1:
            if sharpe_value >1.0:
                st.success("**Sharpe Oranı: İyi** - Risk başına getiri yüksek")
            elif sharpe_value > 0.5:
                st.info("**Sharpe Oranı: Orta** - Risk-getiri dengesi makul")
            else:
                st.warning("**Sharpe Oranı: Düşük** - Risk başına getiri zayıf")

        with col2:
            if max_drawdown>-20:
                st.success("**Maks. Çekilme: Makul** -Büyük kayıplar sınırlı")
            elif max_drawdown>-40:
                st.warning("**Maks. Çekilme: Yüksek** -Önemli düşüş riski var")
            else:
                st.error("**Maks. Çekilme: Çok Yüksek** -Aşırı riskli")

        with col3:
            if var_95>-3:
                st.success("**VaR: Düşük Risk** -Günlük kayıp potansiyeli sınırlı")
            elif var_95>-6:
                st.info("**VaR: Orta Risk** -Makul günlük kayıp potansiyeli")
            else:
                st.warning("**VaR: Yüksek Risk** -Büyük günlük kayıp potansiyeli")

        with col4:
            if volatility<2:
                st.success("**Volatilite: Düşük** -Fiyat dalgalanması sınırlı")
            elif volatility<5:
                st.info("**Volatilite: Orta** -Normal fiyat dalgalanması")
            else:
                st.warning("**Volatilite: Yüksek** - Büyük fiyat dalgalanması")

        # Trend analizi
        st.subheader("Trend Analizi")
        trend_text, trend_icons, _= determine_trend(df)
        st.markdown(trend_text)

        # RSI test uyarıları
        rsi_alerts=detect_rsi_test_levels(df, ranges=rsi_ranges,lookahead=rsi_lookahead, recent_window=rsi_recent_window)
        if rsi_alerts:
            st.subheader("RSI Test Uyarıları")
            for a in rsi_alerts:
                st.write(f"- **{a['status']}** {a['range']} — {a['start'].date()} → {a['end'].date()}: {a['explanation']}")

        # MACD uyarıları
        macd_alerts = detect_macd_zero_region_signals(df)
        if macd_alerts:
            st.subheader("MACD Zero-Band Uyarıları")
            for idx, tag, text in macd_alerts:
                st.write(f"- {idx.date()}: **{tag}** — {text}")
        if enable_backtest:
            buy_signals = []
            for s in all_signals:
                tag = s[2]
                if tag.endswith('_AL') and (tag.startswith('DMI_') or tag.startswith('MACD_') or tag.startswith('RSI_') or tag.startswith('MOM_') or tag.startswith('MA_')):
                    buy_signals.append(s)

            metrics_back, df_back = evaluate_signals(df, buy_signals, holding_days=backtest_holding_periods)
            st.subheader("Sinyal Backtest Sonuçları")
            st.write(f"**Backtest Parametreleri**: {backtest_holding_periods} gün tutma süresi")
            st.write("**Kullanılan Sinyaller**: MACD, RSI, DMI (+DI/-DI), Momentum, Hareketli Ortalama kesişimleri")
            
            if isinstance(metrics_back, dict) and "n_signals" in metrics_back:
                col1,col2,col3,col4=st.columns(4)
                col1.metric("Sinyal Sayısı", metrics_back['n_signals'])
                col2.metric("Ort. Getiri (%)", f"{metrics_back['mean_return_pct']:.2f}")
                col3.metric("Başarı Oranı (%)", f"{metrics_back['win_rate']:.2f}")
                col4.metric("Toplam Getiri (%)", f"{metrics_back['cum_return_pct']:.2f}")
                
                st.dataframe(df_back.tail(50))
            else:
                st.write(metrics_back.get("message","Değerlendirilemedi"))
        if enable_technical_levels:
            st.subheader("Teknik Seviye Analizi - Destek ve Dirençler")
            
            levels=calculate_support_resistance_levels(df)
            
            if levels:
                col1, col2,col3,col4,col5=st.columns(5)
                col1.metric("Mevcut Fiyat", f"{levels['Mevcut Fiyat']:.2f}")
                col2.metric("Destek Seviyesi",f"{levels['Destek Seviyesi']:.2f}")
                col3.metric("Direnç Seviyesi",f"{levels['Direnç Seviyesi']:.2f}")
                col4.metric("Destek Uzaklığı",f"%{levels['Destekte Uzaklık']:.1f}")
                col5.metric("Direnç Uzaklığı",f"%{levels['Dirençte Uzaklık']:.1f}")
                current_price =levels['Mevcut Fiyat']
                support=levels['Destek Seviyesi']
                resistance =levels['Direnç Seviyesi']
                support_dist =levels['Destekte Uzaklık']
                resistance_dist =levels['Dirençte Uzaklık']
                # SON 5 GÜN DESTEK/DİRENÇ DOKUNMA KONTROLÜ
                recent_data=df.tail(5)
                support_touched =False
                resistance_touched =False
                support_touch_dates =[]
                resistance_touch_dates =[]
                
                # %1 tolerans ile destek/direnç dokunma kontrolü
                tolerance=0.01 
                
                for date, row in recent_data.iterrows():
                    low_price=row['Low']
                    high_price=row['High']
                    
                    # Destek dokunma kontrolü (Low değeri destek seviyesine yakın mı?)
                    if abs(low_price -support) /support <= tolerance:
                        support_touched=True
                        support_touch_dates.append(date.strftime('%Y-%m-%d'))
                    
                    # Direnç dokunma kontrolü (High değeri direnç seviyesine yakın mı?)
                    if abs(high_price-resistance)/resistance <= tolerance:
                        resistance_touched = True
                        resistance_touch_dates.append(date.strftime('%Y-%m-%d'))
                
                # Dokunma analizi yorumu
                touch_analysis = ""
                if support_touched and resistance_touched:
                    touch_analysis = f"**ÇİFT SEVİYE TESTİ**: Son 5 gün içinde hem destek ({', '.join(support_touch_dates)}) hem de direnç ({', '.join(resistance_touch_dates)}) seviyelerine dokunuldu."
                elif support_touched:
                    touch_analysis = f"**DESTEK TESTİ**: Son 5 gün içinde destek seviyesine dokunuldu ({', '.join(support_touch_dates)})."
                elif resistance_touched:
                    touch_analysis = f"**DİRENÇ TESTİ**: Son 5 gün içinde direnç seviyesine dokunuldu ({', '.join(resistance_touch_dates)})."
                else:
                    touch_analysis = "**HENÜZ TEST YOK**: Son 5 gün içinde destek veya direnç seviyelerine dokunulmadı."
                
                if current_price <= support*1.01:
                    st.success(f"""
                    **DESTEK BÖLGESİNDE - ALIM FIRSATI**
                    - **Durum:** Fiyat ana destek seviyesine yakın
                    - **Beklenti:** Destekten yükseliş beklenebilir
                    - **Strateji:** Düşük riskle alım yapılabilir
                    - **Stop-loss:** Destek kırılırsa çıkış
                    - **Hedef:** Bir sonraki direnç seviyesi
                    
                    {touch_analysis}
                    """)
                elif current_price>=resistance*0.99:  
                    st.warning(f"""
                    ** DİRENÇ BÖLGESİNDE - DİKKAT**
                    - **Durum:** Fiyat ana direnç seviyesine yakın
                    - **Beklenti:** Dirençten dönüş veya kırılım
                    - **Strateji:** Mevcut pozisyonları gözden geçirin
                    - **Kırılım:** Yukarı yönlü breakout için hazırlık
                    - **Reddetme:** Dirençten dönüşte satış/short
                    
                    {touch_analysis}
                    """)
                elif support_dist<5:  # Desteke yakın
                    st.info(f"""
                    **DESTEĞE YAKIN - POTANSİYEL ALIM**
                    - **Durum:** Destek seviyesine %5'ten daha yakın
                    - **Fırsat:** Destek testi alım fırsatı sunabilir
                    - **Risk/Yönetim:** Stop-loss destek altına konmalı
                    - **Onay:** Destek tutarsa güçlü alım sinyali
                    
                    {touch_analysis}
                    """)
                elif resistance_dist < 5:  # Dirençe yakın
                    st.info(f"""**DİRENCE YAKIN - POTANSİYEL SATIŞ**
                    - **Durum:** Direnç seviyesine %5'ten daha yakın
                    - **Fırsat:** Direnç testi satış fırsatı sunabilir
                    - **Risk/Yönetim:** Stop-loss direnç üstüne konmalı
                    - **Kırılım:** Direnç aşılırsa trend değişimi
                    
                    {touch_analysis}
                    """)
                else:
                    st.info(f"""**NÖTR BÖLGE - BEKLEYİŞ**
                    - **Durum:** Fiyat destek/direnç arası ortada
                    - **Beklenti:** Yön belirleyici hareket bekleniyor
                    - **Strateji:** Breakout veya breakdown bekleyişi
                    - **Takip:** Hacim artışı ile yön onayı {touch_analysis}
                    """)
                
                #Fibonacci seviyeleri tablo olarak gösteriliyor
                st.subheader("Fibonacci Seviyeleri")
                fib_data = []
                for level, price in levels['Fibonacci Seviyeleri'].items():
                    distance_from_current = ((levels['Mevcut Fiyat'] - price) / price) * 100
                    status="Üzerinde" if levels['Mevcut Fiyat'] > price else 'Altında'
                    
                    importance =""
                    if level in ['38.2', '50.0', '61.8']:
                        importance="Önemli"
                    elif level in ['23.6', '76.4']:
                        importance="Orta"
                    else:
                        importance="Zayıf"
                    fib_data.append({'Seviye': f'%{level}','Fiyat': f"{price:.2f}",'Mevcut Durum': status,'Uzaklık': f"%{distance_from_current:.1f}",'Önem': importance})
                
                fib_df= pd.DataFrame(fib_data)
                st.dataframe(fib_df,use_container_width=True)
                if enable_fibonacci_analysis:
                    st.subheader("Fibonacci Etkinlik Analizi (Son 100 Gün)")
                    fib_effectiveness =analyze_fibonacci_effectiveness(df) 
                    if fib_effectiveness:
                        effect_data = []
                        for level, stats in fib_effectiveness.items():
                            effect_data.append({
                                'Fibonacci Seviyesi': level,
                                'Etkinlik Oranı': stats['Etkinlik Oranı'],
                                'Toplam Dokunma': stats['Toplam Dokunma'],
                                'Başarılı Tepki': stats['Tepki Sayısı']
                            })
                        
                        effect_df = pd.DataFrame(effect_data)
                        st.dataframe(effect_df, use_container_width=True)
                        
                        avg_effectiveness = sum([float(stats['Etkinlik Oranı'].replace('%', '')) 
                                               for stats in fib_effectiveness.values()]) / len(fib_effectiveness)  
                        if avg_effectiveness>60:
                            st.success(f"**YÜKSEK ETKİNLİK:** Fibonacci seviyeleri bu hissede oldukça etkili (%{avg_effectiveness:.1f} ortalama)")
                        elif avg_effectiveness > 40:
                            st.info(f"**ORTA ETKİNLİK:** Fibonacci seviyeleri makul derecede etkili (%{avg_effectiveness:.1f} ortalama)")
                        else:
                            st.warning(f"**DÜŞÜK ETKİNLİK:** Fibonacci seviyeleri bu hissede sınırlı etkiye sahip (%{avg_effectiveness:.1f} ortalama)")
                
                #sade ve temiz grafik sadece destek ve direnç
                st.subheader("Destek ve Direnç Seviyeleri")
                fig =go.Figure()
                
                # Fiyat grafiği
                fig.add_trace(go.Candlestick(
                    x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],name='Fiyat'))
                fig.add_hline(y=levels['Destek Seviyesi'], line_dash="solid", line_color="green",line_width=3,
                    annotation_text=f"Destek: {levels['Destek Seviyesi']:.2f}",annotation_position="bottom right")
                fig.add_hline(y=levels['Direnç Seviyesi'], line_dash="solid", line_color="red",line_width=3,annotation_text=f"Direnç: {levels['Direnç Seviyesi']:.2f}", annotation_position="top right")
                
                #mevcut fiyat çizgisi
                fig.add_hline(y=levels['Mevcut Fiyat'],line_dash="dash", line_color="blue",
                    line_width=2,annotation_text=f"Mevcut: {levels['Mevcut Fiyat']:.2f}",annotation_position="left")
                
                fig.update_layout(height=600,title="Destek ve Direnç Seviyeleri",xaxis_title="Tarih",yaxis_title="Fiyat",
                    showlegend=True,
                    xaxis_rangeslider_visible=False,
                    plot_bgcolor='white',yaxis=dict(gridcolor='lightgray', gridwidth=1),xaxis=dict(gridcolor='lightgray', gridwidth=1))
                st.plotly_chart(fig, use_container_width=True)
                
    else:
        st.info("'Analiz Yap' butonuna tıklayın.")
        st.markdown("""
        ### Özellikler:
        - **Gelişmiş Teknik Analiz**: RSI, MACD, ADX, Momentum ve daha fazlası
        - **Trend Analizi**: Çoklu zaman dilimi trend değerlendirmesi
        - **Finansal Metrikler**: Sharpe oranı, volatilite ve risk analizi
        - **Otomatik RSI Aralık Tespiti**: RSI'nın en yoğun olduğu bölgeleri otomatik bulma
        - **Sinyal Backtesti**: Tüm indikatör sinyallerini test etme

        ### Yeni Eklenen Özellikler:
        - **Portföy Optimizasyonu**: Markowitz portföy optimizasyonu ile optimal dağılım
        - **Sektör Analizi**: Sektör bazlı performans karşılaştırması
        - **Teknik Seviye Analizi**: Destek, direnç ve Fibonacci analizleri
        """)


###############################################################################################


# ---------------------- PORTFÖY OPTİMİZASYONU SAYFASI --
elif selected_page=="Portföy Optimizasyonu":
    st.title(" Portföy Optimizasyonu")
    st.info("Markowitz Portföy Optimizasyonu ile optimal hisse dağılımını bulun.")
    selected_tickers = st.multiselect(
        "Portföye Eklenecek Hisseler",options=all_tickers,default=[t for t in ["GARAN","AKBNK","ISCTR"] if t in all_tickers])
    period_option=st.selectbox("Veri Periyodu", ["3mo","6mo","1y","2y"], index=2)
    risk_free_input=st.number_input("Yıllık Risksiz Getiri (ör: 0.03 = %3)", value=0.03, step=0.001, format="%.3f")
    # Hisse sembollerine .IS eklenmeli (yfinance için)
    selected_tickers_yf= [t + ".IS" for t in selected_tickers]
    # portföy optimizasyonu butonu ekleyelim
    if st.button("Portföyü Optimize Et"):
        if len(selected_tickers)<2:
            st.warning("Lütfen en az 2 hisse seçin.")
        else:
            with st.spinner("Portföy optimizasyonu yapılıyor.."):
                weights, port_ret, port_risk, sharpe, valid_tickers = portfolio_optimization(selected_tickers_yf, period=period_option, risk_free_rate=risk_free_input)
                if weights is None:
                    st.error("Optimizasyon yapılamadı veya yeterli veri yok. Seçtiğiniz hisselerin verisini kontrol edin.")
                else:
                    #Portföy tablosu
                    portfolio_df=pd.DataFrame({'Hisse': valid_tickers,'Ağırlık (%)': (weights * 100).round(2)}).sort_values('Ağırlık (%)', ascending=False).reset_index(drop=True)

                    col1, col2=st.columns([1,1])
                    with col1:
                        st.subheader("Optimal Portföy Dağılımı")
                        st.dataframe(portfolio_df, use_container_width=True)
                    with col2:
                        fig=go.Figure(data=[go.Pie(labels=portfolio_df['Hisse'], values=portfolio_df['Ağırlık (%)'], hole=0.35)])
                        fig.update_layout(title="Portföy Dağılımı")
                        st.plotly_chart(fig, use_container_width=True)
                    st.subheader(" Portföy Performans Metrikleri")
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Beklenen Yıllık Getiri", f"{port_ret*100:.2f}%" if port_ret is not None and np.isfinite(port_ret) else "—")
                    col2.metric("Yıllık Risk (Std)", f"{port_risk*100:.2f}%" if port_risk is not None and np.isfinite(port_risk) else "—")
                    col3.metric("Sharpe Oranı", f"{sharpe:.2f}" if sharpe is not None and np.isfinite(sharpe) else "Tanımsız")
                    col4.metric("Hisse Sayısı", len(valid_tickers))
                    st.success("Optimizasyon tamamlandı.")

# ---------------------- SEKTÖR ANALİZİ SAYFASI -----
elif selected_page == "Sektör Analizi":
    st.title(" Sektör Analizi")
    st.info("BIST sektörlerinin performans karşılaştırması")
    period_option=st.selectbox("Analiz Periyodu", ["1mo", "3mo", "6mo", "1y"],index=0)   
    # Session state ile sonuçları saklarız böylece seçimde başa dönmez
    if "sector_results" not in st.session_state:
        st.session_state.sector_results = None

    if st.button("Sektör Analizini Çalıştır"):
        with st.spinner("Sektör analizi yapılıyor..."): 
            sector_performance, sector_details, sectors= sector_analysis(period=period_option) 
            if not sector_performance:
                st.error("Sektör analizi yapılamadı. Lütfen daha sonra tekrar deneyin.")
                st.session_state.sector_results= None
            else:
                # Sonuçları sakla
                st.session_state.sector_results={"sector_performance": sector_performance,"sector_details": sector_details}

    # Eğer daha önce analiz yapıldıysa, buradan devam et
    if st.session_state.sector_results:
        sector_performance = st.session_state.sector_results["sector_performance"]
        sector_details = st.session_state.sector_results["sector_details"]
        st.subheader("Sektör Performans Karşılaştırması")
        
        performance_data=[]
        for sector, data in sector_performance.items():
            performance_data.append({'Sektör': sector,'Ortalama Getiri (%)': f"{data['Ortalama Getiri']:.2f}",
                'En İyi Getiri (%)': f"{data['En İyi Getiri']:.2f}",
                'En Kötü Getiri (%)': f"{data['En Kötü Getiri']:.2f}",
                'Başarılı Hisse Sayısı': data['Başarılı Hisse Sayısı'],'En İyi Hisse': data['En İyi Hisse'],'En Kötü Hisse': data['En Kötü Hisse']})
        
        performance_df=pd.DataFrame(performance_data)
        performance_df=performance_df.sort_values('Ortalama Getiri (%)', key=lambda x: x.str.replace('%','').astype(float), ascending=False)
        st.dataframe(performance_df, use_container_width=True)
        st.subheader(" Performans Özeti")
        best_sector=max(sector_performance.items(), key=lambda x: x[1]['Ortalama Getiri'])
        worst_sector=min(sector_performance.items(), key=lambda x: x[1]['Ortalama Getiri'])
        
        col1, col2 = st.columns(2)
        with col1:
            st.success(f"**En İyi Performans: {best_sector[0]}**")
            st.write(f"Ortalama Getiri: %{best_sector[1]['Ortalama Getiri']:.2f}")
            st.write(f"En İyi Hisse: {best_sector[1]['En İyi Hisse']} (%{best_sector[1]['En İyi Getiri']:.2f})")
            st.write(f"Başarılı Hisse Sayısı: {best_sector[1]['Başarılı Hisse Sayısı']}")
        with col2:
            st.error(f"**En Kötü Performans: {worst_sector[0]}**")
            st.write(f"Ortalama Getiri: %{worst_sector[1]['Ortalama Getiri']:.2f}")
            st.write(f"En Kötü Hisse: {worst_sector[1]['En Kötü Hisse']} (%{worst_sector[1]['En Kötü Getiri']:.2f})")
            st.write(f"Başarılı Hisse Sayısı: {worst_sector[1]['Başarılı Hisse Sayısı']}")
        st.subheader("Sektör Detay Analizi")
        selected_sector=st.selectbox("Detayını Görmek İstediğiniz Sektör", list(sector_performance.keys()))       
        if selected_sector in sector_details:
            st.write(f"**{selected_sector} Sektörü - Hisse Bazlı Getiriler**")
            
            sector_stocks=sector_details[selected_sector]
            sorted_stocks=sorted(sector_stocks.items(),key=lambda x: x[1],reverse=True)
            # Hisse getirileri tablosu
            stock_data=[]
            for stock,return_pct in sorted_stocks:     
                stock_data.append({'Hisse': stock,
                    'Getiri (%)':f"{return_pct:.2f}",
                    'Durum': '📈' if return_pct> 0 else '📉'})
                    
            stock_df=pd.DataFrame(stock_data)
            st.dataframe(stock_df,use_container_width=True) #usecontainer:tabloyu bulunduğu sütunun genişliğine göre tam sığdırır.

