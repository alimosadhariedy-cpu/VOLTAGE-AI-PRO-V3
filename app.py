import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import io
from PIL import Image
import cv2

st.set_page_config(page_title="VOLTAGE AI PRO V3", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
html,body,[class*="css"]{font-family:Inter,sans-serif}
.stApp{background:radial-gradient(ellipse at 12% 0%,#192b40 0%,#0b1421 48%,#070c14 100%);color:#eef4fb}
.block-container{max-width:1380px;padding-top:1.1rem;padding-bottom:3rem}
.hero{background:linear-gradient(120deg,rgba(26,51,72,.98),rgba(12,23,38,.98));border:1px solid #2b4962;border-radius:22px;padding:23px;margin-bottom:15px}
.brand{color:#b9f34c;font-size:12px;letter-spacing:3px;font-weight:900}
.muted{color:#9fb2c7;font-size:13px}
.panel{background:rgba(17,29,44,.94);border:1px solid #293f55;border-radius:17px;padding:16px;margin:8px 0}
.signal{border-radius:18px;padding:20px;text-align:center;border:1px solid #344b62;background:#132337}
.buy{color:#b9f34c;font-size:36px;font-weight:900}.sell{color:#ff786b;font-size:36px;font-weight:900}.wait{color:#ffd16b;font-size:36px;font-weight:900}
div[data-testid="stMetric"]{background:#111e2e;border:1px solid #293f55;padding:12px;border-radius:14px}
.stButton button{border-radius:12px;min-height:44px;font-weight:800}
[data-testid="stSidebar"]{background:#0d1725}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state: st.session_state.history=[]

# ---------- Data handling ----------
def make_demo(n=650, seed=31):
    rng=np.random.default_rng(seed)
    # Synthetic OHLC only for UI/testing; never presented as live quotes.
    regimes=np.repeat([0.00010,-0.00005,0.00018,0.0],[150,120,190,190])[:n]
    noise=rng.normal(0,0.0018,n)
    ret=regimes+noise
    close=1.085*np.exp(np.cumsum(ret))
    open_=np.r_[close[0],close[:-1]]
    spread=rng.uniform(.00025,.0018,n)
    high=np.maximum(open_,close)+spread*rng.uniform(.3,1,n)
    low=np.minimum(open_,close)-spread*rng.uniform(.3,1,n)
    return pd.DataFrame({"time":pd.date_range(end=pd.Timestamp.now().floor("min"),periods=n,freq="5min"),
                         "open":open_,"high":high,"low":low,"close":close,
                         "volume":rng.integers(100,1000,n)})

def load_ohlc(file):
    d=pd.read_csv(file)
    d.columns=[str(c).strip().lower() for c in d.columns]
    aliases={"date":"time","datetime":"time","timestamp":"time","vol":"volume",
             "open_price":"open","high_price":"high","low_price":"low","close_price":"close"}
    d=d.rename(columns=aliases)
    needed=["open","high","low","close"]
    missing=[c for c in needed if c not in d.columns]
    if missing: raise ValueError("أعمدة OHLC الناقصة: "+", ".join(missing))
    for c in needed+ (["volume"] if "volume" in d.columns else []):
        d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d.dropna(subset=needed)
    valid=(d.high>=d[["open","close","low"]].max(axis=1)) & (d.low<=d[["open","close","high"]].min(axis=1))
    d=d.loc[valid].copy()
    if "time" in d:
        d["time"]=pd.to_datetime(d["time"],errors="coerce")
        if d.time.notna().all():
            d=d.sort_values("time")
    else:
        d["time"]=np.arange(len(d))
    d=d.drop_duplicates(subset=["time"]).reset_index(drop=True)
    if len(d)<80: raise ValueError("ارفع 80 شمعة على الأقل لتحليل واختبار أكثر فائدة.")
    return d

# ---------- Indicators and candle patterns ----------
def add_indicators(d):
    x=d.copy()
    c=x.close
    x["ema9"]=c.ewm(span=9,adjust=False).mean()
    x["ema21"]=c.ewm(span=21,adjust=False).mean()
    x["ema50"]=c.ewm(span=50,adjust=False).mean()
    x["ema200"]=c.ewm(span=200,adjust=False).mean()
    delta=c.diff()
    up=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()
    dn=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    rs=up/dn.replace(0,np.nan)
    x["rsi"]=(100-100/(1+rs)).replace([np.inf,-np.inf],np.nan).fillna(50)
    e12=c.ewm(span=12,adjust=False).mean()
    e26=c.ewm(span=26,adjust=False).mean()
    x["macd"]=e12-e26
    x["macd_signal"]=x.macd.ewm(span=9,adjust=False).mean()
    x["macd_hist"]=x.macd-x.macd_signal
    prev=c.shift()
    tr=pd.concat([(x.high-x.low),(x.high-prev).abs(),(x.low-prev).abs()],axis=1).max(axis=1)
    x["atr"]=tr.ewm(alpha=1/14,adjust=False).mean()
    x["atr_pct"]=x.atr/c.replace(0,np.nan)*100
    x["volatility"]=c.pct_change().rolling(20).std()*np.sqrt(20)*100
    x["volume_sma"]=x.volume.rolling(20).mean() if "volume" in x else np.nan
    return x

def candle_patterns(d):
    x=d.copy()
    o,h,l,c=[x[k] for k in ["open","high","low","close"]]
    body=(c-o).abs()
    rng=(h-l).replace(0,np.nan)
    upper=h-np.maximum(o,c)
    lower=np.minimum(o,c)-l
    prev_o=o.shift(); prev_c=c.shift()
    out=[[] for _ in range(len(x))]
    for i in range(len(x)):
        b=float(body.iloc[i]); r=float(rng.iloc[i]) if pd.notna(rng.iloc[i]) else 0
        if r<=0: continue
        up=float(upper.iloc[i]); lo=float(lower.iloc[i]); bullish=c.iloc[i]>o.iloc[i]; bearish=c.iloc[i]<o.iloc[i]
        if b/r<=0.10: out[i].append("Doji")
        if lo>=2*b and up<=0.7*b and b/r<0.4 and bullish: out[i].append("Hammer")
        if up>=2*b and lo<=0.7*b and b/r<0.4 and bearish: out[i].append("Shooting Star")
        if i>0:
            po=float(prev_o.iloc[i]); pc=float(prev_c.iloc[i])
            if bullish and pc<po and o.iloc[i]<=pc and c.iloc[i]>=po: out[i].append("Bullish Engulfing")
            if bearish and pc>po and o.iloc[i]>=pc and c.iloc[i]<=po: out[i].append("Bearish Engulfing")
    x["patterns"]=out
    return x

def analyze_row(x, idx=-1):
    r=x.iloc[idx]
    score=0; reasons=[]
    # Trend stack
    if r.ema9>r.ema21>r.ema50:
        score+=2; reasons.append(("إيجابي","ترتيب EMA 9/21/50 صاعد"))
    elif r.ema9<r.ema21<r.ema50:
        score-=2; reasons.append(("سلبي","ترتيب EMA 9/21/50 هابط"))
    else: reasons.append(("محايد","المتوسطات غير متوافقة"))
    # EMA200 long-term context
    if pd.notna(r.ema200):
        if r.close>r.ema200: score+=1; reasons.append(("إيجابي","السعر أعلى EMA 200"))
        elif r.close<r.ema200: score-=1; reasons.append(("سلبي","السعر أسفل EMA 200"))
    # MACD momentum
    if r.macd>r.macd_signal and r.macd_hist>0:
        score+=1; reasons.append(("إيجابي","MACD فوق خط الإشارة"))
    elif r.macd<r.macd_signal and r.macd_hist<0:
        score-=1; reasons.append(("سلبي","MACD أسفل خط الإشارة"))
    else: reasons.append(("محايد","زخم MACD مختلط"))
    # RSI with overbought/oversold restraint
    if 52<=r.rsi<=68: score+=1; reasons.append(("إيجابي","RSI يدعم الزخم الصاعد"))
    elif 32<=r.rsi<=48: score-=1; reasons.append(("سلبي","RSI يدعم الزخم الهابط"))
    elif r.rsi>=72: reasons.append(("تحذير","RSI مرتفع وقد يكون متشبعًا شرائيًا"))
    elif r.rsi<=28: reasons.append(("تحذير","RSI منخفض وقد يكون متشبعًا بيعيًا"))
    # Candle pattern
    pats=r.patterns if isinstance(r.patterns,list) else []
    if any(p in pats for p in ["Bullish Engulfing","Hammer"]):
        score+=1; reasons.append(("إيجابي","نموذج شموع انعكاسي صاعد"))
    if any(p in pats for p in ["Bearish Engulfing","Shooting Star"]):
        score-=1; reasons.append(("سلبي","نموذج شموع انعكاسي هابط"))
    # Avoid forcing signal in high volatility
    if pd.notna(r.atr_pct) and r.atr_pct>1.5:
        reasons.append(("تحذير","التذبذب مرتفع؛ يلزم الحذر"))
    if score>=4: signal="BUY"
    elif score<=-4: signal="SELL"
    else: signal="WAIT"
    strength=min(95,50+abs(score)*7)
    if signal=="WAIT": strength=max(50,strength-8)
    return signal,score,strength,reasons

def resample_tf(d, rule):
    if not pd.api.types.is_datetime64_any_dtype(d.time):
        return None
    z=d.set_index("time").resample(rule).agg({"open":"first","high":"max","low":"min","close":"last",**({"volume":"sum"} if "volume" in d else {})}).dropna().reset_index()
    if len(z)<60: return None
    return add_indicators(candle_patterns(add_indicators(z)))

def build_chart(d):
    fig=make_subplots(rows=3,cols=1,shared_xaxes=True,vertical_spacing=.045,row_heights=[.62,.2,.18],
                      subplot_titles=("Candlestick + EMA","RSI 14","MACD"))
    fig.add_trace(go.Candlestick(x=d.time,open=d.open,high=d.high,low=d.low,close=d.close,name="OHLC"),row=1,col=1)
    for k,n in [("ema9","EMA 9"),("ema21","EMA 21"),("ema50","EMA 50"),("ema200","EMA 200")]:
        fig.add_trace(go.Scatter(x=d.time,y=d[k],name=n,mode="lines",line=dict(width=1.2)),row=1,col=1)
    fig.add_trace(go.Scatter(x=d.time,y=d.rsi,name="RSI",line=dict(width=1.4)),row=2,col=1)
    fig.add_hline(y=70,line_dash="dot",row=2,col=1); fig.add_hline(y=30,line_dash="dot",row=2,col=1)
    fig.add_trace(go.Scatter(x=d.time,y=d.macd,name="MACD",line=dict(width=1.2)),row=3,col=1)
    fig.add_trace(go.Scatter(x=d.time,y=d.macd_signal,name="Signal",line=dict(width=1.2)),row=3,col=1)
    fig.update_layout(template="plotly_dark",height=760,margin=dict(l=8,r=8,t=45,b=8),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",xaxis_rangeslider_visible=False,legend=dict(orientation="h",y=1.03))
    return fig

# ---------- Screenshot / camera analysis ----------
def inspect_chart_image(uploaded):
    """Heuristic visual inspection of a cropped candlestick chart screenshot.
    This does not recover exact OHLC prices or guarantee a future direction.
    """
    image=Image.open(uploaded).convert("RGB")
    arr=np.array(image)
    h,w=arr.shape[:2]
    # Ignore a small border where chart labels/toolbars commonly appear.
    y0=int(h*0.08); y1=int(h*0.90); x0=int(w*0.05); x1=int(w*0.97)
    crop=arr[y0:y1,x0:x1]
    hsv=cv2.cvtColor(crop,cv2.COLOR_RGB2HSV)
    # Common chart colors; thresholds intentionally broad and may need adjustment
    # for unusual themes. Neutral/monochrome candles are not reliably recognized.
    green=cv2.inRange(hsv,np.array([35,45,45]),np.array([100,255,255]))
    red1=cv2.inRange(hsv,np.array([0,55,45]),np.array([13,255,255]))
    red2=cv2.inRange(hsv,np.array([167,55,45]),np.array([180,255,255]))
    red=cv2.bitwise_or(red1,red2)
    kernel=np.ones((3,3),np.uint8)
    green=cv2.morphologyEx(green,cv2.MORPH_OPEN,kernel)
    red=cv2.morphologyEx(red,cv2.MORPH_OPEN,kernel)
    def blobs(mask):
        n,lab,stats,cent=cv2.connectedComponentsWithStats(mask,8)
        found=[]
        for i in range(1,n):
            x,y,bw,bh,area=stats[i]
            if area>=8 and bh>=4 and bw<=max(30,int(crop.shape[1]*0.08)):
                found.append((int(x),int(y),int(bw),int(bh),int(area),float(cent[i][1])))
        return sorted(found,key=lambda z:z[0])
    gb=blobs(green); rb=blobs(red)
    gc=int(np.count_nonzero(green)); rc=int(np.count_nonzero(red))
    total=gc+rc
    if total<100 or len(gb)+len(rb)<3:
        return image,{"ok":False,"message":"لم أتعرف على شموع ملوّنة بوضوح. قصّ الصورة بحيث يظهر الرسم فقط، وتأكد أن الشموع خضراء/حمراء وليست رمادية."}
    # Estimate direction from the vertical movement of colored candle-like blobs.
    # Image y increases downward; lower y means higher chart price.
    items=[(x,y+bh/2,area,color) for x,y,bw,bh,area,yc in gb for y in [int(yc-bh/2)] for color in ["green"]]
    items += [(x,y+bh/2,area,color) for x,y,bw,bh,area,yc in rb for y in [int(yc-bh/2)] for color in ["red"]]
    items=sorted(items,key=lambda z:z[0])
    # Keep the right-most visible components as a rough recent segment.
    recent=items[-min(24,len(items)):]
    first=np.mean([q[1] for q in recent[:max(1,len(recent)//2)]])
    last=np.mean([q[1] for q in recent[max(1,len(recent)//2):]]) if len(recent)>1 else first
    green_share=gc/total
    if last < first-2 and green_share>0.52:
        direction="ميل بصري صاعد"; sig="BUY"
    elif last > first+2 and green_share<0.48:
        direction="ميل بصري هابط"; sig="SELL"
    else:
        direction="غير حاسم"; sig="WAIT"
    return image,{"ok":True,"signal":sig,"direction":direction,"green_pixels":gc,"red_pixels":rc,
                  "green_share":green_share*100,"detected_shapes":len(items),
                  "message":"قراءة بصرية تقريبية للألوان ومواقع الأجسام؛ قد تتأثر بألوان المؤشرات والخلفية وعناصر المنصة."}

# ---------- Header / sidebar ----------
st.markdown("""
<div class="hero">
 <div class="brand">⚡ VOLTAGE AI • ADVANCED ENGINE</div>
 <h1 style="margin:8px 0 4px;font-size:36px">VOLTAGE AI PRO V3</h1>
 <div class="muted">Multi-indicator engine • Candle patterns • Multi-timeframe context • Walk-forward test</div>
</div>""",unsafe_allow_html=True)
with st.sidebar:
    st.markdown("## ⚡ VOLTAGE AI PRO")
    st.caption("V3 • Advanced Analysis")
    market=st.selectbox("السوق",["EUR/USD OTC","GBP/USD OTC","USD/JPY OTC","EUR/USD","GBP/USD","BTC/USD","ETH/USD"])
    base_tf=st.selectbox("الفريم الأساسي",["M1","M5","M15","M30","H1","H4","D1"],index=1)
    data_mode=st.radio("مصدر البيانات",["رفع ملف CSV","بيانات تجريبية"])
    st.divider()
    st.caption("لا يوجد اتصال مباشر بمنصة تداول أو تنفيذ صفقات.")

st.markdown("### 📷 تصوير الشموع وتحليل صورة الشارت")
st.info("افتح الرسم على الموبايل، كبّر منطقة الشموع، ثم التقط صورة واضحة يظهر فيها الرسم فقط قدر الإمكان. اسمح للمتصفح باستخدام الكاميرا عند الطلب.")
cam_col, upload_col = st.columns(2)
with cam_col:
    camera_photo=st.camera_input("افتح الكاميرا وصوّر الشارت",key="chart_camera")
with upload_col:
    gallery_photo=st.file_uploader("أو اختر صورة من المعرض",type=["png","jpg","jpeg","webp"],key="chart_gallery")
photo= camera_photo if camera_photo is not None else gallery_photo
if photo is not None:
    try:
        shown,visual=inspect_chart_image(photo)
        st.image(shown,caption="الصورة التي تم التقاطها / رفعها",use_container_width=True)
        if visual.get("ok"):
            cls="buy" if visual["signal"]=="BUY" else ("sell" if visual["signal"]=="SELL" else "wait")
            st.markdown(f'<div class="signal"><div class="{cls}">{visual["signal"]}</div><div>{visual["direction"]}</div><div class="muted">قراءة بصرية تقريبية وليست توقعًا مضمونًا</div></div>',unsafe_allow_html=True)
            v1,v2,v3=st.columns(3)
            v1.metric("مساحات خضراء",f'{visual["green_share"]:.1f}%')
            v2.metric("مساحات حمراء",f'{100-visual["green_share"]:.1f}%')
            v3.metric("أشكال لونية مرصودة",visual["detected_shapes"])
            st.caption(visual["message"])
        else:
            st.warning(visual["message"])
    except Exception as e:
        st.error(f"تعذر تحليل الصورة: {e}")
else:
    st.caption("لم يتم التقاط أو اختيار صورة بعد. يمكنك استخدام تحليل CSV أدناه بشكل مستقل.")

st.markdown("### 1) إدخال بيانات OHLC للاختبار والمؤشرات")
file=st.file_uploader("ارفع CSV يحتوي على OHLC",type=["csv"],help="الأعمدة: open, high, low, close. عمود time اختياري.")
if data_mode=="بيانات تجريبية":
    raw=make_demo()
    st.info("بيانات تجريبية مولّدة لا تمثل أسعار السوق.")
elif file is not None:
    try: raw=load_ohlc(file)
    except Exception as e: st.error(str(e)); st.stop()
else:
    st.warning("ارفع ملف CSV للبدء، أو اختر البيانات التجريبية من القائمة الجانبية.")
    st.stop()

data=add_indicators(candle_patterns(add_indicators(raw)))
if len(data)<80: st.error("البيانات غير كافية."); st.stop()

# ---------- Main analysis ----------
signal,score,strength,reasons=analyze_row(data)
last=data.iloc[-1]
st.markdown("### 2) قراءة الاتجاه الحالية")
a,b,c,d=st.columns(4)
a.metric("آخر إغلاق",f"{last.close:.5f}")
b.metric("RSI 14",f"{last.rsi:.1f}")
c.metric("ATR 14",f"{last.atr:.5f}")
d.metric("قوة توافق القواعد",f"{strength}/100")
sig_cls="buy" if signal=="BUY" else ("sell" if signal=="SELL" else "wait")
st.markdown(f'<div class="signal"><div class="{sig_cls}">{signal}</div><div>Score {score:+d} • Rule confluence {strength}/100</div><div class="muted">{market} | {base_tf} | تحليل آخر صف في الملف</div></div>',unsafe_allow_html=True)
st.caption("هذا تقييم توافق قواعد فنية وليس احتمالًا إحصائيًا لنجاح الصفقة.")

# ---------- Multi timeframe ----------
st.markdown("### 3) تأكيد الاتجاه عبر أطر زمنية")
tf_map={"M1":"5min","M5":"15min","M15":"1h","M30":"2h","H1":"4h","H4":"1D","D1":"1W"}
higher=tf_map[base_tf]
mtf=resample_tf(raw,higher)
m1,m2=st.columns(2)
with m1:
    st.metric("الاتجاه الأساسي",signal)
with m2:
    if mtf is not None:
        ms,msc,mstrength,mreasons=analyze_row(mtf)
        st.metric(f"تأكيد الفريم الأعلى ({higher})",ms)
    else:
        ms="غير متاح"
        st.metric("تأكيد الفريم الأعلى","غير متاح")
if mtf is not None:
    if signal==ms and signal!="WAIT": st.success("الفريم الأعلى يؤيد الاتجاه الأساسي.")
    elif signal=="WAIT" or ms=="WAIT": st.warning("التأكيد غير حاسم؛ الإشارة الأفضل هي الانتظار.")
    else: st.warning("يوجد تعارض بين الفريمين؛ خفّض الثقة ولا تتعامل مع الإشارة كاتجاه مؤكد.")
else:
    st.info("لا يمكن حساب فريم أعلى: تأكد من وجود عمود time صالح وعدد شموع كافٍ.")

# ---------- Chart ----------
st.markdown("### 4) الشارت والمؤشرات")
st.plotly_chart(build_chart(data),use_container_width=True,config={"displaylogo":False,"scrollZoom":True})
recent=data.tail(60)
support=float(recent.low.min()); resistance=float(recent.high.max())
q1,q2,q3=st.columns(3)
q1.metric("دعم تقريبي • 60 شمعة",f"{support:.5f}")
q2.metric("مقاومة تقريبية • 60 شمعة",f"{resistance:.5f}")
q3.metric("التذبذب السنوي المكافئ",f"{last.volatility:.2f}%" if pd.notna(last.volatility) else "—")

# ---------- Explanation and patterns ----------
st.markdown("### 5) أسباب الإشارة ونماذج الشموع")
for kind,reason in reasons:
    if kind=="إيجابي": st.markdown(f"- 🟢 {reason}")
    elif kind=="سلبي": st.markdown(f"- 🔴 {reason}")
    elif kind=="تحذير": st.markdown(f"- 🟠 {reason}")
    else: st.markdown(f"- ⚪ {reason}")
patterns=last.patterns if isinstance(last.patterns,list) else []
st.write("**النماذج المكتشفة في آخر شمعة:** " + ("، ".join(patterns) if patterns else "لم يُكتشف نموذج واضح"))
with st.expander("آخر 25 شمعة وقراءات المؤشرات"):
    st.dataframe(data[["time","open","high","low","close","ema9","ema21","ema50","ema200","rsi","macd","macd_signal","atr","patterns"]].tail(25),use_container_width=True,hide_index=True)

# ---------- Walk-forward backtest ----------
st.markdown("### 6) اختبار تاريخي متتابع (Walk-forward)")
st.caption("كل إشارة تُحسب من بيانات الشموع المتاحة حتى تلك اللحظة فقط. الدخول افتراضي عند افتتاح الشمعة التالية والخروج عند إغلاقها. لا يشمل السبريد أو العمولة أو الانزلاق.")
threshold=st.slider("أقل قوة Score لإدراج الإشارة",2,6,4)
def run_backtest(d, threshold):
    rows=[]
    # Recompute each prefix to ensure no future rows leak into signal calculation.
    for i in range(205,len(d)-1):
        prefix=d.iloc[:i+1]
        s,sc,stg,why=analyze_row(prefix)
        if abs(sc)<threshold or s=="WAIT": continue
        entry=float(d.open.iloc[i+1]); exitp=float(d.close.iloc[i+1])
        if entry<=0: continue
        ret=(exitp-entry)/entry*100
        if s=="SELL": ret=-ret
        rows.append({"وقت":d.time.iloc[i+1],"الاتجاه":s,"الدخول":entry,"الإغلاق":exitp,"العائد %":ret})
    return pd.DataFrame(rows)
bt=run_backtest(data,threshold)
if len(bt):
    win=(bt["العائد %"]>0)
    wins=int(win.sum()); losses=int((~win).sum())
    winrate=wins/len(bt)*100
    gross=(np.prod(1+bt["العائد %"]/100)-1)*100
    avg=bt["العائد %"].mean()
    z1,z2,z3,z4=st.columns(4)
    z1.metric("عدد الصفقات",len(bt))
    z2.metric("صفقات موجبة",f"{winrate:.1f}%")
    z3.metric("متوسط العائد/صفقة",f"{avg:.3f}%")
    z4.metric("العائد التراكمي الخام",f"{gross:.2f}%")
    st.dataframe(bt.tail(50),use_container_width=True,hide_index=True)
    st.download_button("تنزيل نتائج الاختبار CSV",bt.to_csv(index=False).encode("utf-8-sig"),"voltage_v3_backtest.csv","text/csv")
else:
    st.info("لا توجد صفقات كافية بعد نقطة بدء الاختبار. استخدم ملفًا أطول أو بيانات أكثر.")

# ---------- History ----------
st.markdown("### 7) سجل التحليلات")
if st.button("حفظ التحليل الحالي",use_container_width=True):
    st.session_state.history.insert(0,{"الوقت":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"السوق":market,"الفريم":base_tf,"الإشارة":signal,"Score":score,"قوة القواعد":strength,"RSI":round(float(last.rsi),1)})
if st.session_state.history:
    hist=pd.DataFrame(st.session_state.history)
    st.dataframe(hist,use_container_width=True,hide_index=True)
    st.download_button("تنزيل سجل التحليلات",hist.to_csv(index=False).encode("utf-8-sig"),"voltage_v3_history.csv","text/csv")
    if st.button("مسح السجل"): st.session_state.history=[]; st.rerun()
else: st.caption("لم يتم حفظ تحليلات بعد.")

# ---------- Sample CSV ----------
sample=make_demo(250)
st.download_button("تحميل CSV تجريبي للتجربة",sample.to_csv(index=False).encode("utf-8-sig"),"sample_ohlc.csv","text/csv",use_container_width=True)

st.markdown("""
<div class="panel">
<b>حدود الإصدار V3</b><br>
لا يجلب أسعارًا مباشرة ولا يتصل بـ Pocket Option أو أي وسيط، ولا ينفذ صفقات. تحليل الصور ليس بديلًا عن OHLC؛ استخدم بيانات شموع CSV دقيقة. إشارات BUY/SELL/WAIT قواعد فنية وليست توقعات مؤكدة. مقياس القوة ليس احتمال نجاح. الاختبار التاريخي لا يثبت أداءً مستقبليًا، ويجب إضافة تكاليف التنفيذ والتحقق على بيانات خارج العينة قبل أي استخدام حقيقي.
</div>
""",unsafe_allow_html=True)
