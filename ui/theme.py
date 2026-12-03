"""Premium dark 'mission control' theme: glassmorphism, animated gradients, smooth transitions."""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

:root{
  --bg:#050816; --surface:rgba(255,255,255,.04); --surface-2:rgba(255,255,255,.07);
  --border:rgba(255,255,255,.09); --text:#E6EDF7; --muted:#8FA0BC;
  --cyan:#22D3EE; --blue:#3B82F6; --violet:#8B5CF6; --green:#34D399; --amber:#F59E0B; --red:#F43F5E;
  --ease:cubic-bezier(.22,1,.36,1);
}
html, body, [class*="css"], .stApp { font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif; }
.stApp{
  background:
    radial-gradient(1100px 600px at 12% -10%, rgba(59,130,246,.18), transparent 60%),
    radial-gradient(900px 500px at 95% 5%, rgba(139,92,246,.16), transparent 60%),
    radial-gradient(800px 500px at 50% 110%, rgba(34,211,238,.10), transparent 60%),
    var(--bg);
  background-attachment: fixed;
}
.stApp::before{ /* subtle grid */
  content:""; position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.5;
  background-image:linear-gradient(rgba(255,255,255,.025) 1px, transparent 1px),
                   linear-gradient(90deg, rgba(255,255,255,.025) 1px, transparent 1px);
  background-size:48px 48px;
  mask-image:radial-gradient(ellipse at 50% 0%, #000 30%, transparent 75%);
}
#MainMenu, footer {visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}
.stDeployButton, [data-testid="stAppDeployButton"]{display:none !important;}
.block-container{padding-top:1.6rem; padding-bottom:4rem; max-width:1440px;}
::-webkit-scrollbar{width:10px;height:10px} ::-webkit-scrollbar-thumb{background:#1c2744;border-radius:8px}
::-webkit-scrollbar-thumb:hover{background:#2a3a63}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg, rgba(11,18,38,.96), rgba(5,8,22,.98));
  border-right:1px solid var(--border);
}
.brand{display:flex;align-items:center;gap:12px;padding:6px 4px 18px}
.brand .logo{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;font-size:22px;
  background:linear-gradient(135deg,var(--cyan),var(--violet));box-shadow:0 8px 30px rgba(34,211,238,.35)}
.brand b{font-size:1.02rem;letter-spacing:.04em;display:block}
.brand span{font-size:.72rem;color:var(--muted);letter-spacing:.14em;text-transform:uppercase}
[data-testid="stSidebar"] div[role="radiogroup"]{gap:6px}
[data-testid="stSidebar"] div[role="radiogroup"] label{
  background:transparent;border:1px solid transparent;border-radius:12px;padding:10px 14px;width:100%;
  transition:all .35s var(--ease);cursor:pointer;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover{
  background:var(--surface-2);border-color:var(--border);transform:translateX(4px);}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){
  background:linear-gradient(90deg,rgba(34,211,238,.16),rgba(139,92,246,.12));
  border-color:rgba(34,211,238,.45);box-shadow:0 0 24px rgba(34,211,238,.12);}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child{display:none;}
[data-testid="stSidebar"] div[role="radiogroup"] label p{font-weight:500;font-size:.95rem;}
.side-card{margin-top:18px;padding:14px;border-radius:14px;background:var(--surface);border:1px solid var(--border);
  font-size:.82rem;color:var(--muted);line-height:1.7}
.side-card b{color:var(--text)}

/* ---------- motion ---------- */
@keyframes fadeUp{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
@keyframes fadeIn{from{opacity:0}to{opacity:1}}
@keyframes grow{from{width:0}to{width:var(--w)}}
@keyframes shimmer{0%{background-position:0% 50%}100%{background-position:200% 50%}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes ping{0%{transform:scale(.6);opacity:.9}100%{transform:scale(2.6);opacity:0}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(244,63,94,.55)}50%{box-shadow:0 0 0 14px rgba(244,63,94,0)}}
@keyframes floaty{0%,100%{transform:translateY(0)}50%{transform:translateY(-6px)}}
.fx{animation:fadeUp .7s var(--ease) both}
.d1{animation-delay:.06s}.d2{animation-delay:.12s}.d3{animation-delay:.18s}.d4{animation-delay:.24s}.d5{animation-delay:.3s}

/* ---------- hero ---------- */
.hero{position:relative;overflow:hidden;border-radius:24px;padding:34px 38px;margin-bottom:22px;
  border:1px solid var(--border);
  background:linear-gradient(135deg,rgba(34,211,238,.08),rgba(139,92,246,.10) 55%,rgba(59,130,246,.06));
  backdrop-filter:blur(14px);}
.hero::after{content:"";position:absolute;inset:0;border-radius:24px;padding:1px;pointer-events:none;
  background:linear-gradient(120deg,rgba(34,211,238,.7),transparent 30%,transparent 70%,rgba(139,92,246,.7));
  background-size:200% 200%;animation:shimmer 6s linear infinite;
  -webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);-webkit-mask-composite:xor;mask-composite:exclude;}
.hero .eyebrow{font-size:.74rem;letter-spacing:.28em;text-transform:uppercase;color:var(--cyan);font-weight:600;
  display:flex;align-items:center;gap:10px}
.dot{width:9px;height:9px;border-radius:50%;background:var(--green);position:relative;display:inline-block}
.dot::after{content:"";position:absolute;inset:0;border-radius:50%;background:var(--green);animation:ping 1.8s infinite}
.hero h1{font-size:2.55rem;line-height:1.1;margin:12px 0 10px;font-weight:800;letter-spacing:-.02em;
  background:linear-gradient(90deg,#fff 20%,#9be7f5 55%,#b9a4ff);-webkit-background-clip:text;background-clip:text;color:transparent;}
.hero p{max-width:640px;color:var(--muted);font-size:1.02rem;line-height:1.6;margin:0 0 16px}
.pills{display:flex;flex-wrap:wrap;gap:8px}
.pill{padding:6px 12px;border-radius:999px;font-size:.76rem;font-weight:500;color:var(--text);
  background:var(--surface-2);border:1px solid var(--border);transition:all .3s var(--ease)}
.pill:hover{transform:translateY(-2px);border-color:rgba(34,211,238,.5)}
.radar{position:absolute;right:46px;top:50%;width:190px;height:190px;margin-top:-95px;border-radius:50%;
  border:1px solid rgba(34,211,238,.35);
  background:radial-gradient(circle,transparent 30%,rgba(34,211,238,.10) 31%,transparent 32%,transparent 58%,rgba(34,211,238,.10) 59%,transparent 60%);
  animation:floaty 5s ease-in-out infinite}
.radar::before{content:"";position:absolute;inset:0;border-radius:50%;
  background:conic-gradient(from 0deg,rgba(34,211,238,.55),transparent 28%);animation:spin 3.2s linear infinite}
.radar i{position:absolute;width:8px;height:8px;border-radius:50%;background:var(--red);box-shadow:0 0 12px var(--red)}
.radar i::after{content:"";position:absolute;inset:0;border-radius:50%;background:var(--red);animation:ping 2.2s infinite}
@media (max-width:900px){.radar{display:none}.hero h1{font-size:1.9rem}}

/* ---------- cards ---------- */
.glass{background:var(--surface);border:1px solid var(--border);border-radius:18px;padding:20px 22px;
  backdrop-filter:blur(10px);transition:transform .45s var(--ease),border-color .3s,box-shadow .45s var(--ease)}
.glass:hover{transform:translateY(-4px);border-color:rgba(34,211,238,.35);box-shadow:0 18px 50px rgba(0,0,0,.35)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin-bottom:22px}
.kpi{position:relative;overflow:hidden}
.kpi .lbl{font-size:.72rem;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:600}
.kpi .val{font-size:1.9rem;font-weight:800;margin:6px 0 2px;letter-spacing:-.02em}
.kpi .sub{font-size:.78rem;color:var(--muted)}
.kpi::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--acc,var(--cyan))}
.kpi .val{color:var(--acc,var(--cyan))}
.sec{margin:26px 0 12px}
.sec h3{margin:0;font-size:1.15rem;font-weight:700;letter-spacing:-.01em}
.sec p{margin:2px 0 0;color:var(--muted);font-size:.86rem}
.sec h3::before{content:"";display:inline-block;width:4px;height:16px;border-radius:3px;margin-right:10px;
  vertical-align:-2px;background:linear-gradient(var(--cyan),var(--violet))}

/* ---------- verdict ---------- */
.verdict{border-radius:18px;padding:20px 22px;border:1px solid var(--border);animation:fadeUp .6s var(--ease) both}
.verdict.drone{background:linear-gradient(135deg,rgba(244,63,94,.18),rgba(245,158,11,.08));border-color:rgba(244,63,94,.5);animation:fadeUp .6s var(--ease) both,pulse 2.2s infinite}
.verdict.bird{background:linear-gradient(135deg,rgba(52,211,153,.16),rgba(34,211,238,.07));border-color:rgba(52,211,153,.45)}
.verdict.uncertain{background:linear-gradient(135deg,rgba(245,158,11,.16),rgba(250,204,21,.06));border-color:rgba(245,158,11,.5)}
.verdict.uncertain .tag{color:var(--amber)}
.verdict .tag{font-size:.72rem;letter-spacing:.2em;font-weight:700;text-transform:uppercase}
.verdict.drone .tag{color:var(--red)} .verdict.bird .tag{color:var(--green)}
.verdict .big{font-size:2.1rem;font-weight:800;letter-spacing:-.02em;margin:4px 0 2px}
.verdict .msg{color:var(--muted);font-size:.88rem}
.cbar{height:10px;border-radius:999px;background:rgba(255,255,255,.08);overflow:hidden;margin:6px 0 14px}
.cbar > div{height:100%;border-radius:999px;width:var(--w);animation:grow 1.1s var(--ease) both;
  background:linear-gradient(90deg,var(--c1),var(--c2));box-shadow:0 0 16px var(--c2)}
.row{display:flex;justify-content:space-between;font-size:.84rem;color:var(--muted)}
.row b{color:var(--text);font-family:'JetBrains Mono',monospace;font-weight:600}
.badge{display:inline-block;padding:4px 11px;border-radius:999px;font-size:.72rem;font-weight:600;letter-spacing:.04em}
.badge.green{background:rgba(52,211,153,.14);color:var(--green);border:1px solid rgba(52,211,153,.35)}
.badge.red{background:rgba(244,63,94,.14);color:var(--red);border:1px solid rgba(244,63,94,.35)}
.badge.cyan{background:rgba(34,211,238,.12);color:var(--cyan);border:1px solid rgba(34,211,238,.35)}
.badge.amber{background:rgba(245,158,11,.12);color:var(--amber);border:1px solid rgba(245,158,11,.35)}

/* ---------- empty state / steps / use cases ---------- */
.empty{text-align:center;padding:46px 28px}
.empty .ico{font-size:2.6rem;animation:floaty 4s ease-in-out infinite}
.empty h3{margin:8px 0 6px}.empty p{color:var(--muted);max-width:560px;margin:0 auto 16px}
code, .mono{font-family:'JetBrains Mono',monospace}
.codebox{display:block;text-align:left;max-width:620px;margin:8px auto;padding:10px 14px;border-radius:10px;
  background:#0a1124;border:1px solid var(--border);color:#9be7f5;font-size:.84rem}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}
.uc .ico{font-size:1.7rem;margin-bottom:6px}.uc h4{margin:0 0 4px;font-size:1.02rem}.uc p{margin:0;color:var(--muted);font-size:.88rem;line-height:1.55}
.step{display:flex;gap:14px;align-items:flex-start;padding:14px 0;border-bottom:1px dashed var(--border)}
.step .n{flex:0 0 34px;height:34px;border-radius:10px;display:grid;place-items:center;font-weight:700;color:#06101f;
  background:linear-gradient(135deg,var(--cyan),var(--violet))}
.step h5{margin:0;font-size:.98rem}.step p{margin:2px 0 0;color:var(--muted);font-size:.86rem}
.chip{display:inline-block;margin:3px 4px 3px 0;padding:5px 11px;border-radius:8px;font-size:.78rem;
  background:rgba(139,92,246,.12);border:1px solid rgba(139,92,246,.3);color:#cdbbff}
.winner{display:flex;align-items:center;gap:16px;padding:18px 22px;border-radius:18px;margin-bottom:18px;
  background:linear-gradient(120deg,rgba(245,158,11,.14),rgba(34,211,238,.08));border:1px solid rgba(245,158,11,.4)}
.winner .trophy{font-size:2rem;animation:floaty 3s ease-in-out infinite}

/* ---------- streamlit widgets ---------- */
.stButton>button, .stDownloadButton>button{
  border-radius:12px;border:1px solid rgba(34,211,238,.4);color:var(--text);font-weight:600;
  background:linear-gradient(135deg,rgba(34,211,238,.18),rgba(139,92,246,.18));
  transition:all .35s var(--ease)}
.stButton>button:hover, .stDownloadButton>button:hover{
  transform:translateY(-2px);border-color:var(--cyan);box-shadow:0 10px 30px rgba(34,211,238,.25);color:#fff}
[data-testid="stFileUploader"] section{
  border:1.5px dashed rgba(34,211,238,.45);border-radius:16px;background:rgba(34,211,238,.04);
  transition:all .35s var(--ease)}
[data-testid="stFileUploader"] section:hover{background:rgba(34,211,238,.09);box-shadow:0 0 34px rgba(34,211,238,.18)}
.stTabs [data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--border)}
.stTabs [data-baseweb="tab"]{border-radius:10px 10px 0 0;padding:8px 16px;transition:all .3s var(--ease)}
.stTabs [data-baseweb="tab"]:hover{background:var(--surface-2)}
.stTabs [aria-selected="true"]{color:var(--cyan)!important}
[data-testid="stImage"] img{border-radius:14px;border:1px solid var(--border);transition:transform .5s var(--ease)}
[data-testid="stImage"] img:hover{transform:scale(1.015)}
[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden;border:1px solid var(--border)}
[data-testid="stPlotlyChart"]{animation:fadeIn .9s var(--ease) both}
div[data-baseweb="select"]>div{border-radius:12px;background:var(--surface)}
[data-testid="stExpander"]{border-radius:14px;border:1px solid var(--border);background:var(--surface)}
hr{border-color:var(--border)!important}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)