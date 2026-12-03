"""Modern, clean visual style (light, lots of white space, one blue accent, soft cards)."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{
  --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --bg:#f8fafc; --card:#ffffff; --soft:#f1f5f9;
  --blue:#2563eb; --blue-d:#1d4ed8; --blue-s:#eff6ff;
  --green:#16a34a; --green-s:#f0fdf4; --amber:#d97706; --amber-s:#fffbeb; --red:#dc2626; --red-s:#fef2f2;
  --violet:#7c3aed; --violet-s:#f5f3ff; --radius:18px;
}
html, body, [class*="css"], .stApp, button, input, select, textarea{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp{background:var(--bg);}
header[data-testid="stHeader"]{background:transparent;height:0}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer{display:none !important;}
.block-container{padding-top:2.2rem;padding-bottom:3rem;max-width:1120px;}
h1,h2,h3,h4{color:var(--ink);letter-spacing:-.02em;font-weight:700;}
p, li{color:#334155}

/* sidebar */
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line);}
[data-testid="stSidebar"] .block-container{padding-top:1.4rem}
[data-testid="stSidebar"] .stButton>button{width:100%;justify-content:flex-start;border:none;background:transparent;
  color:#334155;font-weight:500;padding:.6rem .85rem;border-radius:12px;box-shadow:none}
[data-testid="stSidebar"] .stButton>button>div{justify-content:flex-start !important;width:100%}
[data-testid="stSidebar"] .stButton>button p{text-align:left}
[data-testid="stSidebar"] .stButton>button:hover{background:var(--soft);color:var(--ink)}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{background:var(--blue-s);color:var(--blue-d);font-weight:600}
.brand{display:flex;align-items:center;gap:.6rem;margin:.2rem 0 1.6rem .3rem}
.brand .logo{width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,#3b82f6,#1d4ed8);
  display:flex;align-items:center;justify-content:center;box-shadow:0 6px 16px rgba(37,99,235,.3)}
.brand .name{font-weight:800;font-size:1.2rem;color:var(--ink);line-height:1}
.brand .sub{font-size:.75rem;color:var(--muted);margin-top:.2rem}
.side-foot{font-size:.78rem;color:var(--muted);padding:.8rem;border-radius:12px;background:var(--soft);margin-top:1.5rem}

/* buttons */
.stButton>button, .stDownloadButton>button{border-radius:12px;font-weight:600;padding:.55rem 1.1rem;border:1px solid var(--line);
  transition:all .15s ease}
.stButton>button[kind="primary"]{background:var(--blue);border-color:var(--blue);box-shadow:0 4px 14px rgba(37,99,235,.25)}
.stButton>button[kind="primary"]:hover{background:var(--blue-d);border-color:var(--blue-d)}

/* cards & containers */
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:var(--radius) !important;border-color:var(--line) !important;
  background:var(--card);box-shadow:0 1px 3px rgba(15,23,42,.04)}
div[data-testid="stExpander"]{background:#fff;border-radius:14px;border:1px solid var(--line)}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);padding:1.1rem 1.25rem;height:100%;
  box-shadow:0 1px 3px rgba(15,23,42,.04)}
.kpi-label{color:var(--muted);font-size:.82rem;font-weight:500;display:flex;gap:.4rem;align-items:center}
.kpi-value{color:var(--ink);font-size:1.45rem;font-weight:700;margin-top:.25rem;letter-spacing:-.02em}
.kpi-sub{color:var(--muted);font-size:.8rem;margin-top:.1rem}
.muted{color:var(--muted);font-size:.92rem}
.eyebrow{color:var(--blue);font-weight:600;font-size:.8rem;text-transform:uppercase;letter-spacing:.08em}

/* hero */
.hero{border-radius:28px;padding:3.4rem 3rem;position:relative;overflow:hidden;
  background:radial-gradient(1200px 400px at 85% -10%,#dbeafe 0%,transparent 60%),
             radial-gradient(600px 300px at 0% 120%,#e0f2fe 0%,transparent 60%),#ffffff;
  border:1px solid var(--line)}
.hero h1{font-size:3.1rem;line-height:1.05;margin:.6rem 0 1rem 0;font-weight:800}
.hero h1 span{background:linear-gradient(90deg,#2563eb,#0ea5e9);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{font-size:1.1rem;color:#475569;max-width:560px;margin:0}
.hero .battery{position:absolute;right:48px;top:50%;transform:translateY(-50%);opacity:.95}
.choice{display:flex;gap:1rem;align-items:flex-start}
.choice .ic{width:46px;height:46px;border-radius:14px;background:var(--blue-s);display:flex;align-items:center;justify-content:center;flex:none}
.choice h4{margin:0 0 .25rem 0;font-size:1.05rem}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin-top:.4rem}
.step-mini{display:flex;gap:.75rem;align-items:flex-start}
.step-mini .n{width:28px;height:28px;border-radius:50%;background:var(--blue-s);color:var(--blue-d);font-weight:700;
  display:flex;align-items:center;justify-content:center;flex:none;font-size:.85rem}
.step-mini b{color:var(--ink);font-size:.95rem}

/* chips */
.chip{display:inline-flex;align-items:center;gap:.4rem;border-radius:999px;padding:.25rem .7rem;font-size:.78rem;font-weight:600;white-space:nowrap}
.chip .dot{width:7px;height:7px;border-radius:50%;background:currentColor}
.chip.green{background:var(--green-s);color:#15803d}.chip.amber{background:var(--amber-s);color:#b45309}
.chip.red{background:var(--red-s);color:#b91c1c}.chip.blue{background:var(--blue-s);color:var(--blue-d)}
.chip.violet{background:var(--violet-s);color:#6d28d9}.chip.grey{background:var(--soft);color:#475569}

/* stepper */
.stepper{display:flex;align-items:center;gap:.6rem;margin:0 0 1.6rem 0}
.stepper .s{display:flex;align-items:center;gap:.5rem;color:var(--muted);font-size:.88rem;font-weight:500}
.stepper .s .c{width:28px;height:28px;border-radius:50%;border:2px solid var(--line);background:#fff;display:flex;
  align-items:center;justify-content:center;font-weight:700;font-size:.8rem}
.stepper .s.on{color:var(--ink);font-weight:600}.stepper .s.on .c{background:var(--blue);border-color:var(--blue);color:#fff}
.stepper .s.done .c{background:var(--blue-s);border-color:var(--blue-s);color:var(--blue-d)}
.stepper .bar{flex:1;height:2px;background:var(--line);border-radius:2px;max-width:90px}

/* result summary */
.summary{display:flex;gap:1.6rem;align-items:center}
.summary h2{margin:.35rem 0 .4rem 0;font-size:1.55rem}
.life{border-radius:var(--radius);padding:1.4rem 1.6rem;background:linear-gradient(135deg,#eff6ff,#f0f9ff);border:1px solid #dbeafe;
  display:flex;gap:1.2rem;align-items:center}
.life .big{font-size:2rem;font-weight:800;color:var(--ink);letter-spacing:-.02em;line-height:1.1}
.finding{display:flex;gap:.6rem;align-items:flex-start;padding:.55rem 0;border-bottom:1px solid var(--soft);font-size:.9rem;color:#334155}
.finding:last-child{border-bottom:none}

/* tour */
.tour{background:linear-gradient(135deg,#1e3a8a,#2563eb);color:#fff;border-radius:var(--radius);padding:1.1rem 1.3rem;
  margin-bottom:.8rem;box-shadow:0 10px 30px rgba(37,99,235,.25)}
.tour .t{font-weight:700;font-size:1.05rem;margin:.15rem 0 .3rem 0}.tour b{color:#bfdbfe}
.tour .p{font-size:.75rem;color:#bfdbfe;text-transform:uppercase;letter-spacing:.06em}

/* tabs */
.stTabs [data-baseweb="tab-list"]{gap:.3rem;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{padding:.6rem .9rem;font-weight:600;color:var(--muted)}
.stTabs [aria-selected="true"]{color:var(--blue-d) !important}
@media (max-width: 900px){.hero{padding:2.2rem 1.5rem}.hero h1{font-size:2.3rem}.hero .battery{display:none}
  .steps{grid-template-columns:1fr}}
</style>
"""

BOLT_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M13.5 2 4 13.5h6.5L9.5 22 20 9.5h-6.6L13.5 2Z"'
    ' fill="#fff"/></svg>'
)
