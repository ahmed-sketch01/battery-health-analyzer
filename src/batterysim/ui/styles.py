"""CSS matching the provided Voltwise screen designs (light, airy, blue accent, rounded cards)."""

CSS = """
<style>
:root{--bw-blue:#1d4ed8;--bw-blue2:#2563eb;--bw-ink:#0f1b3d;--bw-muted:#5b6b88;--bw-line:#e3e9f4;
      --bw-bg:#f5f8fd;--bw-card:#ffffff;--bw-green:#22a06b;--bw-green-bg:#e6f6ee;--bw-amber:#b7791f;
      --bw-amber-bg:#fdf3e1;--bw-red:#c2410c;--bw-red-bg:#fdecea;--bw-soft:#eef3fc;}
.stApp{background:var(--bw-bg);}
[data-testid="stSidebar"]{background:#ffffff;border-right:1px solid var(--bw-line);}
[data-testid="stSidebar"] .stButton>button{width:100%;justify-content:flex-start;border:none;
      background:transparent;color:var(--bw-ink);font-weight:500;padding:.55rem .9rem;border-radius:10px;}
[data-testid="stSidebar"] .stButton>button:hover{background:var(--bw-soft);color:var(--bw-blue);}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{background:#e8effd;color:var(--bw-blue);font-weight:600;}
.block-container{padding-top:2rem;max-width:1180px;}
h1,h2,h3{color:var(--bw-ink);letter-spacing:-.01em;}
.bw-brand{display:flex;align-items:center;gap:.5rem;font-weight:700;font-size:1.35rem;color:var(--bw-ink);
      margin:.2rem 0 1.4rem .4rem;}
.bw-brand svg{width:26px;height:26px}
.bw-hero{border-radius:22px;padding:3.2rem 3rem 2.4rem 3rem;
      background:linear-gradient(180deg,#e7eef9 0%,#f3f6fb 45%,#dfe7f3 100%);position:relative;overflow:hidden;}
.bw-hero h1{font-size:3.4rem;line-height:1.05;margin:0 0 .9rem 0;font-weight:800;}
.bw-hero p{font-size:1.15rem;color:#33415c;max-width:520px;}
.bw-hero .bw-road{position:absolute;right:-40px;bottom:-30px;width:420px;opacity:.55}
.bw-card{background:var(--bw-card);border:1px solid var(--bw-line);border-radius:16px;padding:1.1rem 1.25rem;
      box-shadow:0 1px 2px rgba(16,24,40,.04);height:100%;}
.bw-card h4{margin:0 0 .35rem 0;font-size:1rem;color:var(--bw-ink);}
.bw-muted{color:var(--bw-muted);font-size:.9rem;}
.bw-metric-label{color:var(--bw-muted);font-size:.85rem;margin-bottom:.2rem;display:flex;gap:.45rem;align-items:center}
.bw-metric-value{color:var(--bw-ink);font-size:1.25rem;font-weight:650;}
.bw-metric-sub{color:var(--bw-muted);font-size:.85rem;}
.bw-badge{display:inline-flex;align-items:center;gap:.4rem;border-radius:999px;padding:.22rem .7rem;font-size:.8rem;
      font-weight:600;}
.bw-badge.green{background:var(--bw-green-bg);color:#17734c}
.bw-badge.amber{background:var(--bw-amber-bg);color:#8a5a12}
.bw-badge.red{background:var(--bw-red-bg);color:var(--bw-red)}
.bw-badge.blue{background:#e8effd;color:var(--bw-blue)}
.bw-badge .dot{width:8px;height:8px;border-radius:50%;background:currentColor;display:inline-block}
.bw-life{background:linear-gradient(90deg,#e8f0fd,#eef4fe);border:1px solid #d6e3fb;border-radius:16px;
      padding:1.3rem 1.6rem;display:flex;gap:1.4rem;align-items:center}
.bw-life .big{font-size:2.1rem;font-weight:750;color:var(--bw-ink);line-height:1.1}
.bw-stepper{display:flex;justify-content:space-between;align-items:flex-start;margin:0 auto 1.4rem auto;max-width:760px;position:relative}
.bw-stepper:before{content:"";position:absolute;top:15px;left:8%;right:8%;height:2px;background:var(--bw-line);z-index:0}
.bw-step{display:flex;flex-direction:column;align-items:center;gap:.3rem;z-index:1;width:33%;font-size:.85rem;color:var(--bw-muted)}
.bw-step .c{width:30px;height:30px;border-radius:50%;border:2px solid #c9d3e6;background:#fff;display:flex;
      align-items:center;justify-content:center;font-weight:600;color:var(--bw-muted)}
.bw-step.active .c,.bw-step.done .c{background:var(--bw-blue);border-color:var(--bw-blue);color:#fff}
.bw-step.active{color:var(--bw-blue);font-weight:600}
.bw-upload{background:var(--bw-soft);border-radius:14px;padding:.9rem 1.1rem;border:1px solid #dbe6fa}
.bw-tour{background:#0f1b3d;color:#fff;border-radius:16px;padding:1rem 1.25rem;margin-bottom:1.1rem;
      box-shadow:0 8px 24px rgba(15,27,61,.18)}
.bw-tour b{color:#9cc2ff}
.bw-tour .prog{font-size:.8rem;color:#b9c6e4}
.bw-prov{font-size:.72rem;border-radius:6px;padding:.08rem .4rem;margin-right:.35rem;font-weight:600}
.bw-prov.measured{background:#e6f6ee;color:#17734c}.bw-prov.model{background:#e8effd;color:#1d4ed8}
.bw-prov.synthetic{background:#fdf3e1;color:#8a5a12}.bw-prov.reference{background:#f1ecfd;color:#5b3cc4}
.bw-tagline{position:fixed;bottom:18px;font-size:.8rem;color:#3b5fb8}
div[data-testid="stExpander"]{background:#fff;border-radius:14px;border:1px solid var(--bw-line)}
.stButton>button[kind="primary"]{background:var(--bw-blue);border-color:var(--bw-blue);border-radius:10px}
.stButton>button{border-radius:10px}
</style>
"""

BOLT_SVG = (
    '<svg viewBox="0 0 24 24" fill="none"><path d="M13.5 2 4 13.5h6.5L9.5 22 20 9.5h-6.6L13.5 2Z" '
    'fill="#2563eb" stroke="#1d4ed8" stroke-width="1" stroke-linejoin="round"/></svg>'
)
