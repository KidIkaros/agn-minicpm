"""
Generate pattern vector visualization: PCA + t-SNE 2D projections + cosine similarity heatmaps
for repulsion=0.0, 0.1, 0.3, 1.0.

Usage:
  python visualize_patterns.py

Output:
  /tmp/pattern_visualization.html — open in browser
"""
import sys
from pathlib import Path

import torch
import json
import numpy as np
from . import load_agn
from .glial_layer import AGNWrapper

torch.manual_seed(42)
np.random.seed(42)

VIEWPORT_DIM = 1024
INJECT_LAYERS = [0, 6, 12, 18, 23]
NUM_PATTERNS = 4
HEBBIAN_LR = 0.01
ADAPT_STEPS = 600
MAX_SEQ_LEN = 192
OUTPUT_HTML = "/tmp/pattern_visualization.html"


# ── numpy t-SNE implementation ──────────────────────────────────────

def _compute_perplexity(D, perplexity=30):
    """Compute P matrix from pairwise distances using binary search for each sigma."""
    n = D.shape[0]
    P = np.zeros((n, n))
    for i in range(n):
        # Binary search for sigma_i that gives target perplexity
        di = np.delete(D[i], i)  # exclude self
        lo, hi = 1e-10, 1e10
        for _ in range(50):
            sigma = (lo + hi) / 2
            p = np.exp(-di / (2 * sigma * sigma + 1e-10))
            p = p / (p.sum() + 1e-10)
            ent = -np.sum(p * np.log(p + 1e-10))
            perp = 2 ** ent
            if abs(perp - perplexity) < 1e-5:
                break
            if perp < perplexity:
                lo = sigma
            else:
                hi = sigma
        p_full = np.exp(-D[i] / (2 * sigma * sigma + 1e-10))
        p_full[i] = 0
        p_full = p_full / (p_full.sum() + 1e-10)
        P[i] = p_full
    # Symmetrize
    P = (P + P.T) / (2 * n)
    P = np.clip(P, 1e-12, 1.0)
    return P


def compute_tsne(vectors, perplexity=30, n_iter=1000, lr=200, early_exag=12):
    """Compute t-SNE 2D embedding using pure numpy.
    
    Args:
        vectors: [n, dim] array
        perplexity: t-SNE perplexity parameter
        n_iter: number of optimization iterations
        lr: learning rate
        early_exag: early exaggeration factor (applied first 250 iterations)
    
    Returns:
        [n, 2] embedding
    """
    n = vectors.shape[0]
    
    # Pairwise Euclidean distances
    sum_sq = np.sum(vectors ** 2, axis=1)
    D = sum_sq[:, None] + sum_sq[None, :] - 2 * vectors @ vectors.T
    D = np.clip(D, 0, None)  # numerical stability
    D = np.sqrt(D + 1e-10)
    
    # High-D affinities
    P = _compute_perplexity(D, perplexity)
    
    # Initialize low-D embedding randomly (small)
    Y = np.random.randn(n, 2) * 1e-4
    
    # Optimization with momentum
    velocity = np.zeros_like(Y)
    alpha = 0.5  # initial momentum
    
    for iteration in range(n_iter):
        # Low-D affinities (Student-t)
        sum_sq_y = np.sum(Y ** 2, axis=1)
        D_y = sum_sq_y[:, None] + sum_sq_y[None, :] - 2 * Y @ Y.T
        D_y = np.clip(D_y, 0, None)
        
        Q = 1 / (1 + D_y)
        np.fill_diagonal(Q, 0)
        Z = Q.sum()
        Q = Q / (Z + 1e-10)
        Q = np.clip(Q, 1e-12, 1.0)
        
        # Early exaggeration
        P_curr = P * early_exag if iteration < 250 else P
        
        # Gradient
        PQ_diff = P_curr - Q  # [n, n]
        # dC/dy_i = 4 * sum_j (p_ij - q_ij) * (y_i - y_j) * (1 + ||y_i-y_j||^2)^(-1)
        # But Q already includes the (1 + ||y_i-y_j||^2)^(-1) factor:
        # Actually, the standard gradient is:
        # dC/dy_i = 4 * sum_j (p_ij - q_ij) * (y_i - y_j) * (1 + ||y_i-y_j||^2)^(-1)
        inv = 1 / (1 + D_y + 1e-10)  # [n, n]
        grad = np.zeros_like(Y)
        for i in range(n):
            diff = Y[i:i+1] - Y  # [n, 2]
            weighted = (PQ_diff[i] * inv[i])[:, None] * diff  # [n, 2]
            grad[i] = 4 * weighted.sum(axis=0)
        
        # Update with momentum
        if iteration > 20:
            alpha = 0.8
        velocity = alpha * velocity - lr * grad
        Y = Y + velocity
        
        # Center
        Y = Y - Y.mean(axis=0)
    
    return Y


# ── Pattern loading ─────────────────────────────────────────────────

def load_or_adapt_patterns(label, checkpoint_path=None, repulsion_strength=None):
    """Load or adapt pattern vectors for a given repulsion strength."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import gc

    print(f"  [{label}] ", end="", flush=True)
    
    if checkpoint_path and Path(checkpoint_path).exists():
        model = AutoModelForCausalLM.from_pretrained(
            "openbmb/MiniCPM5-1B", trust_remote_code=True,
            low_cpu_mem_usage=True, device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        agn = load_agn(checkpoint_path, model, viewport_dim=VIEWPORT_DIM)
        agn._sync_agn_device()
        print(f"loaded checkpoint", end="", flush=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            "openbmb/MiniCPM5-1B", trust_remote_code=True,
            low_cpu_mem_usage=True, device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM5-1B", trust_remote_code=True)
        
        agn = AGNWrapper(model, num_patterns=NUM_PATTERNS,
                         inject_at_layers=INJECT_LAYERS,
                         viewport_dim=VIEWPORT_DIM)
        agn._sync_agn_device()
        
        ds = torch.load("/tmp/cross_arch_dataset.pt", map_location='cpu')
        cats = ds['metadata']['categories']
        prompts_per_cat = len(ds['prompts']) // len(cats)
        train_indices = []
        for cat_idx in range(len(cats)):
            start = cat_idx * prompts_per_cat
            end = start + prompts_per_cat
            train_indices.extend(range(start, end - 1))
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"adapting {ADAPT_STEPS} steps (repul={repulsion_strength})...", end="", flush=True)
        
        for step in range(ADAPT_STEPS):
            idx = train_indices[step % len(train_indices)]
            is_good = (step % 2) == 0
            key = 'qwen' if is_good else 'mini_cpm'
            text = ds['model_data'][key]['text'][idx]
            input_ids = tok(text, return_tensors="pt", truncation=True,
                           max_length=MAX_SEQ_LEN).input_ids.to(device)
            agn.hebbian_adapt_step(input_ids, lr=HEBBIAN_LR,
                                   repulsion_strength=repulsion_strength)
        
        del ds
        del tok
        print("done", end="", flush=True)
    
    # Extract pattern vectors
    result = {}
    for li, layer_idx in enumerate(INJECT_LAYERS):
        pv = agn.agn.glial_layers[li].pattern_detector.pattern_vectors
        pv_np = pv.detach().cpu().to(torch.float32).numpy().astype(np.float64)
        
        pv_norm = pv_np / (np.linalg.norm(pv_np, axis=-1, keepdims=True) + 1e-10)
        sim_matrix = pv_norm @ pv_norm.T
        off_diag = sim_matrix[~np.eye(NUM_PATTERNS, dtype=bool)]
        mean_sim = off_diag.mean()
        
        result[f"L{layer_idx}"] = {
            'vectors': pv_np,
            'self_sim': float(mean_sim),
            'sim_matrix': sim_matrix.tolist(),
        }
    
    agn_cpu = agn.cpu()
    del agn
    del agn_cpu
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    print(f"  ✓")
    return result


def compute_embedding(vectors_dict, method='pca'):
    """Compute 2D embedding (PCA or t-SNE) for all pattern vectors."""
    all_vectors = []
    labels = []
    
    for condition_name, layers in vectors_dict.items():
        for layer_key, layer_data in layers.items():
            for p_idx in range(NUM_PATTERNS):
                all_vectors.append(layer_data['vectors'][p_idx])
                labels.append(f"{condition_name}_{layer_key}_p{p_idx}")
    
    all_vectors = np.array(all_vectors)
    
    if method == 'pca':
        mean = all_vectors.mean(axis=0)
        centered = all_vectors - mean
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        proj_2d = centered @ Vt[:2].T
        var_explained = (S[:2]**2 / (S**2).sum()) * 100
    else:  # t-SNE
        proj_2d = compute_tsne(all_vectors, perplexity=30, n_iter=1000)
        var_explained = [float('nan'), float('nan')]
    
    points = []
    for i, (coords, label) in enumerate(zip(proj_2d, labels)):
        parts = label.split('_')
        if parts[0] == 'repul':
            condition = f"repul={parts[1]}"
            layer_key = parts[2]
            pattern_idx = int(parts[3][1:])
        else:
            condition = "repul=0.0"
            layer_key = parts[1]
            pattern_idx = int(parts[2][1:])
        
        points.append({
            'x': float(coords[0]),
            'y': float(coords[1]),
            'condition': condition,
            'layer': layer_key,
            'pattern': pattern_idx,
        })
    
    return {
        'points': points,
        'var_explained': [float(v) for v in var_explained],
        'n_vectors': len(all_vectors),
        'method': method,
    }


def build_html(data):
    """Generate HTML visualization with PCA/t-SNE toggle."""
    
    conditions = ['repul=0.0', 'repul=0.1', 'repul=0.3', 'repul=1.0']
    layers = ['L0', 'L6', 'L12', 'L18', 'L23']
    
    colors = {
        'repul=0.0': '#ef4444',
        'repul=0.1': '#f59e0b',
        'repul=0.3': '#10b981',
        'repul=1.0': '#6366f1',
    }
    
    stats_html = ""
    for cond in conditions:
        sims = [data['similarities'][cond][l]['mean'] for l in layers]
        mean_sim = sum(sims) / len(sims)
        color = colors[cond]
        verdict = ("Collapsed" if mean_sim > 0.1 else 
                   "Over-repelled" if mean_sim < -0.05 else 
                   "Near-orthogonal" if abs(mean_sim) < 0.01 else
                   "Slight drift")
        stats_html += f"""
        <div class="stat-card" style="border-left: 3px solid {color};">
            <div class="stat-label">{cond}</div>
            <div class="stat-value" style="color: {color};">{mean_sim:.4f}</div>
            <div class="stat-verdict">{verdict}</div>
        </div>
        """
    
    pca_json = json.dumps(data['pca'])
    tsne_json = json.dumps(data['tsne'])
    sim_json = json.dumps(data['similarities'])
    
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Pattern Vector Visualization</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#0c0a14;color:#e4e0f0;font-family:'Instrument Sans',sans-serif;-webkit-font-smoothing:antialiased;min-height:100vh}}
.hero{{padding:48px 32px 32px;text-align:center;background:linear-gradient(180deg,rgba(99,102,241,0.08) 0%,transparent 100%);border-bottom:1px solid rgba(255,255,255,0.04)}}
.hero h1{{font-size:28px;font-weight:600;letter-spacing:-0.02em;background:linear-gradient(135deg,#e4e0f0 0%,#a5b4fc 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
.hero p{{color:#8b83a8;font-size:14px;margin-top:6px}}
.container{{max-width:1300px;margin:0 auto;padding:24px 20px}}
.section-title{{font-size:12px;font-weight:600;color:#a5b4fc;margin-bottom:16px;letter-spacing:0.3px;text-transform:uppercase;opacity:0.7}}
.stats-row{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:32px}}
.stat-card{{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);border-radius:10px;padding:16px 18px;transition:transform .2s,box-shadow .2s}}
.stat-card:hover{{transform:translateY(-2px);box-shadow:0 8px 24px rgba(0,0,0,0.3)}}
.stat-label{{font-size:11px;font-family:'DM Mono',monospace;font-weight:500;color:#8b83a8;text-transform:uppercase;letter-spacing:0.5px}}
.stat-value{{font-size:28px;font-weight:700;font-family:'DM Mono',monospace;margin:6px 0 2px;letter-spacing:-0.02em}}
.stat-verdict{{font-size:12px;color:#6b6388;font-weight:500}}
.tab-bar{{display:flex;gap:0;margin-bottom:16px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);border-radius:8px;overflow:hidden;width:fit-content}}
.tab-btn{{padding:8px 20px;font-size:12px;font-weight:600;font-family:'DM Mono',monospace;cursor:pointer;border:none;background:transparent;color:#6b6388;transition:all .2s;position:relative}}
.tab-btn:hover{{color:#c8c4e0}}
.tab-btn.active{{color:#c8c4e0;background:rgba(99,102,241,0.15)}}
.tab-btn.active::after{{content:'';position:absolute;bottom:0;left:10%;width:80%;height:2px;background:#6366f1;border-radius:1px}}
.toggle-row{{display:flex;gap:12px;align-items:center;margin-bottom:16px}}
.toggle-btn{{padding:6px 14px;font-size:11px;font-weight:500;font-family:'DM Mono',monospace;cursor:pointer;border:1px solid rgba(255,255,255,0.08);border-radius:6px;background:rgba(255,255,255,0.03);color:#6b6388;transition:all .2s}}
.toggle-btn:hover{{border-color:rgba(255,255,255,0.15);color:#c8c4e0}}
.toggle-btn.on{{background:rgba(99,102,241,0.12);border-color:#6366f150;color:#a5b4fc}}
.cond-row{{display:flex;gap:8px;align-items:center;margin-bottom:16px;flex-wrap:wrap}}
.cond-label{{font-size:11px;color:#6b6388;font-family:'DM Mono',monospace;font-weight:500;text-transform:uppercase;letter-spacing:0.5px;margin-right:4px}}
.cond-btn{{padding:5px 12px;font-size:11px;font-weight:600;font-family:'DM Mono',monospace;cursor:pointer;border:1px solid;border-radius:6px;background:rgba(255,255,255,0.04);transition:all .2s;position:relative}}
.cond-btn:hover{{filter:brightness(1.3)}}
.cond-btn.hidden{{opacity:0.35;background:transparent;border-color:rgba(255,255,255,0.08)!important;color:#4a4368!important;text-decoration:line-through}}
.filter-row{{display:flex;gap:10px;align-items:center;margin-bottom:16px}}
.filter-input{{flex:1;max-width:280px;padding:6px 12px 6px 32px;font-size:12px;font-family:'DM Mono',monospace;color:#e4e0f0;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.10);border-radius:6px;outline:none;transition:border-color .2s,box-shadow .2s}}
.filter-input:focus{{border-color:#6366f160;box-shadow:0 0 0 2px rgba(99,102,241,0.15)}}
.filter-input::placeholder{{color:#4a4368}}
.filter-wrap{{position:relative;display:inline-block}}
.filter-icon{{position:absolute;left:10px;top:50%;transform:translateY(-50%);font-size:12px;color:#6b6388;pointer-events:none;font-family:sans-serif}}
.filter-count{{font-size:11px;font-family:'DM Mono',monospace;color:#6b6388}}
.filter-clear{{padding:4px 8px;font-size:11px;font-family:'DM Mono',monospace;cursor:pointer;border:1px solid rgba(255,255,255,0.06);border-radius:4px;background:transparent;color:#6b6388;transition:all .2s;display:none}}
.filter-clear:hover{{color:#e4e0f0;border-color:rgba(255,255,255,0.15)}}
.filter-clear.visible{{display:inline}}
.legend{{display:flex;gap:20px;flex-wrap:wrap;align-items:center;margin-bottom:20px}}
.legend-item{{display:flex;align-items:center;gap:8px;font-size:13px;font-weight:500}}
.legend-dot{{width:12px;height:12px;border-radius:50%}}
.legend-marker{{font-size:18px;line-height:1}}
.chart-container{{background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);border-radius:12px;padding:20px;margin-bottom:32px;position:relative;overflow:hidden}}
.chart-container::before{{content:'';position:absolute;inset:0;background:radial-gradient(ellipse at 50% 0%,rgba(99,102,241,0.03) 0%,transparent 60%);pointer-events:none}}
.chart-title{{font-size:14px;font-weight:600;color:#c8c4e0;margin-bottom:12px;display:flex;justify-content:space-between;align-items:center}}
.var-info{{font-size:11px;font-family:'DM Mono',monospace;color:#6b6388;font-weight:400}}
#embed-canvas{{width:100%;height:480px;display:block;border-radius:8px}}
.tooltip{{position:absolute;pointer-events:none;z-index:20;background:rgba(12,10,20,0.92);border:1px solid rgba(255,255,255,0.10);border-radius:8px;padding:8px 12px;font-size:11px;font-family:'DM Mono',monospace;line-height:1.5;color:#e4e0f0;opacity:0;transition:opacity .12s;backdrop-filter:blur(8px);box-shadow:0 4px 20px rgba(0,0,0,0.4)}}
.tooltip.visible{{opacity:1}}
.tooltip .tt-row{{display:flex;align-items:center;gap:8px}}
.tooltip .tt-swatch{{width:10px;height:10px;border-radius:50%;flex-shrink:0}}
.tooltip .tt-label{{color:#8b83a8}}
.tooltip .tt-val{{color:#e4e0f0}}
.grid-2col{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:32px}}
.heatmap-card{{background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);border-radius:12px;padding:16px;text-align:center}}
.heatmap-card h3{{font-size:13px;font-weight:600;color:#c8c4e0;margin-bottom:8px}}
.heatmap-canvas{{width:100%;max-width:220px;height:auto;aspect-ratio:1;border-radius:6px}}
.heatmap-row{{display:flex;justify-content:center;gap:12px;flex-wrap:wrap}}
.layer-grid{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-bottom:32px}}
.layer-card{{background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);border-radius:10px;padding:12px;text-align:center}}
.layer-card h4{{font-size:12px;font-weight:600;color:#8b83a8;margin-bottom:8px;font-family:'DM Mono',monospace}}
.layer-card canvas{{width:100%;max-width:140px;height:auto;aspect-ratio:1;border-radius:4px}}
.footer{{text-align:center;padding:24px;color:#4a4368;font-size:12px;border-top:1px solid rgba(255,255,255,0.04)}}
@media(max-width:900px){{.stats-row{{grid-template-columns:repeat(2,1fr)}}.grid-2col{{grid-template-columns:1fr}}.layer-grid{{grid-template-columns:repeat(3,1fr)}}}}
</style>
</head>
<body>

<div class="hero">
    <h1>Pattern Vector Geometry</h1>
    <p>PCA &amp; t-SNE projections &middot; cosine similarity across repulsion strengths</p>
</div>

<div class="container">
    <div class="section-title">Self-Similarity (mean across layers)</div>
    <div class="stats-row">
        {stats_html}
    </div>

    <div class="section-title">Embedding View</div>
    <div class="tab-bar" id="tab-bar">
        <button class="tab-btn active" data-view="pca">PCA</button>
        <button class="tab-btn" data-view="tsne">t-SNE</button>
    </div>
    <div class="toggle-row">
        <button class="toggle-btn on" id="toggle-overlays">◉ Overlays</button>
        <button class="toggle-btn" id="reset-view">⟲ Reset</button>
        <span id="zoom-info" style="font-size:11px;font-family:'DM Mono',monospace;color:#6b6388;margin-left:auto;">zoom: 1.0x</span>
    </div>
    <div class="cond-row" id="cond-row">
        <span class="cond-label">Show:</span>
        <button class="cond-btn on" data-cond="repul=0.0" style="border-color:#ef4444;color:#ef4444;">● r=0.0</button>
        <button class="cond-btn on" data-cond="repul=0.1" style="border-color:#f59e0b;color:#f59e0b;">● r=0.1</button>
        <button class="cond-btn on" data-cond="repul=0.3" style="border-color:#10b981;color:#10b981;">● r=0.3</button>
        <button class="cond-btn on" data-cond="repul=1.0" style="border-color:#6366f1;color:#6366f1;">● r=1.0</button>
    </div>
    <div class="filter-row">
        <div class="filter-wrap">
            <span class="filter-icon">⌕</span>
            <input class="filter-input" id="filter-input" type="text" placeholder="Filter by layer, cond, pattern…" spellcheck="false" autocomplete="off"/>
        </div>
        <button class="filter-clear" id="filter-clear">✕ clear</button>
        <span class="filter-count" id="filter-count"></span>
    </div>
    <div class="chart-container">
        <div class="chart-title">
            <span id="chart-title-text">2D PCA — all 80 pattern vectors</span>
            <span class="var-info" id="var-info">PC1: — PC2: —</span>
        </div>
        <div class="legend" id="legend"></div>
        <canvas id="embed-canvas"></canvas>
        <div class="tooltip" id="tooltip">
            <div class="tt-row">
                <span class="tt-swatch" id="tt-swatch"></span>
                <span><span class="tt-label">cond</span> <span class="tt-val" id="tt-cond">—</span></span>
            </div>
            <div><span class="tt-label">layer</span> <span class="tt-val" id="tt-layer">—</span></div>
            <div><span class="tt-label">pattern</span> <span class="tt-val" id="tt-pattern">—</span></div>
        </div>
    </div>

    <div class="section-title">Pattern Markers</div>
    <div class="legend" style="margin-bottom:32px;">
        <span class="legend-item"><span class="legend-marker" style="color:#e4e0f0;">▲</span> Pattern 0</span>
        <span class="legend-item"><span class="legend-marker" style="color:#e4e0f0;">●</span> Pattern 1</span>
        <span class="legend-item"><span class="legend-marker" style="color:#e4e0f0;">■</span> Pattern 2</span>
        <span class="legend-item"><span class="legend-marker" style="color:#e4e0f0;">◆</span> Pattern 3</span>
    </div>

    <div class="section-title">Cosine Similarity Matrix (all layers averaged)</div>
    <div class="grid-2col" id="heatmap-grid"></div>

    <div class="section-title">Per-Layer Cosine Similarity</div>
    <div class="layer-grid" id="layer-grid"></div>
</div>

<div class="footer">
    Generated from AGN pattern vectors &middot; MiniCPM5-1B &middot; Viewport dim = {{view_port_dim}}
</div>

<script>
const PCA_DATA = {pca_json};
const TSNE_DATA = {tsne_json};
const SIM_DATA = {sim_json};

const CONDITIONS = ['repul=0.0', 'repul=0.1', 'repul=0.3', 'repul=1.0'];
const LAYERS = ['L0', 'L6', 'L12', 'L18', 'L23'];
const COLORS = {{'repul=0.0':'#ef4444','repul=0.1':'#f59e0b','repul=0.3':'#10b981','repul=1.0':'#6366f1'}};
const MARKER_FNS = [
    (ctx,x,y,r)=>{{ctx.beginPath();ctx.moveTo(x,y-r);ctx.lineTo(x+r,y+r*0.577);ctx.lineTo(x-r,y+r*0.577);ctx.closePath()}},
    (ctx,x,y,r)=>{{ctx.beginPath();ctx.arc(x,y,r*0.8,0,Math.PI*2)}},
    (ctx,x,y,r)=>{{ctx.fillRect(x-r*0.7,y-r*0.7,r*1.4,r*1.4)}},
    (ctx,x,y,r)=>{{ctx.beginPath();ctx.moveTo(x,y-r);ctx.lineTo(x+r*0.8,y);ctx.lineTo(x,y+r);ctx.lineTo(x-r*0.8,y);ctx.closePath()}},
];

let currentView = 'pca';
let showOverlays = true;
let viewX = 0, viewY = 0, viewZoom = 1;
let animating = false;
let projectedPoints = [];
let hiddenConditions = new Set();
let filterQuery = '';

function getData() {{
    return currentView === 'pca' ? PCA_DATA : TSNE_DATA;
}}

// ── Ease-out cubic ──
function easeOut(t) {{
    return 1 - Math.pow(1 - t, 3);
}}

// ── Crossfade tab switch ──
function animateTabSwitch(newView) {{
    if (animating || newView === currentView) return;
    animating = true;
    const canvas = document.getElementById('embed-canvas');
    const dur = 250; // ms total (125 fade out, 125 fade in)
    const half = dur / 2;
    const start = performance.now();
    
    function fadeOut(now) {{
        const t = Math.min((now - start) / half, 1);
        const alpha = 1 - easeOut(t);
        drawEmbeddingWithAlpha(alpha);
        if (t < 1) {{
            requestAnimationFrame(fadeOut);
        }} else {{
            // Switch data
            currentView = newView;
            // Also reset pan/zoom on tab switch for clean transition
            viewX = 0; viewY = 0; viewZoom = 1;
            const fadeStart = performance.now();
            function fadeIn(now) {{
                const t = Math.min((now - fadeStart) / half, 1);
                const alpha = easeOut(t);
                drawEmbeddingWithAlpha(alpha);
                if (t < 1) {{
                    requestAnimationFrame(fadeIn);
                }} else {{
                    drawEmbedding();
                    animating = false;
                }}
            }}
            requestAnimationFrame(fadeIn);
        }}
    }}
    requestAnimationFrame(fadeOut);
}}

// ── Draw with fade overlay (for transition) ──
function drawEmbeddingWithAlpha(alpha) {{
    drawEmbedding();
    const canvas = document.getElementById('embed-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);  // reset to identity for pixel-perfect overlay
    ctx.globalAlpha = 1 - alpha;
    ctx.fillStyle = '#0c0a14';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.restore();
}}

// ── Animate zoom/pan reset ──
function animateReset() {{
    if (animating) return;
    const startX = viewX, startY = viewY, startZoom = viewZoom;
    if (Math.abs(startX) < 0.5 && Math.abs(startY) < 0.5 && Math.abs(startZoom - 1) < 0.01) {{
        drawEmbedding();
        return;
    }}
    animating = true;
    const dur = 400;
    const start = performance.now();
    
    function step(now) {{
        const t = Math.min((now - start) / dur, 1);
        const e = easeOut(t);
        viewX = startX + (0 - startX) * e;
        viewY = startY + (0 - startY) * e;
        viewZoom = startZoom + (1 - startZoom) * e;
        drawEmbedding();
        if (t < 1) {{
            requestAnimationFrame(step);
        }} else {{
            viewX = 0; viewY = 0; viewZoom = 1;
            drawEmbedding();
            animating = false;
        }}
    }}
    requestAnimationFrame(step);
}}

function drawEmbedding() {{
    const canvas = document.getElementById('embed-canvas');
    const rect = canvas.parentElement.getBoundingClientRect();
    const W = rect.width - 40;
    const H = 480;
    canvas.width = W * 2;
    canvas.height = H * 2;
    canvas.style.width = W + 'px';
    canvas.style.height = H + 'px';
    const ctx = canvas.getContext('2d');
    ctx.scale(2, 2);

    const data = getData();
    const points = data.points;
    if (!points || !points.length) return;

    // Update title
    const title = currentView === 'pca' ? '2D PCA' : '2D t-SNE';
    document.getElementById('chart-title-text').textContent = title + ' — all 80 pattern vectors';
    
    if (currentView === 'pca') {{
        document.getElementById('var-info').textContent =
            `PC1: ${{data.var_explained[0].toFixed(1)}}%  PC2: ${{data.var_explained[1].toFixed(1)}}%  ${{data.n_vectors}} vectors`;
    }} else {{
        document.getElementById('var-info').textContent =
            `non-linear embedding  |  ${{data.n_vectors}} vectors`;
    }}

    let minX=Infinity, maxX=-Infinity, minY=Infinity, maxY=-Infinity;
    for (const p of points) {{
        if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
    }}
    const pad = 48;
    const rangeX = maxX - minX || 1;
    const rangeY = maxY - minY || 1;
    const scale = Math.min((W - pad*2) / rangeX, (H - pad*2) / rangeY) * 0.9;
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;

    function project(px, py) {{
        return [W/2 + viewX + (px - cx) * scale * viewZoom, H/2 + viewY + (py - cy) * scale * viewZoom];
    }}
    function unproject(mx, my) {{
        return [cx + (mx - W/2 - viewX) / (scale * viewZoom), cy + (my - H/2 - viewY) / (scale * viewZoom)];
    }}

    // Grid
    ctx.strokeStyle = 'rgba(255,255,255,0.04)';
    ctx.lineWidth = 1;
    for (let i = -10; i <= 10; i++) {{
        const [x1, y1] = project(cx + i * rangeX * 0.1, cy);
        ctx.beginPath(); ctx.moveTo(x1, 0); ctx.lineTo(x1, H); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, y1); ctx.lineTo(W, y1); ctx.stroke();
    }}

    // Centroid axes
    const [ox, oy] = project(0, 0);
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4,4]);
    ctx.beginPath(); ctx.moveTo(ox, 0); ctx.lineTo(ox, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, oy); ctx.lineTo(W, oy); ctx.stroke();
    ctx.setLineDash([]);

    const hasFilter = filterQuery.length > 0;
    const q = filterQuery.toLowerCase();
    const pointMatches = new Map();
    // Pre-compute match status for all visible points (needed by lines, hulls, and draw loop)
    if (hasFilter) {{
        for (const p of points) {{
            if (!hiddenConditions.has(p.condition)) {{
                const match = p.condition.toLowerCase().includes(q) || p.layer.toLowerCase().includes(q) || ('pattern ' + p.pattern).includes(q) || ('p' + p.pattern).includes(q);
                pointMatches.set(p, match);
            }}
        }}
    }}

    // Connecting lines between patterns within same condition+layer
    for (const cond of CONDITIONS) {{
        if (hiddenConditions.has(cond)) continue;
        for (const layer of LAYERS) {{
            const gp = points.filter(p => p.condition === cond && p.layer === layer);
            if (gp.length < 2) continue;
            const anyMatch = hasFilter ? gp.some(p => pointMatches.get(p)) : true;
            if (!anyMatch) continue;
            const allMatch = hasFilter ? gp.every(p => pointMatches.get(p)) : true;
            ctx.strokeStyle = COLORS[cond] + (allMatch ? '25' : '0a');
            ctx.lineWidth = 0.5;
            for (let i = 0; i < gp.length; i++) {{
                for (let j = i + 1; j < gp.length; j++) {{
                    const [x1,y1] = project(gp[i].x, gp[i].y);
                    const [x2,y2] = project(gp[j].x, gp[j].y);
                    ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
                }}
            }}
        }}
    }}

    // ── Convex hull (Andrew's monotone chain) ──
    function convexHull(pts) {{
        if (pts.length < 3) return pts;
        const sorted = pts.slice().sort((a,b) => a.x !== b.x ? a.x - b.x : a.y - b.y);
        const cross = (o, a, b) => (a.x - o.x)*(b.y - o.y) - (a.y - o.y)*(b.x - o.x);
        const lower = [];
        for (const p of sorted) {{
            while (lower.length >= 2 && cross(lower[lower.length-2], lower[lower.length-1], p) <= 0) lower.pop();
            lower.push(p);
        }}
        const upper = [];
        for (let i = sorted.length - 1; i >= 0; i--) {{
            const p = sorted[i];
            while (upper.length >= 2 && cross(upper[upper.length-2], upper[upper.length-1], p) <= 0) upper.pop();
            upper.push(p);
        }}
        upper.pop();
        lower.pop();
        return lower.concat(upper);
    }}

    // Compute centroids per condition
    const centroids = {{}};
    for (const cond of CONDITIONS) {{
        const cp = points.filter(p => p.condition === cond);
        if (cp.length === 0) continue;
        let sumX = 0, sumY = 0;
        for (const p of cp) {{ sumX += p.x; sumY += p.y; }}
        centroids[cond] = {{ x: sumX / cp.length, y: sumY / cp.length }};
    }}

    // Draw convex hulls (behind points, semi-transparent filled)
    if (showOverlays) {{
    for (const cond of CONDITIONS) {{
        if (hiddenConditions.has(cond)) continue;
        const cp = points.filter(p => p.condition === cond);
        if (cp.length < 3) continue;
        // With filter active, only draw hull if at least one point matches
        if (hasFilter && !cp.some(p => pointMatches.get(p))) continue;
        const hull = convexHull(cp);
        if (hull.length < 3) continue;
        
        ctx.beginPath();
        const [sx, sy] = project(hull[0].x, hull[0].y);
        ctx.moveTo(sx, sy);
        for (let i = 1; i < hull.length; i++) {{
            const [hx, hy] = project(hull[i].x, hull[i].y);
            ctx.lineTo(hx, hy);
        }}
        ctx.closePath();
        
        ctx.fillStyle = COLORS[cond] + '15';
        ctx.strokeStyle = COLORS[cond] + '50';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.fill();
        ctx.stroke();
        ctx.setLineDash([]);
    }}
    }}  // end if showOverlays

    // Draw points
    const radius = 6;
    const hitRadius = 10;
    projectedPoints = [];
    for (const p of points) {{
        if (hiddenConditions.has(p.condition)) continue;
        const [px, py] = project(p.x, p.y);
        const col = COLORS[p.condition] || '#888';
        const mi = p.pattern;
        
        const match = hasFilter ? pointMatches.get(p) : true;
        
        projectedPoints.push({{ x: px, y: py, condition: p.condition, layer: p.layer, pattern: p.pattern, color: col, match: match }});
        
        ctx.globalAlpha = match ? 0.9 : 0.12;
        ctx.fillStyle = match ? col : '#ffffff';
        MARKER_FNS[mi](ctx, px, py, radius);
        ctx.fill();
        
        if (match) {{
            ctx.shadowColor = col;
            ctx.shadowBlur = 8;
            MARKER_FNS[mi](ctx, px, py, radius * 0.6);
            ctx.fill();
            ctx.shadowBlur = 0;
        }}
        ctx.globalAlpha = 1;
    }}
    
    // Update filter count
    if (hasFilter) {{
        const matched = points.filter(p => !hiddenConditions.has(p.condition) && pointMatches.get(p)).length;
        const total = points.filter(p => !hiddenConditions.has(p.condition)).length;
        document.getElementById('filter-count').textContent = `${{matched}}/${{total}} points`;
    }} else {{
        document.getElementById('filter-count').textContent = '';
    }}

    // Draw centroid markers (larger, with glow)
    if (showOverlays) {{
    for (const cond of CONDITIONS) {{
        if (hiddenConditions.has(cond)) continue;
        const c = centroids[cond];
        if (!c) continue;
        const [pcx, pcy] = project(c.x, c.y);
        const col = COLORS[cond];
        
        // Outer glow ring
        ctx.beginPath();
        ctx.arc(pcx, pcy, 14, 0, Math.PI * 2);
        ctx.fillStyle = col + '25';
        ctx.fill();
        
        // Crosshair ring
        ctx.beginPath();
        ctx.arc(pcx, pcy, 10, 0, Math.PI * 2);
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.5;
        ctx.stroke();
        
        // Inner solid dot
        ctx.beginPath();
        ctx.arc(pcx, pcy, 5, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.shadowColor = col;
        ctx.shadowBlur = 16;
        ctx.fill();
        ctx.shadowBlur = 0;
        
        // Label
        ctx.fillStyle = '#e4e0f0';
        ctx.font = 'bold 10px DM Mono, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        const label = cond.replace('repul=', 'r=');
        ctx.fillText(label, pcx, pcy - 18);
    }}
    }}  // end if showOverlays

    // Update zoom info
    const zi = document.getElementById('zoom-info');
    if (zi) zi.textContent = `zoom: ${{viewZoom.toFixed(1)}}x` + (viewZoom !== 1 || viewX !== 0 || viewY !== 0 ? ' · dblclick to reset' : '');

    // Legend
    document.getElementById('legend').innerHTML = CONDITIONS.map(c =>
        `<span class="legend-item"><span class="legend-dot" style="background:${{COLORS[c]}};${{hiddenConditions.has(c)?'opacity:0.2':''}}"></span> ${{c}} <span style="color:#6b6388;font-size:11px;">● centroid</span></span>`
    ).join('');
}}

// ── Tab switching ──
document.addEventListener('DOMContentLoaded', function() {{
    const tabs = document.querySelectorAll('.tab-btn');
    tabs.forEach(tab => {{
        tab.addEventListener('click', function() {{
            if (animating) return;
            tabs.forEach(t => t.classList.remove('active'));
            this.classList.add('active');
            animateTabSwitch(this.dataset.view);
        }});
    }});
    
    // ── Overlay toggle ──
    const toggleBtn = document.getElementById('toggle-overlays');
    if (toggleBtn) {{
        toggleBtn.addEventListener('click', function() {{
            showOverlays = !showOverlays;
            this.classList.toggle('on');
            this.textContent = showOverlays ? '◉ Overlays' : '○ Overlays';
            drawEmbedding();
        }});
    }}
    
    // ── Zoom/Pan: wheel zoom ──
    const canvas = document.getElementById('embed-canvas');
    if (canvas) {{
        canvas.addEventListener('wheel', function(e) {{
            e.preventDefault();
            const rect = this.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            
            // Get data-space coords at cursor before zoom
            const data = getData();
            if (!data || !data.points.length) return;
            let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity;
            for (const p of data.points) {{
                if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
                if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
            }}
            const pad = 48;
            const W = canvas.width / 2;
            const H = canvas.height / 2;
            const rangeX = maxX - minX || 1;
            const rangeY = maxY - minY || 1;
            const origScale = Math.min((W - pad*2) / rangeX, (H - pad*2) / rangeY) * 0.9;
            const cx = (minX + maxX) / 2;
            const cy = (minY + maxY) / 2;
            function oldProject(px, py) {{
                return [W/2 + viewX + (px - cx) * origScale * viewZoom, H/2 + viewY + (py - cy) * origScale * viewZoom];
            }}
            function oldUnproject(mx, my) {{
                return [cx + (mx - W/2 - viewX) / (origScale * viewZoom), cy + (my - H/2 - viewY) / (origScale * viewZoom)];
            }}
            
            const [dataX, dataY] = oldUnproject(mx, my);
            
            // Apply zoom
            const factor = e.deltaY > 0 ? 0.85 : 1.18;
            const newZoom = Math.min(Math.max(viewZoom * factor, 0.3), 50);
            
            // Adjust pan so cursor stays fixed
            viewX = mx - W/2 - (dataX - cx) * origScale * newZoom;
            viewY = my - H/2 - (dataY - cy) * origScale * newZoom;
            viewZoom = newZoom;
            
            drawEmbedding();
        }}, {{ passive: false }});
        
        // ── Pan: drag ──
        let dragging = false;
        let dragStartX = 0, dragStartY = 0;
        let panStartX = 0, panStartY = 0;
        
        canvas.addEventListener('mouseenter', function() {{
            if (!dragging) canvas.style.cursor = 'grab';
        }});
        canvas.addEventListener('mouseleave', function() {{
            if (!dragging) canvas.style.cursor = 'default';
        }});
        canvas.addEventListener('mousedown', function(e) {{
            if (e.button !== 0) return;
            dragging = true;
            dragStartX = e.clientX;
            dragStartY = e.clientY;
            panStartX = viewX;
            panStartY = viewY;
            canvas.style.cursor = 'grabbing';
        }});
        
        window.addEventListener('mousemove', function(e) {{
            if (!dragging) return;
            const dx = e.clientX - dragStartX;
            const dy = e.clientY - dragStartY;
            viewX = panStartX + dx;
            viewY = panStartY + dy;
            drawEmbedding();
        }});
        
        window.addEventListener('mouseup', function() {{
            if (dragging) {{
                dragging = false;
                canvas.style.cursor = 'default';
            }}
        }});
        
        // ── Tooltip: mousemove ──
        canvas.addEventListener('mousemove', function(e) {{
            const rect = this.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            
            let closest = null;
            let minDist = Infinity;
            for (const pp of projectedPoints) {{
                const dx = pp.x - mx;
                const dy = pp.y - my;
                const dist = dx*dx + dy*dy;
                if (dist < minDist) {{
                    minDist = dist;
                    closest = pp;
                }}
            }}
            
            const tooltip = document.getElementById('tooltip');
            const hitThresh = 12;
            if (closest && Math.sqrt(minDist) < hitThresh) {{
                document.getElementById('tt-swatch').style.background = closest.color;
                document.getElementById('tt-cond').textContent = closest.condition.replace('repul=', 'r=');
                document.getElementById('tt-layer').textContent = closest.layer;
                const shapes = ['▲', '●', '■', '◆'];
                document.getElementById('tt-pattern').textContent = shapes[closest.pattern] + ' Pattern ' + closest.pattern;
                
                // Position tooltip above/beside cursor
                let tx = mx + 14;
                let ty = my - 10;
                const chartRect = this.parentElement.getBoundingClientRect();
                const ttW = 160;
                const ttH = 85;
                if (tx + ttW > chartRect.width) tx = mx - ttW - 14;
                if (ty + ttH > chartRect.height) ty = chartRect.height - ttH - 6;
                if (ty < 6) ty = 6;
                
                tooltip.style.left = tx + 'px';
                tooltip.style.top = ty + 'px';
                tooltip.classList.add('visible');
            }} else {{
                tooltip.classList.remove('visible');
            }}
        }});
        
        // ── Tooltip: mouseleave ──
        canvas.addEventListener('mouseleave', function() {{
            document.getElementById('tooltip').classList.remove('visible');
        }});
        
        // ── Dblclick reset ──
        canvas.addEventListener('dblclick', function() {{
            animateReset();
        }});
    }}
    
    // ── Reset button ──
    const resetBtn = document.getElementById('reset-view');
    if (resetBtn) {{
        resetBtn.addEventListener('click', function() {{
            animateReset();
        }});
    }}
    
    // ── Condition toggle buttons ──
    const condBtns = document.querySelectorAll('.cond-btn');
    condBtns.forEach(btn => {{
        btn.addEventListener('click', function() {{
            const cond = this.dataset.cond;
            if (hiddenConditions.has(cond)) {{
                hiddenConditions.delete(cond);
                this.classList.remove('hidden');
                this.classList.add('on');
            }} else {{
                const visCount = CONDITIONS.filter(c => !hiddenConditions.has(c)).length;
                if (visCount <= 1 && !hiddenConditions.has(cond)) return;
                hiddenConditions.add(cond);
                this.classList.remove('on');
                this.classList.add('hidden');
            }}
            drawEmbedding();
        }});
    }});
    
    // ── Filter input ──
    const filterInput = document.getElementById('filter-input');
    const filterClear = document.getElementById('filter-clear');
    if (filterInput) {{
        filterInput.addEventListener('input', function() {{
            filterQuery = this.value;
            filterClear.classList.toggle('visible', filterQuery.length > 0);
            drawEmbedding();
        }});
        filterInput.addEventListener('keydown', function(e) {{
            if (e.key === 'Escape') {{
                this.value = '';
                filterQuery = '';
                filterClear.classList.remove('visible');
                drawEmbedding();
            }}
        }});
        if (filterClear) {{
            filterClear.addEventListener('click', function() {{
                filterInput.value = '';
                filterQuery = '';
                filterClear.classList.remove('visible');
                document.getElementById('filter-count').textContent = '';
                drawEmbedding();
            }});
        }}
    }}
}});

// ── Heatmaps ──
function drawHeatmap(canvasId, matrix) {{
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const size = 200;
    canvas.width = size * 2;
    canvas.height = size * 2;
    canvas.style.width = size + 'px';
    canvas.style.height = size + 'px';
    const ctx = canvas.getContext('2d');
    ctx.scale(2, 2);
    const n = matrix.length;
    const cs = size / (n + 1);
    const off = cs;
    for (let i = 0; i < n; i++) {{
        for (let j = 0; j < n; j++) {{
            const v = matrix[i][j];
            const t = (v + 1) / 2;
            let r,g,b;
            if (t < 0.5) {{
                const s = t * 2;
                r = Math.round(59 + s * (255 - 59));
                g = Math.round(130 + s * (246 - 130));
                b = Math.round(246);
            }} else {{
                const s = (t - 0.5) * 2;
                r = Math.round(255 + s * (239 - 255));
                g = Math.round(246 + s * (68 - 246));
                b = Math.round(246 + s * (68 - 246));
            }}
            ctx.fillStyle = `rgb(${{r}},${{g}},${{b}})`;
            ctx.fillRect(off + j*cs, off + i*cs, cs, cs);
        }}
    }}
    ctx.fillStyle = '#8b83a8';
    ctx.font = '10px DM Mono, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < n; i++) {{
        ctx.fillText('p'+i, off/2, off + i*cs + cs/2);
        ctx.fillText('p'+i, off + i*cs + cs/2, off/2);
    }}
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    ctx.strokeRect(off, off, n*cs, n*cs);
}}

function renderHeatmaps() {{
    const gridEl = document.getElementById('heatmap-grid');
    gridEl.innerHTML = CONDITIONS.map(cond => {{
        const d = SIM_DATA[cond];
        if (!d) return '';
        const m = Array(4).fill(null).map(()=>Array(4).fill(0));
        let lc = 0;
        for (const layer of LAYERS) {{
            if (d[layer]) {{
                for (let i=0;i<4;i++) for(let j=0;j<4;j++) m[i][j] += d[layer].sim_matrix[i][j];
                lc++;
            }}
        }}
        if (lc > 0) for (let i=0;i<4;i++) for(let j=0;j<4;j++) m[i][j] /= lc;
        const id = 'h-'+cond.replace(/[.=]/g,'_');
        const ms = d['_mean'] ? d['_mean'].toFixed(4) : '—';
        return `<div class="heatmap-card"><h3 style="color:${{COLORS[cond]}};">${{cond}}</h3><div class="heatmap-row"><canvas id="${{id}}" class="heatmap-canvas"></canvas></div><div style="font-size:11px;color:#6b6388;font-family:DM Mono;margin-top:4px;">mean: ${{ms}}</div></div>`;
    }}).join('');
    
    setTimeout(() => {{
        for (const cond of CONDITIONS) {{
            const d = SIM_DATA[cond]; if (!d) continue;
            const m = Array(4).fill(null).map(()=>Array(4).fill(0));
            let lc = 0;
            for (const layer of LAYERS) {{ if(d[layer]){{ for(let i=0;i<4;i++) for(let j=0;j<4;j++) m[i][j]+=d[layer].sim_matrix[i][j]; lc++;}}}}
            if(lc>0) for(let i=0;i<4;i++) for(let j=0;j<4;j++) m[i][j]/=lc;
            drawHeatmap('h-'+cond.replace(/[.=]/g,'_'), m);
        }}
    }}, 50);

    const lGrid = document.getElementById('layer-grid');
    lGrid.innerHTML = CONDITIONS.map(cond => {{
        const d = SIM_DATA[cond]; if (!d) return '';
        return LAYERS.map(layer => {{
            const ld = d[layer]; if (!ld) return '';
            const val = ld.mean.toFixed(4);
            const id = 'lh-'+cond.replace(/[.=]/g,'_')+'-'+layer;
            return `<div class="layer-card"><h4>${{cond}} ${{layer}}</h4><canvas id="${{id}}" style="width:100%;max-width:120px;aspect-ratio:1;border-radius:4px;"></canvas><div style="font-size:10px;color:#6b6388;font-family:DM Mono;margin-top:2px;">${{val}}</div></div>`;
        }}).join('');
    }}).join('');

    setTimeout(() => {{
        for (const cond of CONDITIONS) {{
            const d = SIM_DATA[cond]; if (!d) continue;
            for (const layer of LAYERS) {{
                const ld = d[layer]; if (!ld) continue;
                drawHeatmap('lh-'+cond.replace(/[.=]/g,'_')+'-'+layer, ld.sim_matrix);
            }}
        }}
    }}, 100);
}}

window.onload = function() {{ drawEmbedding(); renderHeatmaps(); }};
window.onresize = function() {{ drawEmbedding(); }};
</script>
</body>
</html>
"""
    return html


def main(output_path=None):
    print("=" * 72)
    print("PATTERN VECTOR VISUALIZATION (PCA + t-SNE)")
    print(f"  Conditions: repul=0.0, 0.1, 0.3, 1.0")
    print(f"  Layers: {INJECT_LAYERS}")
    html_path = output_path or OUTPUT_HTML
    print(f"  Output: {html_path}")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}\n")

    # Load pattern vectors
    all_data = {}
    all_data['repul=0.0'] = load_or_adapt_patterns(
        "repul=0.0", checkpoint_path="/tmp/agn_quality_qwen_on_minicpm.pt")
    all_data['repul=0.3'] = load_or_adapt_patterns(
        "repul=0.3", checkpoint_path="/tmp/agn_quality_repulsion_0.3.pt")
    all_data['repul=0.1'] = load_or_adapt_patterns(
        "repul=0.1", repulsion_strength=0.1)
    all_data['repul=1.0'] = load_or_adapt_patterns(
        "repul=1.0", repulsion_strength=1.0)

    # Print self-similarities
    print(f"\n  Self-similarities (mean across layers):")
    conditions = ['repul=0.0', 'repul=0.1', 'repul=0.3', 'repul=1.0']
    layers = ['L0', 'L6', 'L12', 'L18', 'L23']
    for cond in conditions:
        sims = []
        for layer in layers:
            sims.append(all_data[cond][layer]['self_sim'])
        print(f"    {cond}: mean={sum(sims)/len(sims):.4f}  " +
              "  ".join(f"{l}={s:.4f}" for l, s in zip(layers, sims)))

    # Compute PCA and t-SNE
    print(f"\n  Computing PCA...")
    pca_data = compute_embedding(all_data, method='pca')
    print(f"    PC1: {pca_data['var_explained'][0]:.1f}%, PC2: {pca_data['var_explained'][1]:.1f}%")

    print(f"  Computing t-SNE (80 vectors, 1000 iterations)...")
    tsne_data = compute_embedding(all_data, method='tsne')
    print(f"    t-SNE converged")

    # Build similarity data
    sim_data = {}
    for cond_name, ld in all_data.items():
        sim_data[cond_name] = {}
        layer_sims = []
        for layer_key, layer_data in ld.items():
            sim_data[cond_name][layer_key] = {
                'mean': layer_data['self_sim'],
                'sim_matrix': layer_data['sim_matrix'],
            }
            layer_sims.append(layer_data['self_sim'])
        sim_data[cond_name]['_mean'] = sum(layer_sims) / len(layer_sims) if layer_sims else 0

    # Generate HTML
    print(f"\n  Generating HTML...")
    html = build_html({
        'pca': pca_data,
        'tsne': tsne_data,
        'similarities': sim_data,
    })
    html = html.replace('{view_port_dim}', str(VIEWPORT_DIM))

    with open(html_path, 'w') as f:
        f.write(html)
    
    print(f"  Saved to {html_path}")
    print(f"\n{'=' * 72}")
    print("DONE")
    print(f"  Open: file://{html_path}")
    print("=" * 72)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
