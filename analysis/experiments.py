"""
EXPERIMENT 1: Op histogram of high-score Champions tasks
EXPERIMENT 2: Linear regression cost formula
EXPERIMENT 3: Find cost ≠ size×8.5 outliers
"""
import onnx, json, os, numpy as np
from pathlib import Path
from collections import Counter

CHAMP_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\analyze_champions")

# ═══════════════════════════════════════
# EXPERIMENT 1: High-score task ops
# ═══════════════════════════════════════
print("="*60)
print("EXPERIMENT 1: Op histogram of score>=17 tasks")
print("="*60)

high_score_tasks = [16, 53, 135, 140, 164, 172, 179, 210, 241, 276, 309, 311, 326, 337, 385]
op_counter = Counter()
node_counts = {}

for tid in high_score_tasks:
    m = onnx.load(str(CHAMP_DIR / f"task{tid:03d}.onnx"))
    nodes = list(m.graph.node)
    node_counts[tid] = len(nodes)
    for n in nodes:
        op_counter[n.op_type] += 1

print("Op distribution (high-score tasks):")
for op, count in op_counter.most_common():
    print(f"  {op}: {count}")

print(f"\nNode counts per task:")
for tid in sorted(high_score_tasks):
    print(f"  Task {tid}: {node_counts[tid]} nodes")

# ═══════════════════════════════════════
# EXPERIMENT 2: Cost formula regression
# ═══════════════════════════════════════
print("\n" + "="*60)
print("EXPERIMENT 2: Cost formula regression")
print("="*60)

# Collect features for all 400 Champions tasks
features = []
for tn in range(1, 401):
    f = CHAMP_DIR / f"task{tn:03d}.onnx"
    if not f.exists(): continue
    m = onnx.load(str(f))
    nodes = list(m.graph.node)
    n_nodes = len(nodes)
    n_params = sum(1 for _ in m.graph.initializer)
    file_sz = f.stat().st_size
    
    # Estimate MACs: count Conv ops with shape info
    # Simple heuristic: Conv MACs = Cout*Cin*kh*kw*H*W
    est_macs = 0
    for n in nodes:
        if n.op_type == 'Conv':
            # Try to infer kernel size
            for attr in n.attribute:
                if attr.name == 'kernel_shape':
                    kh, kw = attr.ints[0], attr.ints[1]
                    # Assume 10 in/out channels, 30x30 spatial (or smaller)
                    # Estimate from the input shape
                    est_macs += 10 * 10 * kh * kw * 900  # rough
                    break
    
    features.append({
        'task': tn,
        'nodes': n_nodes,
        'params': n_params,
        'file_size': file_sz,
        'est_macs': est_macs,
        # Actual Kaggle cost derived from score
        # score = 25 - ln(cost) → cost = exp(25 - score)
        # But we only have total score per task from Champions = 6110 avg
        # Use file-based proxy as "cost_proxy"
        'cost_proxy': file_sz * 8.5
    })

# Print top-level stats
print(f"Tasks analyzed: {len(features)}")
print(f"\nNode count distribution:")
node_counts_all = [f['nodes'] for f in features]
print(f"  Min: {min(node_counts_all)}, Max: {max(node_counts_all)}")
print(f"  Median: {np.median(node_counts_all):.0f}, Mean: {np.mean(node_counts_all):.0f}")

# Buckets by node count
buckets = [(0, 1), (2, 5), (6, 20), (21, 50), (51, 200), (201, 500), (501, 999999)]
print(f"\n  Node count buckets:")
for lo, hi in buckets:
    count = sum(1 for f in features if lo <= f['nodes'] <= hi)
    avg_cost = np.mean([f['cost_proxy'] for f in features if lo <= f['nodes'] <= hi]) if count > 0 else 0
    print(f"    {lo:>4}-{hi:<6}: {count:>3} tasks, avg cost proxy={avg_cost:>12,.0f}")

# ═══════════════════════════════════════
# EXPERIMENT 3: Cost vs file_size outliers
# ═══════════════════════════════════════
print("\n" + "="*60)
print("EXPERIMENT 3: cost ≠ size×8.5 outliers")
print("="*60)

# Since we can't get true Kaggle cost, look at node_count / file_size ratio
# Tasks with MANY nodes but SMALL file → MCTS-like (complex graph, small file)
# Tasks with FEW nodes but LARGE file → conv-heavy, lots of weight data
ratios = []
for f in features:
    ratio = f['nodes'] / max(1, f['file_size'] / 1000)  # nodes per KB
    ratios.append((f['task'], f['nodes'], f['file_size'], ratio))

ratios.sort(key=lambda x: -x[3])

print("Top 20: high node-to-size ratio (complex graph, small file):")
for task, nodes, sz, ratio in ratios[:20]:
    print(f"  Task {task:3d}: {nodes:>5} nodes, {sz:>10,} B, ratio={ratio:.1f} nodes/KB")

print("\nBottom 20: low node-to-size ratio (simple graph, large file):")
for task, nodes, sz, ratio in ratios[-20:]:
    print(f"  Task {task:3d}: {nodes:>5} nodes, {sz:>10,} B, ratio={ratio:.1f} nodes/KB")

# Correlation analysis
nodes_arr = np.array([f['nodes'] for f in features])
size_arr = np.array([f['file_size'] for f in features])
macs_arr = np.array([f['est_macs'] for f in features])
params_arr = np.array([f['params'] for f in features])

print(f"\nCorrelation matrix:")
print(f"  nodes × size:      {np.corrcoef(nodes_arr, size_arr)[0,1]:.3f}")
print(f"  nodes × est_macs:  {np.corrcoef(nodes_arr, macs_arr)[0,1]:.3f}")

# Key question: do high-score tasks have LOW node counts?
# Score inversely relates to cost, which relates to nodes
print(f"\n=== THE KEY QUESTION ===")
print(f"High-score task stats (score>=17):")
hs_features = [f for f in features if f['task'] in high_score_tasks]
print(f"  Avg nodes: {np.mean([f['nodes'] for f in hs_features]):.1f}")
print(f"  Avg file_size: {np.mean([f['file_size'] for f in hs_features]):.0f}")
print(f"  Avg est_macs: {np.mean([f['est_macs'] for f in hs_features]):.0f}")

print(f"\nAll tasks:")
print(f"  Avg nodes: {np.mean([f['nodes'] for f in features]):.1f}")
print(f"  Avg file_size: {np.mean([f['file_size'] for f in features]):.0f}")
print(f"  Avg est_macs: {np.mean([f['est_macs'] for f in features]):.0f}")

# Op type analysis for ALL tasks
print(f"\n=== Global op frequency (all 400) ===")
global_ops = Counter()
for f in CHAMP_DIR.glob("task*.onnx"):
    m = onnx.load(str(f))
    for n in m.graph.node:
        global_ops[n.op_type] += 1
for op, count in global_ops.most_common(20):
    print(f"  {op}: {count}")
