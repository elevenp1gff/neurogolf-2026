"""
ROBUST precise blend: Champions + Ensemble with full arc-gen validation.
Uses subprocess isolation to handle ORT crashes.
"""
import json, os, shutil, zipfile, time, subprocess, sys
import numpy as np
from pathlib import Path

CHAMP_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\analyze_champions")
ENSEM_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\analyze_ensemble")
TASK_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\neurogolf-2026")
OUT_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\blend_robust")
OUT_DIR.mkdir(exist_ok=True)

# Write validator script (runs in subprocess, can crash safely)
VALIDATOR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\_v.py")
VALIDATOR.write_text(r'''
import sys, json, numpy as np, onnxruntime as ort
p, tf = sys.argv[1], sys.argv[2]
with open(tf) as f: td = json.load(f)
def oh(g):
    a=np.zeros((1,10,30,30),dtype=np.float32)
    for r,row in enumerate(g):
        for c,v in enumerate(row):
            if r<30 and c<30 and 0<=v<10: a[0,v,r,c]=1.0
    return a
try:
    s=ort.InferenceSession(p,providers=['CPUExecutionProvider'])
    for ex in td['train']+td['test']+td.get('arc-gen',[]):
        i=oh(ex['input']); e=oh(ex['output'])
        o=s.run(['output'],{'input':i})[0]
        if not np.array_equal((o>0).astype(np.float32),e): print("FAIL"); sys.exit(1)
    print("PASS")
except Exception as e: print(f"ERR:{e}"); sys.exit(1)
''')

def validate_subprocess(onnx_path, task_file, timeout=30):
    try:
        r = subprocess.run(
            [sys.executable, str(VALIDATOR), str(onnx_path), str(task_file)],
            capture_output=True, text=True, timeout=timeout
        )
        return r.stdout.strip() == "PASS"
    except subprocess.TimeoutExpired:
        return False
    except:
        return False

print("Robust Blend: Champions + Ensemble")
print("="*60)

results = []
champ_used = 0
ensem_used = 0
invalid_ensem = 0
skipped = 0
total_score = 0
K = 8.5  # cost factor

for tn in range(1, 401):
    cf = CHAMP_DIR / f"task{tn:03d}.onnx"
    ef = ENSEM_DIR / f"task{tn:03d}.onnx"
    tf = TASK_DIR / f"task{tn:03d}.json"
    
    if not cf.exists() and not ef.exists():
        skipped += 1
        continue
    if not tf.exists():
        skipped += 1
        continue
    
    best_path = None
    best_size = float('inf')
    best_src = None
    
    # Try Champions first (known good)
    if cf.exists():
        cs = cf.stat().st_size
        if cs < best_size:
            best_path = cf; best_size = cs; best_src = 'champ'
    
    # Try Ensemble if it exists and is smaller
    if ef.exists():
        es = ef.stat().st_size
        if es < best_size:
            if validate_subprocess(ef, tf):
                best_path = ef; best_size = es; best_src = 'ensem'
            else:
                invalid_ensem += 1
    
    if best_path is None:
        skipped += 1
        continue
    
    # Copy to output
    dst = OUT_DIR / f"task{tn:03d}.onnx"
    shutil.copy(str(best_path), str(dst))
    
    cost = K * best_size
    score = max(1.0, 25.0 - np.log(max(1, cost)))
    total_score += score
    
    if best_src == 'champ': champ_used += 1
    else: ensem_used += 1
    
    results.append({'task': tn, 'source': best_src, 'size': best_size, 'cost': int(cost), 'score': score})
    
    if tn % 25 == 0:
        print(f"  [{tn:3d}] {len(results)} tasks, champ={champ_used}, ensem={ensem_used}, "
              f"invalid_ensem={invalid_ensem}, est_score={total_score:.1f}")

print(f"\n{'='*60}")
print(f"Done: {len(results)} tasks, skipped={skipped}")
print(f"  From Champions: {champ_used}")
print(f"  From Ensemble:  {ensem_used} (replaced)")
print(f"  Invalid Ensemble: {invalid_ensem}")
print(f"  Estimated score: {total_score:.1f}")

# Zip
zip_path = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\submission.zip")
with zipfile.ZipFile(str(zip_path), 'w', zipfile.ZIP_DEFLATED) as zf:
    for r in results:
        zf.write(str(OUT_DIR / f"task{r['task']:03d}.onnx"), f"task{r['task']:03d}.onnx")
print(f"\nsubmission.zip: {os.path.getsize(str(zip_path))/1024:.0f} KB")

# CSV
csv_path = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\per_task_scores.csv")
with open(str(csv_path), 'w', newline='') as cf:
    import csv
    w = csv.writer(cf)
    w.writerow(['task', 'source', 'cost', 'score', 'size_bytes'])
    for r in results:
        w.writerow([r['task'], r['source'], r['cost'], f"{r['score']:.4f}", r['size']])

# Show best improvements
ensem_tasks = [(r['task'], os.path.getsize(str(CHAMP_DIR/f"task{r['task']:03d}.onnx")), r['size']) for r in results if r['source']=='ensem']
if ensem_tasks:
    print(f"\nEnsemble improvements ({len(ensem_tasks)} tasks):")
    for tn, cs, es in sorted(ensem_tasks, key=lambda x: x[1]-x[2], reverse=True)[:15]:
        print(f"  Task {tn:3d}: Champ {cs:>10,} → Ensem {es:>10,} (saved {cs-es:>10,} B)")
