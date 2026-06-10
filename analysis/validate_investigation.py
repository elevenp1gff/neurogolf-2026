"""Investigate: what data does our validation actually check?"""
import json, numpy as np, onnxruntime as ort
from pathlib import Path

TASK_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\neurogolf-2026")
CHAMP_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\analyze_champions")
ENSEM_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\analyze_ensemble")

def to_onehot(grid):
    arr = np.zeros((1,10,30,30), dtype=np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            if r<30 and c<30 and 0<=v<10: arr[0,v,r,c]=1.0
    return arr

# Test: validate task 209 (huge model, was replaced by Ensemble in blend)
print("=== Task 209: Champions vs Ensemble ===")
with open(TASK_DIR / "task209.json") as f:
    td = json.load(f)

print(f"Train: {len(td['train'])} pairs")
print(f"Test: {len(td['test'])} pairs")
print(f"Arc-gen: {len(td.get('arc-gen',[]))} pairs")

# Check Champions
cf = CHAMP_DIR / "task209.onnx"
sess = ort.InferenceSession(str(cf), providers=['CPUExecutionProvider'])
champ_ok = True
for split, exs in [('train', td['train']), ('test', td['test'])]:
    for i, ex in enumerate(exs):
        inp = to_onehot(ex['input']); exp = to_onehot(ex['output'])
        out = sess.run(['output'], {'input': inp})[0]
        if not np.array_equal((out>0).astype(np.float32), exp):
            print(f"  Champions FAIL {split}[{i}]")
            champ_ok = False
            break
print(f"  Champions train+test: {'PASS' if champ_ok else 'FAIL'}")

# Check Ensemble  
ef = ENSEM_DIR / "task209.onnx"
if ef.exists():
    sess2 = ort.InferenceSession(str(ef), providers=['CPUExecutionProvider'])
    ens_ok = True
    for split, exs in [('train', td['train']), ('test', td['test'])]:
        for i, ex in enumerate(exs):
            inp = to_onehot(ex['input']); exp = to_onehot(ex['output'])
            out = sess2.run(['output'], {'input': inp})[0]
            if not np.array_equal((out>0).astype(np.float32), exp):
                print(f"  Ensemble FAIL {split}[{i}]")
                ens_ok = False
                break
    print(f"  Ensemble train+test: {'PASS' if ens_ok else 'FAIL'}")

# Now check arc-gen too for Ensemble
print("\n=== Ensemble arc-gen check (first 10) ===")
ens_arc_ok = True
for i, ex in enumerate(td.get('arc-gen', [])[:10]):
    inp = to_onehot(ex['input']); exp = to_onehot(ex['output'])
    out = sess2.run(['output'], {'input': inp})[0]
    if not np.array_equal((out>0).astype(np.float32), exp):
        print(f"  FAIL arc-gen[{i}]")
        ens_arc_ok = False
        break
print(f"  Ensemble arc-gen (first 10): {'PASS' if ens_arc_ok else 'FAIL'}")

# The key question: do train+test check correctly?
# If Ensemble passes train+test but Kaggle score drops, 
# then Kaggle uses MORE test data than what's in the JSON
