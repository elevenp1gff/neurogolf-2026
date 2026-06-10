"""
Brute-force Gather search for mid-tier tasks.
For each task, try finding a Gather index that produces correct output.
Strategy: treat Gather as a lookup table op on one-hot data.
"""
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from pathlib import Path
import json, os, shutil, zipfile, time

C, H, W = 10, 30, 30
GRID = [1, C, H, W]

TASK_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\neurogolf-2026")
CHAMP_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\analyze_champions")
OUT_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\brute_output")
OUT_DIR.mkdir(exist_ok=True)

def mk(nodes, inits=None):
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, GRID)
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, GRID)
    g = helper.make_graph(nodes, "g", [x], [y], initializer=inits or [])
    return helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 10)])

def load_task(tn):
    with open(TASK_DIR / f"task{tn:03d}.json") as f:
        return json.load(f)

def np_onehot(grid):
    arr = np.zeros((1,10,30,30), dtype=np.float32)
    for r, row in enumerate(grid):
        for c in range(min(30, len(row))):
            v = row[c] if c < len(row) else 0
            if 0 <= v < 10 and r < 30:
                arr[0, v, r, c] = 1.0
    return arr

# ═══════════════════════════════════════
# BRUTE FORCE: Try Gather on axes 1, 2, 3 with learned indices
# ═══════════════════════════════════════

def solve_with_gather(task):
    """Try to solve task with a single Gather operation."""
    examples = task['train']
    
    # Method: For axis=1 (channel), the Gather remaps channels uniformly across all spatial positions.
    # For a one-hot input, Gather(axis=1, idx)[:, c, r, col] = input[:, idx[c], r, col]
    # This expresses: output color c at position (r,col) = input color idx[c] at (r,col)
    # i.e., a GLOBAL color remap.
    
    # For axis=2 (rows): Gather(axis=2, idx)[:, c, r, col] = input[:, c, idx[r], col]
    # This remaps rows only.
    
    # For axis=3 (cols): remaps columns only.
    
    # Try all three axes. For each, find if a single index vector works.
    
    best_size = float('inf')
    best_result = None
    
    for axis in [1, 2, 3]:
        axis_size = [10, 30, 30][axis-1]  # 10 for axis=1, 30 for axis=2/3
        
        # For each output position on this axis, find which input position maps to it
        idx = np.full(axis_size, -1, dtype=np.int64)
        possible = True
        
        for out_pos in range(axis_size):
            found = False
            for in_pos in range(axis_size):
                all_match = True
                for ex in examples:
                    inp_h = np_onehot(ex['input'])  # [1,10,30,30]
                    out_h = np_onehot(ex['output'])
                    
                    # For axis=1: check if out_h[:, out_pos, :, :] == inp_h[:, in_pos, :, :]
                    if axis == 1:
                        if not np.array_equal(out_h[0, out_pos], inp_h[0, in_pos]):
                            all_match = False
                            break
                    elif axis == 2:
                        # For axis=2: check each row
                        if not np.array_equal(out_h[0, :, out_pos, :], inp_h[0, :, in_pos, :]):
                            all_match = False
                            break
                    else:  # axis == 3
                        if not np.array_equal(out_h[0, :, :, out_pos], inp_h[0, :, :, in_pos]):
                            all_match = False
                            break
                
                if all_match:
                    idx[out_pos] = in_pos
                    found = True
                    break
            
            if not found:
                possible = False
                break
        
        if possible:
            # Verify on ALL examples (train+test+arc-gen)
            all_pass = True
            for ex in task['train'] + task['test'] + task.get('arc-gen', []):
                inp_h = np_onehot(ex['input'])
                out_h = np_onehot(ex['output'])
                
                if axis == 1:
                    predicted = inp_h[:, idx, :, :]
                elif axis == 2:
                    predicted = inp_h[:, :, idx, :]
                else:
                    predicted = inp_h[:, :, :, idx]
                
                if not np.array_equal(predicted, out_h):
                    all_pass = False
                    break
            
            if all_pass:
                model = mk([
                    helper.make_node('Gather', ['idx_init', 'input'], ['output'], axis=axis)
                ], [numpy_helper.from_array(idx, 'idx_init')])
                
                # Save to temp and check size
                tmp = f"_tmp_{axis}.onnx"
                onnx.save(model, tmp)
                sz = os.path.getsize(tmp)
                os.unlink(tmp)
                
                if sz < best_size:
                    best_size = sz
                    best_result = (model, axis, idx)
    
    return best_result

# ═══════════════════════════════════════
# MAIN
# ═══════════════════════════════════════
if __name__ == '__main__':
    print("Brute-Force Gather Search")
    print("="*60)
    
    improved = 0
    total_saved = 0
    
    for tn in range(1, 401):
        champ_f = CHAMP_DIR / f"task{tn:03d}.onnx"
        if not champ_f.exists():
            continue
        champ_sz = champ_f.stat().st_size
        
        task = load_task(tn)
        result = solve_with_gather(task)
        
        if result is None:
            shutil.copy(str(champ_f), str(OUT_DIR / f"task{tn:03d}.onnx"))
            continue
        
        model, axis, idx = result
        out_path = OUT_DIR / f"task{tn:03d}.onnx"
        onnx.save(model, str(out_path))
        new_sz = out_path.stat().st_size
        
        if new_sz < champ_sz:
            improved += 1
            saved = champ_sz - new_sz
            total_saved += saved
            print(f"  Task {tn:3d}: Gather(axis={axis}) {new_sz:>6}B vs Champ {champ_sz:>8}B SAVED {saved:>8}B")
        else:
            shutil.copy(str(champ_f), str(out_path))
    
    print(f"\nImproved: {improved}/400, total saved: {total_saved/1024:.0f} KB")
    
    # Package
    zip_path = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\submission.zip")
    with zipfile.ZipFile(str(zip_path), 'w', zipfile.ZIP_DEFLATED) as zf:
        for tn in range(1, 401):
            f = OUT_DIR / f"task{tn:03d}.onnx"
            if f.exists():
                zf.write(str(f), f"task{tn:03d}.onnx")
    print(f"submission.zip: {os.path.getsize(str(zip_path))/1024:.0f} KB")
