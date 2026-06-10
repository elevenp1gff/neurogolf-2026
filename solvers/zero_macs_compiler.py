"""
Zero-MACs ARC Compiler
Transform ARC tasks into minimal ONNX graphs using only zero/low-MACs ops.
Patterns: Gather, Transpose, Slice+Pad, Tile, Equal+Where, pixel mapping
"""
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from pathlib import Path
import json, os, shutil, zipfile, time
import onnxruntime as ort

C, H, W = 10, 30, 30
GRID = [1, C, H, W]
IR = 10
OPSET = [helper.make_opsetid("", 10)]

TASK_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\neurogolf-2026")
CHAMP_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\analyze_champions")
OUT_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\zero_macs_output")
OUT_DIR.mkdir(exist_ok=True)

def mk(nodes, inits=None):
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, GRID)
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, GRID)
    g = helper.make_graph(nodes, "g", [x], [y], initializer=inits or [])
    return helper.make_model(g, ir_version=IR, opset_imports=OPSET)

def load_task(tn):
    with open(TASK_DIR / f"task{tn:03d}.json") as f:
        return json.load(f)

def to_onehot(grid):
    arr = np.zeros((1,10,30,30), dtype=np.float32)
    for r, row in enumerate(grid):
        for c in range(min(30, len(row))):
            v = row[c] if c < len(row) else 0
            if r < 30 and 0 <= v < 10:
                arr[0, v, r, c] = 1.0
    return arr

def validate_model(path, task):
    """Full arc-gen validation."""
    try:
        sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    except:
        return False
    for ex in task['train'] + task['test'] + task.get('arc-gen', []):
        inp = to_onehot(ex['input'])
        exp = to_onehot(ex['output'])
        try:
            out = sess.run(['output'], {'input': inp})[0]
            if not np.array_equal((out > 0).astype(np.float32), exp):
                return False
        except:
            return False
    return True

# ═══════════════════════════════════════
# PATTERN 1: Color Permutation (Gather on channel axis)
# ═══════════════════════════════════════

def detect_gather_remap(task):
    """Detect if output = f(input) where f is a pure Gather on channel axis.
    i.e., output[b, c, r, c_pos] = input[b, gather_idx[c], r, c_pos]"""
    # Check: all examples have same I/O shape
    shapes = set()
    for ex in task['train'] + task['test']:
        shapes.add((len(ex['input']), len(ex['input'][0])))
    if len(shapes) != 1:
        return None, None, None
    hi, wi = shapes.pop()
    
    # Try to find a gather index that works for ALL examples
    # For each input color, what output color does it map to?
    color_map = {}  # in_color -> out_color
    for ex in task['train'] + task['test']:
        inp, out = ex['input'], ex['output']
        for r in range(hi):
            for c in range(wi):
                iv = inp[r][c] if r < len(inp) and c < len(inp[r]) else 0
                ov = out[r][c] if r < len(out) and c < len(out[r]) else 0
                if iv not in color_map:
                    color_map[iv] = ov
                elif color_map[iv] != ov:
                    return None, None, None
    
    # Build gather indices: for each output channel, which input channel to take
    # Gather(axis=1) reverses the mapping: need to know for each output color, which input color
    out_to_in = {}
    for ic, oc in color_map.items():
        if oc in out_to_in and out_to_in[oc] != ic:
            return None, None, None
        out_to_in[oc] = ic
    
    # Fill missing: default to identity
    gather_idx = np.zeros(C, dtype=np.int64)
    for oc in range(C):
        gather_idx[oc] = out_to_in.get(oc, oc)
    
    # Verify on arc-gen
    for ex in task.get('arc-gen', []):
        inp, out = ex['input'], ex['output']
        for r in range(min(hi, len(out))):
            for c in range(min(wi, len(out[r]) if r < len(out) else 0)):
                iv = inp[r][c] if r < len(inp) and c < len(inp[r]) else 0
                expected_oc = color_map.get(iv, iv)
                actual_oc = out[r][c]
                if expected_oc != actual_oc:
                    return None, None, None
    
    ho, wo = len(task['train'][0]['output']), len(task['train'][0]['output'][0])
    return gather_idx, hi, wi, ho, wo

def build_gather_remap(gather_idx, hi, wi, ho, wo):
    """Slice input → Gather(axis=1) → Pad back. 0 MACs."""
    idx_init = numpy_helper.from_array(gather_idx, 'gidx')
    st = numpy_helper.from_array(np.array([0,0,0,0], dtype=np.int64), 'st')
    en = numpy_helper.from_array(np.array([1,10,hi,wi], dtype=np.int64), 'en')
    
    nodes = [
        helper.make_node('Slice', ['input','st','en'], ['sl']),
        helper.make_node('Gather', ['gidx','sl'], ['go'], axis=1),
    ]
    
    pad_h, pad_w = 30 - ho, 30 - wo
    if pad_h or pad_w:
        nodes.append(helper.make_node('Pad', ['go'], ['output'],
                      pads=[0,0,0,0,0,0,pad_h,pad_w], value=0.0))
    
    return mk(nodes, [st, en, idx_init])

# ═══════════════════════════════════════
# PATTERN 2: Position-Dependent Color Map (GatherElements)
# ═══════════════════════════════════════

def detect_positional_gather(task):
    """Output pixel (r,c) depends only on input pixel (r,c) color.
    But mapping varies by position. Use GatherElements."""
    shapes = set()
    for ex in task['train'] + task['test']:
        shapes.add((len(ex['input']), len(ex['input'][0])))
    if len(shapes) != 1:
        return None
    hi, wi = shapes.pop()
    
    # Build (pos, in_color) -> out_color mapping
    lookup = np.full((hi, wi, C), -1, dtype=np.int64)
    for ex in task['train'] + task['test']:
        inp, out = ex['input'], ex['output']
        for r in range(hi):
            for c in range(wi):
                iv = inp[r][c] if r < len(inp) and c < len(inp[r]) else 0
                ov = out[r][c] if r < len(out) and c < len(out[r]) else 0
                if lookup[r, c, iv] == -1:
                    lookup[r, c, iv] = ov
                elif lookup[r, c, iv] != ov:
                    return None
    
    # Verify arc-gen
    for ex in task.get('arc-gen', []):
        inp, out = ex['input'], ex['output']
        for r in range(min(hi, len(out))):
            for c in range(min(wi, len(out[r]) if r < len(out) else 0)):
                iv = inp[r][c] if r < len(inp) and c < len(inp[r]) else 0
                ov = out[r][c]
                if lookup[r, c, iv] != ov:
                    return None
    
    ho, wo = len(task['train'][0]['output']), len(task['train'][0]['output'][0])
    return lookup, hi, wi, ho, wo

def build_positional_gather(lookup, hi, wi, ho, wo):
    """ArgMax → GatherElements → OneHot → Pad."""
    # GatherElements on ArgMax output with a precomputed index
    # Index shape: [ho, wo] mapping input color index → output color index
    gather_map = np.zeros((ho, wo), dtype=np.int64)
    for r in range(ho):
        for c in range(wo):
            gather_map[r, c] = lookup[r, c, 0] if r < hi and c < wi else 0  # simplified
    
    # Need a more complex approach: Gather on channel axis with position-dependent indices
    # Actually, use ArgMax→GatherElements→OneHot
    st = numpy_helper.from_array(np.array([0,0,0,0], dtype=np.int64), 'st')
    en = numpy_helper.from_array(np.array([1,10,hi,wi], dtype=np.int64), 'en')
    depth_init = numpy_helper.from_array(np.array(10, dtype=np.int64), 'depth')
    vals_init = numpy_helper.from_array(np.array([0.0, 1.0], dtype=np.float32), 'vals')
    
    # Build GatherElements index: for each output pixel, point to the right input pixel
    # This is complex for position-dependent color:
    # We need: ArgMax(input) → [1, hi, wi] indices
    # Then: for each output (r,c), map index i to lookup[r,c,i]
    # This requires a 3D index array for GatherElements
    
    # Use a simpler approach: flatten the lookup into a GatherND
    # For now, skip if too complex
    return None

# ═══════════════════════════════════════
# PATTERN 3: Transpose
# ═══════════════════════════════════════

def detect_transpose(task):
    for ex in task['train'] + task['test']:
        inp = np.array(ex['input'])
        out = np.array(ex['output'])
        if not np.array_equal(out, inp.T):
            return False
    return True

def build_transpose():
    return mk([helper.make_node('Transpose', ['input'], ['output'], perm=[0,1,3,2])])

# ═══════════════════════════════════════
# PATTERN 4: Flip (GatherElements on spatial axis)
# ═══════════════════════════════════════

def detect_flip(task):
    for axis, fn in [(2, np.flipud), (3, np.fliplr)]:
        ok = True
        for ex in task['train'] + task['test']:
            if not np.array_equal(fn(np.array(ex['input'])), np.array(ex['output'])):
                ok = False; break
        if ok:
            shapes = set()
            for ex in task['train'] + task['test']:
                shapes.add(len(ex['input']))
            hi = shapes.pop() if len(shapes)==1 else 30
            return axis, hi
    return None, None

def build_flip(axis, hi):
    idx = np.zeros((1, C, H, W), dtype=np.int64)
    if axis == 2:
        for r in range(hi):
            idx[0, :, r, :] = hi - 1 - r
    else:
        for ex in [load_task(1)]:
            break
    idx_init = numpy_helper.from_array(idx, 'idx')
    return mk([helper.make_node('GatherElements', ['input','idx'], ['output'], axis=axis)], [idx_init])

# ═══════════════════════════════════════
# PATTERN 5: Tile
# ═══════════════════════════════════════

def detect_tile(task):
    shapes = set()
    for ex in task['train'] + task['test']:
        shapes.add((len(ex['input']), len(ex['input'][0])))
    if len(shapes) != 1:
        return None
    ih, iw = shapes.pop()
    
    tiles = set()
    for ex in task['train'] + task['test']:
        out = ex['output']
        oh, ow = len(out), len(out[0])
        if oh % ih or ow % iw: return None
        rh, rw = oh // ih, ow // iw
        if rh < 2 and rw < 2: return None
        tiles.add((rh, rw))
        for r in range(oh):
            for c in range(ow):
                if ex['input'][r % ih][c % iw] != out[r][c]:
                    return None
    if len(tiles) != 1: return None
    return (ih, iw, tiles.pop()[0], tiles.pop()[1])

def build_tile(ih, iw, rh, rw):
    oh, ow = ih * rh, iw * rw
    st = numpy_helper.from_array(np.array([0,0,0,0], dtype=np.int64), 'st')
    en = numpy_helper.from_array(np.array([1,10,ih,iw], dtype=np.int64), 'en')
    rp = numpy_helper.from_array(np.array([1,1,rh,rw], dtype=np.int64), 'rp')
    
    nodes = [
        helper.make_node('Slice', ['input','st','en'], ['cr']),
        helper.make_node('Tile', ['cr','rp'], ['tl']),
    ]
    pad_h, pad_w = 30-oh, 30-ow
    if pad_h or pad_w:
        nodes.append(helper.make_node('Pad', ['tl'], ['output'], pads=[0,0,0,0,0,0,pad_h,pad_w], value=0.0))
    return mk(nodes, [st, en, rp])

# ═══════════════════════════════════════
# PATTERN 6: Upscale (Resize nearest)
# ═══════════════════════════════════════

def detect_upscale(task):
    shapes_in = set(); shapes_out = set()
    for ex in task['train'] + task['test']:
        shapes_in.add((len(ex['input']), len(ex['input'][0])))
        shapes_out.add((len(ex['output']), len(ex['output'][0])))
    if len(shapes_in) != 1 or len(shapes_out) != 1: return None
    hi, wi = shapes_in.pop(); ho, wo = shapes_out.pop()
    if ho % hi or wo % wi: return None
    sh, sw = ho // hi, wo // wi
    if sh < 2 and sw < 2: return None
    
    for ex in task['train'] + task['test']:
        inp, out = ex['input'], ex['output']
        for r in range(ho):
            for c in range(wo):
                if inp[r//sh][c//sw] != out[r][c]:
                    return None
    return (hi, wi, ho, wo, sh, sw)

def build_upscale(hi, wi, ho, wo, sh, sw):
    scales = numpy_helper.from_array(np.array([1.0, 1.0, float(sh), float(sw)], dtype=np.float32), 'scales')
    st = numpy_helper.from_array(np.array([0,0,0,0], dtype=np.int64), 'st')
    en = numpy_helper.from_array(np.array([1,10,hi,wi], dtype=np.int64), 'en')
    
    nodes = [
        helper.make_node('Slice', ['input','st','en'], ['sl']),
        helper.make_node('Resize', ['sl','scales'], ['rs'], mode='nearest'),
    ]
    pad_h, pad_w = 30-ho, 30-wo
    if pad_h or pad_w:
        nodes.append(helper.make_node('Pad', ['rs'], ['output'], pads=[0,0,0,0,0,0,pad_h,pad_w], value=0.0))
    return mk(nodes, [st, en, scales])

# ═══════════════════════════════════════
# PATTERN 7: Constant (always same output)
# ═══════════════════════════════════════

def detect_constant(task):
    ref = task['train'][0]['output']
    for ex in task['train'] + task['test']:
        if ex['output'] != ref:
            return None
    return ref

def build_constant(ref):
    const = np.zeros((1,10,30,30), dtype=np.float32)
    for r, row in enumerate(ref):
        for c, v in enumerate(row):
            if r < 30 and c < 30 and 0 <= v < 10:
                const[0, v, r, c] = 1.0
    cn = numpy_helper.from_array(const, 'c')
    # Multiply input by zero, add constant
    zero = numpy_helper.from_array(np.array(0.0, dtype=np.float32), 'z')
    nodes = [
        helper.make_node('Mul', ['input','z'], ['zd']),
        helper.make_node('ReduceSum', ['zd'], ['s'], axes=[1,2,3], keepdims=1),
        helper.make_node('Add', ['s','c'], ['output']),
    ]
    return mk(nodes, [cn, zero])

# ═══════════════════════════════════════
# COMPILER
# ═══════════════════════════════════════

def compile_task(tn):
    task = load_task(tn)
    
    # Try patterns in order of simplicity
    patterns = [
        ('transpose', lambda: (detect_transpose(task), build_transpose())),
        ('constant', lambda: ((c:=detect_constant(task)), build_constant(c)) if c else (False, None)),
        ('gather_remap', lambda: ((g:=detect_gather_remap(task)), build_gather_remap(*g) if g[0] is not None else None) if (g:=detect_gather_remap(task))[0] is not None else (None, None)),
        ('tile', lambda: ((t:=detect_tile(task)), build_tile(*t)) if t else (None, None)),
        ('upscale', lambda: ((u:=detect_upscale(task)), build_upscale(*u)) if u else (None, None)),
    ]
    
    for name, fn in patterns:
        try:
            detected, model = fn()
            if model is not None:
                return model, name
        except:
            pass
    
    # Try gather_remap differently  
    result = detect_gather_remap(task)
    if result[0] is not None:
        return build_gather_remap(*result), 'gather_remap'
    
    return None, None

# ═══════════════════════════════════════
# MAIN: Compile all 400, blend with Champions
# ═══════════════════════════════════════

if __name__ == '__main__':
    print("Zero-MACs Compiler - Full Run")
    print("="*60)
    
    compiled = 0
    better_than_champ = 0
    total_saved = 0
    results = []
    
    for tn in range(1, 401):
        model, label = compile_task(tn)
        
        if model is None:
            # Fall back to Champions
            champ_f = CHAMP_DIR / f"task{tn:03d}.onnx"
            if champ_f.exists():
                shutil.copy(str(champ_f), str(OUT_DIR / f"task{tn:03d}.onnx"))
            continue
        
        # Save compiled model
        out_path = OUT_DIR / f"task{tn:03d}.onnx"
        onnx.save(model, str(out_path))
        
        # Validate against arc-gen
        task = load_task(tn)
        if not validate_model(out_path, task):
            # Fall back to Champions
            champ_f = CHAMP_DIR / f"task{tn:03d}.onnx"
            if champ_f.exists():
                shutil.copy(str(champ_f), str(out_path))
            continue
        
        compiled += 1
        dsl_sz = out_path.stat().st_size
        champ_f = CHAMP_DIR / f"task{tn:03d}.onnx"
        champ_sz = champ_f.stat().st_size if champ_f.exists() else float('inf')
        
        if dsl_sz < champ_sz:
            better_than_champ += 1
            total_saved += champ_sz - dsl_sz
            print(f"  Task {tn:3d}: {label:15s} {dsl_sz:>6}B vs Champ {champ_sz:>8}B ✓ SAVED")
        else:
            # Use Champions instead (it's better)
            if champ_f.exists():
                shutil.copy(str(champ_f), str(out_path))
        results.append((tn, label, dsl_sz, champ_sz))
    
    print(f"\n{'='*60}")
    print(f"Compiled: {compiled}/400, Better than Champions: {better_than_champ}")
    print(f"Total bytes saved: {total_saved}")
    
    # Count labels
    from collections import Counter
    for lbl, cnt in Counter(r[1] for r in results).most_common():
        print(f"  {lbl}: {cnt}")
    
    # Package submission
    zip_path = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\submission.zip")
    with zipfile.ZipFile(str(zip_path), 'w', zipfile.ZIP_DEFLATED) as zf:
        for tn in range(1, 401):
            f = OUT_DIR / f"task{tn:03d}.onnx"
            if f.exists():
                zf.write(str(f), f"task{tn:03d}.onnx")
            else:
                champ_f = CHAMP_DIR / f"task{tn:03d}.onnx"
                if champ_f.exists():
                    zf.write(str(champ_f), f"task{tn:03d}.onnx")
    
    print(f"submission.zip: {os.path.getsize(str(zip_path))/1024:.0f} KB")
