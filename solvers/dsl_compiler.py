"""
ARC → Minimal ONNX DSL Compiler
Detects transform patterns and generates minimal ONNX graphs.
Phase 1: Color remap, geometric, pixel-local, tile/concat
"""
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from pathlib import Path
import json

C, H, W = 10, 30, 30
GRID = [1, C, H, W]
IR = 10
OPSET = [helper.make_opsetid("", 10)]

TASK_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\neurogolf-2026")
CHAMP_DIR = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\analyze_champions")

def mk(nodes, inits=None, output_name="output"):
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, GRID)
    y = helper.make_tensor_value_info(output_name, TensorProto.FLOAT, GRID)
    g = helper.make_graph(nodes, "g", [x], [y], initializer=inits or [])
    return helper.make_model(g, ir_version=IR, opset_imports=OPSET)

def load_task(tn):
    with open(TASK_DIR / f"task{tn:03d}.json") as f:
        return json.load(f)

# ═══════════════════════════════════════
# PATTERN DETECTORS
# ═══════════════════════════════════════

def detect_identity(task):
    """Input == Output for all examples."""
    for ex in task['train'] + task['test']:
        if ex['input'] != ex['output']:
            return False
    for ex in task.get('arc-gen', []):
        if ex['input'] != ex['output']:
            return False
    return True

def detect_color_remap(task):
    """Pure color remap: same shape, each input color maps to fixed output color."""
    cmap = {}
    for ex in task['train'] + task['test']:
        inp, out = ex['input'], ex['output']
        if len(inp) != len(out) or (inp and len(inp[0]) != len(out[0])):
            return None
        for r in range(len(inp)):
            for c in range(len(inp[r])):
                iv, ov = inp[r][c], out[r][c]
                if iv not in cmap:
                    cmap[iv] = ov
                elif cmap[iv] != ov:
                    return None
    # Verify on arc-gen
    for ex in task.get('arc-gen', []):
        inp, out = ex['input'], ex['output']
        for r in range(len(inp)):
            for c in range(len(inp[r])):
                if cmap.get(inp[r][c], inp[r][c]) != out[r][c]:
                    return None
    return cmap

def detect_transpose(task):
    """Matrix transpose."""
    for ex in task['train'] + task['test']:
        inp, out = ex['input'], ex['output']
        hi, wi = len(inp), len(inp[0])
        ho, wo = len(out), len(out[0])
        if hi != wo or wi != ho:
            return False
        for r in range(hi):
            for c in range(wi):
                if inp[r][c] != out[c][r]:
                    return False
    return True

def detect_flip(task):
    """Horizontal or vertical flip."""
    for axis, desc in [(2, 'vertical'), (3, 'horizontal')]:
        ok = True
        for ex in task['train'] + task['test']:
            inp, out = np.array(ex['input']), np.array(ex['output'])
            if axis == 3:
                flipped = np.fliplr(inp)
            else:
                flipped = np.flipud(inp)
            if not np.array_equal(flipped, out):
                ok = False; break
        if ok: return axis
    return None

def detect_pixel_local(task):
    """Each output pixel depends only on the corresponding input pixel color.
    But NOT a simple global color remap - local context matters."""
    # Already handled by color_remap if all same-shape and deterministic
    # This pattern catches tasks where the mapping depends on position
    shape = None
    for ex in task['train'] + task['test']:
        inp, out = ex['input'], ex['output']
        s = (len(inp), len(inp[0]))
        if shape is None:
            shape = s
        elif shape != s:
            return None
    
    hi, wi = shape
    # For each position (r,c), check if mapping is deterministic from input color
    pos_maps = {}
    for ex in task['train'] + task['test']:
        inp, out = ex['input'], ex['output']
        for r in range(len(out)):
            for c in range(len(out[r])):
                iv = inp[r][c] if r < len(inp) and c < len(inp[r]) else 0
                ov = out[r][c]
                key = (r, c, iv)
                if key not in pos_maps:
                    pos_maps[key] = ov
                elif pos_maps[key] != ov:
                    return None
    return pos_maps  # (r,c,iv) -> ov mapping

def detect_tile(task):
    """Input tiled to larger output."""
    shapes = set()
    for ex in task['train'] + task['test']:
        shapes.add((len(ex['input']), len(ex['input'][0])))
    if len(shapes) != 1:
        return None
    ih, iw = shapes.pop()
    
    for ex in task['train'] + task['test']:
        inp, out = ex['input'], ex['output']
        oh, ow = len(out), len(out[0])
        if oh % ih or ow % iw:
            return None
        rh, rw = oh // ih, ow // iw
        if rh < 2 and rw < 2:
            return None
        for r in range(oh):
            for c in range(ow):
                if inp[r % ih][c % iw] != out[r][c]:
                    return None
    return (ih, iw, oh // ih, ow // iw)

# ═══════════════════════════════════════
# ONNX BUILDERS
# ═══════════════════════════════════════

def build_identity():
    return mk([helper.make_node('Identity', ['input'], ['output'])])

def build_color_remap_onnx(cmap, hi, wi, ho, wo):
    """Gather on channel axis directly - no ArgMax/OneHot needed."""
    # Build gather indices for channel axis
    # Input: [1,10,30,30], gather on axis=1 with perm to remap channels
    perm = np.zeros(C, dtype=np.int64)
    for ic in range(C):
        perm[ic] = cmap.get(ic, ic)
    
    perm_init = numpy_helper.from_array(perm, 'perm')
    
    # Slice input to active spatial region first
    st = numpy_helper.from_array(np.array([0,0,0,0], dtype=np.int64), 'st')
    en = numpy_helper.from_array(np.array([1,10,hi,wi], dtype=np.int64), 'en')
    
    nodes = [
        helper.make_node('Slice', ['input','st','en'], ['sl']),
        helper.make_node('Gather', ['perm','sl'], ['go'], axis=1),  # channel gather
    ]
    
    pad_h, pad_w = 30 - ho, 30 - wo
    if pad_h or pad_w:
        nodes.append(helper.make_node('Pad', ['go'], ['output'], 
                      pads=[0,0,0,0,0,0,pad_h,pad_w], value=0.0))
    
    return mk(nodes, [st, en, perm_init])

def build_transpose_onnx():
    return mk([helper.make_node('Transpose', ['input'], ['output'], perm=[0,1,3,2])])

def build_flip_onnx(axis, hi, wi):
    """Flip using GatherElements."""
    idx = np.zeros((1, C, H, W), dtype=np.int64)
    if axis == 2:  # vertical
        for r in range(hi):
            idx[0, :, r, :] = hi - 1 - r
    else:  # horizontal
        for c in range(wi):
            idx[0, :, :, c] = wi - 1 - c
    
    # Only build indices for active region
    idx_init = numpy_helper.from_array(idx, 'idx')
    return mk([helper.make_node('GatherElements', ['input','idx'], ['output'], axis=axis)],
              [idx_init])

def build_pixel_local_onnx(pos_maps, hi, wi, ho, wo):
    """GatherElements-based pixel remapping."""
    # Build gather index for each output position
    # This is complex - use GatherND or a flat Gather
    # Simplify: if it's a position-dependent color lookup, use GatherElements on argmax'd input
    
    # First approach: ArgMax input, then GatherElements with precomputed index
    # For each output pixel (r,c), map to the appropriate input pixel index
    idx_gather = np.zeros((ho, wo), dtype=np.int64)  # mapping to input ArgMax value space
    
    # Need to build different index based on the mapping
    # This is fallback: use Champions model
    return None  # Will use Champions if too complex

def build_tile_onnx(ih, iw, rh, rw):
    """Input tiled to larger output using Tile + Pad."""
    oh, ow = ih * rh, iw * rw
    
    st = numpy_helper.from_array(np.array([0,0,0,0], dtype=np.int64), 'st')
    en = numpy_helper.from_array(np.array([1,10,ih,iw], dtype=np.int64), 'en')
    rp = numpy_helper.from_array(np.array([1,1,rh,rw], dtype=np.int64), 'rp')
    
    nodes = [
        helper.make_node('Slice', ['input','st','en'], ['cr']),
        helper.make_node('Tile', ['cr','rp'], ['tl']),
    ]
    
    pad_h, pad_w = 30 - oh, 30 - ow
    if pad_h or pad_w:
        nodes.append(helper.make_node('Pad', ['tl'], ['output'],
                      pads=[0,0,0,0,0,0,pad_h,pad_w], value=0.0))
    
    return mk(nodes, [st, en, rp])

# ═══════════════════════════════════════
# COMPILER
# ═══════════════════════════════════════

def compile_task(tn):
    """Try to compile task to minimal ONNX. Returns (model, label) or (None, None)."""
    task = load_task(tn)
    t0 = task['train'][0]
    hi, wi = len(t0['input']), len(t0['input'][0])
    ho, wo = len(t0['output']), len(t0['output'][0])
    
    # Pattern 1: Identity
    if detect_identity(task):
        return build_identity(), 'identity'
    
    # Pattern 2: Color remap
    cmap = detect_color_remap(task)
    if cmap is not None:
        return build_color_remap_onnx(cmap, hi, wi, ho, wo), 'color_remap'
    
    # Pattern 3: Transpose
    if detect_transpose(task):
        return build_transpose_onnx(), 'transpose'
    
    # Pattern 4: Flip
    flip_axis = detect_flip(task)
    if flip_axis is not None:
        return build_flip_onnx(flip_axis, hi, wi), 'flip'
    
    # Pattern 5: Tile
    tile_info = detect_tile(task)
    if tile_info is not None:
        ih, iw, rh, rw = tile_info
        return build_tile_onnx(ih, iw, rh, rw), 'tile'
    
    # Pattern 6: Upscale
    upscale_info = detect_upscale(task)
    if upscale_info is not None:
        hi, wi, ho, wo, sh, sw = upscale_info
        return build_upscale_onnx(hi, wi, ho, wo, sh, sw), 'upscale'
    
    return None, None

def detect_upscale(task):
    """Integer upscaling: each input pixel expands to sH×sW output block."""
    shapes_in = set(); shapes_out = set()
    for ex in task['train'] + task['test']:
        shapes_in.add((len(ex['input']), len(ex['input'][0])))
        shapes_out.add((len(ex['output']), len(ex['output'][0])))
    if len(shapes_in) != 1 or len(shapes_out) != 1:
        return None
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

def build_upscale_onnx(hi, wi, ho, wo, sh, sw):
    """Upscale via Resize (nearest)."""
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
# TEST
# ═══════════════════════════════════════
if __name__ == '__main__':
    import onnxruntime as ort
    
    print("DSL Compiler Test")
    print("="*50)
    
    compiled = 0
    savings = []
    for tn in range(1, 401):
        model, label = compile_task(tn)
        if model is None:
            continue
        
        dsl_path = f"_dsl_{tn:03d}.onnx"
        onnx.save(model, dsl_path)
        dsl_size = Path(dsl_path).stat().st_size
        
        champ_f = CHAMP_DIR / f"task{tn:03d}.onnx"
        champ_size = champ_f.stat().st_size if champ_f.exists() else float('inf')
        
        saved = champ_size - dsl_size
        compiled += 1
        savings.append((tn, label, dsl_size, champ_size, saved))
        
        if saved > 0:
            print(f"Task {tn:3d}: {label:15s} DSL={dsl_size:>6}B, Champ={champ_size:>8}B, SAVED={saved:>+8}B ✓")
        elif tn <= 50:
            print(f"Task {tn:3d}: {label:15s} DSL={dsl_size:>6}B, Champ={champ_size:>8}B, saved={saved:>+8}B")
        
        Path(dsl_path).unlink()
    
    total_saved = sum(s[4] for s in savings)
    total_better = sum(1 for s in savings if s[4] > 0)
    print(f"\nCompiled {compiled}/400 tasks")
    print(f"{total_better} are better than Champions, total bytes saved: {total_saved}")
    
    # Score impact estimate
    from collections import Counter
    for label, count in Counter(s[1] for s in savings).most_common():
        better = sum(1 for s in savings if s[1]==label and s[4]>0)
        saved_bytes = sum(s[4] for s in savings if s[1]==label and s[4]>0)
        print(f"  {label}: {count} compiled, {better} better, {saved_bytes/1024:.0f} KB saved")
