"""
Hand-written ONNX MACs calculator. No onnx-tool, no segfaults.
Covers all common op types. Returns {total_macs, total_params, total_memory}.
"""
import onnx, numpy as np
from onnx import shape_inference, TensorProto
from pathlib import Path
from collections import defaultdict

# MACs per op type (element-wise = multiply-add counts)
# For ops with no arithmetic: MACs = 0

OP_MACS = {
    # Zero-MACs (data movement only)
    'Gather': 0, 'GatherElements': 0, 'GatherND': 0,
    'Transpose': 0, 'Reshape': 0, 'Squeeze': 0, 'Unsqueeze': 0,
    'Slice': 0, 'Concat': 0, 'Split': 0,
    'Cast': 0, 'Identity': 0,
    'Tile': 0, 'Expand': 0,
    'Pad': 0, 'Constant': 0, 'ConstantOfShape': 0,
    'Shape': 0, 'Size': 0, 'Flatten': 0,
    
    # Element-wise (1 MAC per output element)
    'Add': 1, 'Sub': 1, 'Mul': 1, 'Div': 1,
    'Abs': 1, 'Neg': 1, 'Relu': 1, 'Sigmoid': 1, 'Tanh': 1,
    'Clip': 1, 'LeakyRelu': 1,
    'And': 1, 'Or': 1, 'Xor': 1, 'Not': 1,
    'Equal': 1, 'Greater': 1, 'Less': 1,
    'GreaterOrEqual': 1, 'LessOrEqual': 1,
    
    # Reduction (count input elements as MACs)
    'ReduceSum': 1, 'ReduceMax': 1, 'ReduceMin': 1, 'ReduceMean': 1,
    'ReduceProd': 1,
    
    # Special
    'ArgMax': 0, 'ArgMin': 0,  # comparison but no multiply-add
    'Where': 0,  # selection, no arithmetic
    'OneHot': 0,
    'TopK': 0,  # sorting only
    'Max': 1, 'Min': 1, 'Mean': 1, 'Sum': 1,  # element-wise variants
    'Pow': 1, 'Sqrt': 1, 'Exp': 1, 'Log': 1,
    'Erf': 1,
    'Sign': 0,
    'Floor': 0, 'Ceil': 0, 'Round': 0,
    'Mod': 1,
    'CumSum': 1,  # cumulative sum
    'Softmax': 3,  # exp + sum + div
    'LogSoftmax': 3,
    'Hardmax': 0,
    
    # Default for unknown ops
}

def get_shape(shape_proto):
    """Extract shape from ONNX shape proto."""
    if shape_proto is None:
        return None
    dims = []
    for d in shape_proto.dim:
        if d.dim_value > 0:
            dims.append(d.dim_value)
        elif d.dim_param:
            return None  # dynamic shape
        else:
            return None
    return dims

def prod(seq):
    p = 1
    for x in seq: p *= x
    return p

def compute_model_macs(model_path):
    """Compute total MACs, params, memory for an ONNX model."""
    model = onnx.load(str(model_path))
    
    # Shape inference
    try:
        model = shape_inference.infer_shapes(model)
    except:
        pass
    
    # Collect shapes
    shapes = {}
    # Input shapes
    for inp in model.graph.input:
        s = get_shape(inp.type.tensor_type.shape)
        if s: shapes[inp.name] = s
    
    # Initializer shapes (constants)
    for init in model.graph.initializer:
        shapes[init.name] = list(init.dims)
    
    # Value info shapes
    for vi in model.graph.value_info:
        s = get_shape(vi.type.tensor_type.shape)
        if s: shapes[vi.name] = s
    
    # Output shapes
    for out in model.graph.output:
        s = get_shape(out.type.tensor_type.shape)
        if s: shapes[out.name] = s
    
    total_macs = 0
    total_params = 0
    peak_memory = 0
    current_memory = 0
    
    # Track memory per tensor
    tensor_memory = {}
    
    # Input memory
    for inp in model.graph.input:
        if inp.name in shapes:
            mem = prod(shapes[inp.name]) * 4  # float32
            tensor_memory[inp.name] = mem
            current_memory += mem
            peak_memory = max(peak_memory, current_memory)
    
    # Initializer memory → counts as params
    for init in model.graph.initializer:
        p = prod(init.dims)
        total_params += p
        if init.name in shapes:
            tensor_memory[init.name] = p * 4
            current_memory += p * 4
            peak_memory = max(peak_memory, current_memory)
    
    # Process nodes
    for node in model.graph.node:
        op = node.op_type
        
        # Get input shapes
        in_shapes = []
        for inp_name in node.input:
            if inp_name in shapes:
                in_shapes.append(shapes[inp_name])
        
        # Compute output shape
        out_shape = None
        if op == 'Conv':
            # Conv(input, weight, bias?)
            if len(in_shapes) >= 2:
                x_shape = in_shapes[0]  # N, C_in, H, W
                w_shape = in_shapes[1]  # C_out, C_in/groups, kH, kW
                if len(x_shape) == 4 and len(w_shape) == 4:
                    # Get kernel_shape, pads, strides, dilations from attributes
                    kernel_shape = None
                    pads = [0,0,0,0]
                    strides = [1,1]
                    dilations = [1,1]
                    group = 1
                    for attr in node.attribute:
                        if attr.name == 'kernel_shape': kernel_shape = list(attr.ints)
                        elif attr.name == 'pads': pads = list(attr.ints)
                        elif attr.name == 'strides': strides = list(attr.ints)
                        elif attr.name == 'dilations': dilations = list(attr.ints)
                        elif attr.name == 'group': group = attr.i
                    
                    if kernel_shape is None:
                        kernel_shape = [w_shape[2], w_shape[3]]
                    
                    H_out = (x_shape[2] + pads[0] + pads[2] - dilations[0]*(kernel_shape[0]-1) - 1) // strides[0] + 1
                    W_out = (x_shape[3] + pads[1] + pads[3] - dilations[1]*(kernel_shape[1]-1) - 1) // strides[1] + 1
                    out_shape = [x_shape[0], w_shape[0], H_out, W_out]
                    
                    # MACs = N * C_out * (C_in/group) * kH * kW * H_out * W_out
                    macs = x_shape[0] * w_shape[0] * (x_shape[1] // group) * kernel_shape[0] * kernel_shape[1] * H_out * W_out
                    total_macs += macs
        
        elif op == 'ConvTranspose':
            if len(in_shapes) >= 2:
                x_shape = in_shapes[0]
                w_shape = in_shapes[1]
                if len(x_shape) == 4 and len(w_shape) == 4:
                    out_shape = [x_shape[0], w_shape[1] * (1 if len(w_shape)<=3 else 1), 
                                x_shape[2] * 2, x_shape[3] * 2]  # rough estimate
                    macs = prod(out_shape) * w_shape[0] * w_shape[2] * w_shape[3]
                    total_macs += macs
        
        elif op == 'MatMul':
            if len(in_shapes) >= 2:
                a, b = in_shapes[0], in_shapes[1]
                if len(a) >= 2 and len(b) >= 2 and len(a) > 0 and len(b) > 0:
                    out_shape = a[:-1] + [b[-1]]
                    macs = prod(out_shape) * a[-1]
                    total_macs += macs
        
        elif op in OP_MACS:
            factor = OP_MACS[op]
            if in_shapes:
                s = in_shapes[0]
                if factor > 0:
                    macs = prod(s) * factor
                    total_macs += macs
                out_shape = s  # element-wise preserves shape
            else:
                out_shape = [1]  # fallback
        
        elif op == 'Resize':
            if in_shapes:
                out_shape = in_shapes[0]  # rough: same shape
        elif op == 'MaxPool' or op == 'AveragePool':
            if in_shapes and len(in_shapes[0]) == 4:
                s = in_shapes[0]
                kernel = [2,2]
                strides = [2,2]
                for attr in node.attribute:
                    if attr.name == 'kernel_shape': kernel = list(attr.ints)
                    elif attr.name == 'strides': strides = list(attr.ints)
                out_shape = [s[0], s[1], 
                            (s[2]-kernel[0])//strides[0]+1,
                            (s[3]-kernel[1])//strides[1]+1]
                if op == 'AveragePool':
                    total_macs += prod(out_shape)  # ~1 MAC per output element
        
        elif op == 'GlobalMaxPool' or op == 'GlobalAveragePool':
            if in_shapes and len(in_shapes[0]) == 4:
                s = in_shapes[0]
                out_shape = [s[0], s[1], 1, 1]
                if op == 'GlobalAveragePool':
                    total_macs += s[0] * s[1] * s[2] * s[3]
        
        elif op == 'Einsum':
            # Rough estimate: treat as MatMul
            if in_shapes:
                s = in_shapes[0]
                macs = prod(s) * 10  # conservative
                total_macs += macs
                out_shape = s
        
        elif op == 'ScatterND' or op == 'ScatterElements':
            if in_shapes:
                out_shape = in_shapes[0]  # output shape matches data input
        
        elif op == 'GridSample':
            if in_shapes and len(in_shapes[0]) == 4:
                out_shape = in_shapes[0]
                total_macs += prod(out_shape) * 4  # bilinear interpolation
        
        elif op == 'Col2Im':
            if in_shapes:
                out_shape = in_shapes[0]
        
        elif op == 'QLinearMatMul':
            if in_shapes and len(in_shapes) >= 2:
                a, b = in_shapes[0], in_shapes[1]
                if len(a) >= 2 and len(b) >= 2 and len(a) > 0 and len(b) > 0:
                    out_shape = a[:-1] + [b[-1]]
                    macs = prod(out_shape) * a[-1]
                    total_macs += macs
        
        else:
            # Unknown op - try to infer shape from first input
            if in_shapes:
                out_shape = in_shapes[0]
            else:
                out_shape = [1]
        
        # Register output shape
        for out_name in node.output:
            if out_shape:
                shapes[out_name] = out_shape
                mem = prod(out_shape) * 4
                tensor_memory[out_name] = mem
                current_memory += mem
                peak_memory = max(peak_memory, current_memory)
    
    # Memory = peak usage (rough)
    memory = peak_memory
    
    return {
        'macs': int(total_macs),
        'params': int(total_params),
        'memory': int(memory),
        'cost_kaggle': int(total_macs + total_params + memory)
    }

# Test
if __name__ == '__main__':
    from pathlib import Path
    CHAMP = Path(r"C:\Users\eleve\Desktop\OH-WorkSpace\kaggle高尔夫锦标赛\analyze_champions")
    
    print("Testing MACs calculator on sample tasks...")
    total_est = 0
    for tn in [16, 209, 2, 53, 179, 337]:
        f = CHAMP / f"task{tn:03d}.onnx"
        r = compute_model_macs(f)
        score = max(1.0, 25.0 - np.log(max(1, r['cost_kaggle'])))
        total_est += score
        print(f"  Task {tn:3d}: MACs={r['macs']:>12,} Params={r['params']:>8,} Mem={r['memory']:>10,} Cost={r['cost_kaggle']:>14,} Score={score:.2f}")
    
    # Bulk estimate
    print(f"\nBulk estimate on all 400...")
    scores = []
    for tn in range(1, 401):
        f = CHAMP / f"task{tn:03d}.onnx"
        if f.exists():
            try:
                r = compute_model_macs(f)
                scores.append(max(1.0, 25.0 - np.log(max(1, r['cost_kaggle']))))
            except:
                scores.append(1.0)
    print(f"  Estimated total: {sum(scores):.1f} (Kaggle actual: 6110.98)")
