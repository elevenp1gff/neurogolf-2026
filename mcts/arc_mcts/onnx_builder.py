"""
ONNX Graph Builder and Action Registry for MCTS.
Supports 29 ONNX operation types for ARC grid manipulation.
"""
import copy, hashlib, json, numpy as np
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple
import onnx, onnxruntime as ort
from onnx import TensorProto, checker, helper, numpy_helper, shape_inference

class OpType(IntEnum):
    TRANSPOSE=0; SLICE=1; PAD=2; GATHER=3; REDUCE_MAX=4; REDUCE_MIN=5
    REDUCE_SUM=6; ARGMAX=7; ADD=8; SUB=9; MUL=10; EQUAL=11; WHERE=12
    CAST_FLOAT=13; CAST_INT64=14; CONCAT_SELF=15; UNSQUEEZE=16; SQUEEZE=17
    RESHAPE=18; TILE=19; ABS=20; NEG=21; IDENTITY=22; NOT_EQUAL=23
    GREATER=24; LESS=25; CLIP=26; RELU=27; CONSTANT_OF_SHAPE=28

@dataclass
class ONNXAction:
    op_type: OpType
    params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    def __hash__(self): return hash((self.op_type, json.dumps(self.params, sort_keys=True)))
    def __eq__(self, other):
        if not isinstance(other, ONNXAction): return False
        return self.op_type == other.op_type and self.params == other.params

def make_tensor(name, dtype, dims, vals):
    if dtype == TensorProto.FLOAT:
        arr = np.array(vals, dtype=np.float32)
    elif dtype == TensorProto.INT64:
        arr = np.array(vals, dtype=np.int64)
    else:
        arr = np.array(vals)
    return numpy_helper.from_array(arr, name=name)

class ActionRegistry:
    SLICE_AMOUNTS = [1,2,3,5,10,15]
    PAD_AMOUNTS = [1,2,3,5]
    TILE_REPEATS = [2,3]
    
    def __init__(self, max_actions_per_type=8):
        self.max_actions_per_type = max_actions_per_type
    
    def get_valid_actions(self, shape, dtype=TensorProto.FLOAT, include_expensive=True):
        actions = []
        # Ensure shape is flat list of ints
        flat_shape = []
        for s in shape:
            if isinstance(s, (list, tuple)):
                flat_shape.extend(s)
            else:
                flat_shape.append(int(s))
        shape = flat_shape
        ndim = len(shape)
        # TRANSPOSE
        if ndim == 4:
            for perm in [[0,1,3,2],[0,2,1,3],[0,3,2,1]]:
                actions.append(ONNXAction(OpType.TRANSPOSE, {"perm":perm}, f"Transpose({perm})"))
        elif ndim == 3:
            for perm in [[0,2,1],[1,0,2]]:
                actions.append(ONNXAction(OpType.TRANSPOSE, {"perm":perm}, f"Transpose({perm})"))
        elif ndim == 2:
            actions.append(ONNXAction(OpType.TRANSPOSE, {"perm":[1,0]}, "Transpose([1,0])"))
        # SLICE
        for ax in range(ndim):
            dim = shape[ax]
            if dim <= 1: continue
            for amt in self.SLICE_AMOUNTS:
                if amt < dim:
                    actions.append(ONNXAction(OpType.SLICE, {"starts":[0],"ends":[amt],"axes":[ax]}, f"Slice({ax},0:{amt})"))
                    actions.append(ONNXAction(OpType.SLICE, {"starts":[dim-amt],"ends":[dim],"axes":[ax]}, f"Slice({ax},{dim-amt}:{dim})"))
        # PAD, GATHER, REDUCE, ARGMAX...
        for ax in range(ndim):
            for idx in range(min(shape[ax], 10)):
                actions.append(ONNXAction(OpType.GATHER, {"axis":ax,"index":idx}, f"Gather({ax},{idx})"))
        for op_t in [OpType.REDUCE_MAX, OpType.REDUCE_MIN, OpType.REDUCE_SUM]:
            for ax in range(ndim):
                if shape[ax] > 1:
                    actions.append(ONNXAction(op_t, {"axes":[ax],"keepdims":1}, f"{op_t.name}({ax})"))
                    actions.append(ONNXAction(op_t, {"axes":[ax],"keepdims":0}, f"{op_t.name}({ax},squeeze)"))
        for ax in range(ndim):
            if shape[ax] > 1:
                actions.append(ONNXAction(OpType.ARGMAX, {"axis":ax,"keepdims":1}, f"ArgMax({ax})"))
        # Elementwise
        actions.append(ONNXAction(OpType.ABS, {}, "Abs"))
        actions.append(ONNXAction(OpType.NEG, {}, "Neg"))
        if dtype == TensorProto.FLOAT: actions.append(ONNXAction(OpType.RELU, {}, "Relu"))
        for sv in [0.0, 1.0, 2.0, 0.5, -1.0]:
            actions.append(ONNXAction(OpType.ADD, {"scalar":sv}, f"Add({sv})"))
            actions.append(ONNXAction(OpType.SUB, {"scalar":sv}, f"Sub({sv})"))
            if sv != 0.0: actions.append(ONNXAction(OpType.MUL, {"scalar":sv}, f"Mul({sv})"))
        for sv in range(10):
            actions.append(ONNXAction(OpType.EQUAL, {"scalar":float(sv)}, f"Equal({sv})"))
            actions.append(ONNXAction(OpType.GREATER, {"scalar":float(sv)}, f"Greater({sv})"))
        # CAST, UNSQUEEZE, SQUEEZE, CONCAT_SELF, TILE, IDENTITY
        if dtype != TensorProto.FLOAT: actions.append(ONNXAction(OpType.CAST_FLOAT, {}, "Cast(float)"))
        if dtype != TensorProto.INT64: actions.append(ONNXAction(OpType.CAST_INT64, {}, "Cast(int64)"))
        for ax in range(ndim+1): actions.append(ONNXAction(OpType.UNSQUEEZE, {"axis":ax}, f"Unsqueeze({ax})"))
        for ax in range(ndim):
            if shape[ax] == 1: actions.append(ONNXAction(OpType.SQUEEZE, {"axis":ax}, f"Squeeze({ax})"))
        for ax in range(ndim): actions.append(ONNXAction(OpType.CONCAT_SELF, {"axis":ax}, f"ConcatSelf({ax})"))
        for ax in range(ndim):
            for rep in self.TILE_REPEATS:
                repeats = [1]*ndim; repeats[ax] = rep
                actions.append(ONNXAction(OpType.TILE, {"repeats":repeats}, f"Tile({ax},{rep})"))
        actions.append(ONNXAction(OpType.IDENTITY, {}, "Identity"))
        return actions

class ONNXGraphBuilder:
    def __init__(self, input_name="X", input_shape=(1,10,30,30), input_dtype=TensorProto.FLOAT, opset=18):
        self.opset = opset
        self.input_name = input_name
        self.input_shape = list(input_shape)
        self.input_dtype = input_dtype
        self.input_info = helper.make_tensor_value_info(input_name, input_dtype, list(input_shape))
        self.nodes = []
        self.initializers = []
        self.action_history = []
        self._current_output = input_name
        self._current_shape = list(input_shape)
        self._current_dtype = input_dtype
        self._counter = 0
        self._session_cache = None
        self._dirty = True
    
    def _uid(self, tag="t"):
        self._counter += 1
        return f"{tag}_{self._counter}"
    
    @property
    def current_output(self): return self._current_output
    @property
    def current_shape(self): return self._current_shape.copy()
    @property
    def current_dtype(self): return self._current_dtype
    @property
    def depth(self): return len(self.nodes)
    
    def apply_action(self, action):
        backup = (len(self.nodes), len(self.initializers), len(self.action_history), self._current_output, self._current_shape.copy(), self._current_dtype, self._counter)
        try:
            self._apply(action)
            self._dirty = True
            self.action_history.append(action)
            return True
        except:
            self.nodes = self.nodes[:backup[0]]
            self.initializers = self.initializers[:backup[1]]
            self.action_history = self.action_history[:backup[2]]
            self._current_output = backup[3]
            self._current_shape = backup[4]
            self._current_dtype = backup[5]
            self._counter = backup[6]
            return False
    
    def _apply(self, action):
        op, p = action.op_type, action.params
        if op == OpType.GATHER:
            axis, index = p["axis"], p["index"]
            iname = self._uid("gidx")
            self.initializers.append(make_tensor(iname, TensorProto.INT64, [], [index]))
            out = self._uid("g")
            self.nodes.append(helper.make_node("Gather", [self._current_output, iname], [out], axis=axis))
            self._current_shape = [d for i,d in enumerate(self._current_shape) if i != axis]
            self._current_output = out
            return
        elif op == OpType.TRANSPOSE:
            perm = p["perm"]
            out = self._uid("t")
            self.nodes.append(helper.make_node("Transpose", [self._current_output], [out], perm=perm))
            self._current_shape = [self._current_shape[i] for i in perm]
            self._current_output = out
            return
        elif op == OpType.SLICE:
            starts, ends, axes = p["starts"], p["ends"], p["axes"]
            sn = self._uid("ss"); en = self._uid("se"); an = self._uid("sa")
            self.initializers.append(make_tensor(sn, TensorProto.INT64, [len(starts)], starts))
            self.initializers.append(make_tensor(en, TensorProto.INT64, [len(ends)], ends))
            self.initializers.append(make_tensor(an, TensorProto.INT64, [len(axes)], axes))
            out = self._uid("s")
            self.nodes.append(helper.make_node("Slice", [self._current_output, sn, en, an], [out]))
            new_shape = self._current_shape[:]
            for ax,s,e in zip(axes, starts, ends):
                new_shape[ax] = min(e, self._current_shape[ax]) - max(s, 0)
            self._current_shape = new_shape
            self._current_output = out
            return
        elif op == OpType.PAD:
            pads = p["pads"]
            pn = self._uid("pads")
            self.initializers.append(make_tensor(pn, TensorProto.INT64, [len(pads)], pads))
            inputs = [self._current_output, pn]
            if p.get("mode","constant") == "constant":
                cv = self._uid("cv")
                self.initializers.append(make_tensor(cv, TensorProto.FLOAT, [1], [p.get("value",0.0)]))
                inputs.append(cv)
            out = self._uid("p")
            self.nodes.append(helper.make_node("Pad", inputs, [out], mode=p.get("mode","constant")))
            nd = len(self._current_shape)
            self._current_shape = [self._current_shape[i] + pads[i] + pads[i+nd] for i in range(nd)]
            self._current_output = out
            return
        elif op in (OpType.REDUCE_MAX, OpType.REDUCE_MIN, OpType.REDUCE_SUM):
            oname = {OpType.REDUCE_MAX:"ReduceMax", OpType.REDUCE_MIN:"ReduceMin", OpType.REDUCE_SUM:"ReduceSum"}[op]
            axes, keepdims = p["axes"], p.get("keepdims",1)
            an = self._uid("rax")
            self.initializers.append(make_tensor(an, TensorProto.INT64, [len(axes)], axes))
            out = self._uid("r")
            self.nodes.append(helper.make_node(oname, [self._current_output, an], [out], keepdims=keepdims))
            if keepdims:
                self._current_shape = [1 if i in axes else d for i,d in enumerate(self._current_shape)]
            else:
                self._current_shape = [d for i,d in enumerate(self._current_shape) if i not in axes]
            self._current_output = out
            return
        elif op == OpType.ARGMAX:
            axis, keepdims = p["axis"], p.get("keepdims",1)
            out = self._uid("am")
            self.nodes.append(helper.make_node("ArgMax", [self._current_output], [out], axis=axis, keepdims=keepdims))
            if keepdims:
                self._current_shape = [1 if i==axis else d for i,d in enumerate(self._current_shape)]
            else:
                self._current_shape = [d for i,d in enumerate(self._current_shape) if i!=axis]
            self._current_dtype = TensorProto.INT64
            self._current_output = out
            return
        elif op in (OpType.ADD, OpType.SUB, OpType.MUL):
            oname = {OpType.ADD:"Add", OpType.SUB:"Sub", OpType.MUL:"Mul"}[op]
            sv = p["scalar"]
            sn = self._uid("sc")
            dt = TensorProto.FLOAT if self._current_dtype == TensorProto.FLOAT else TensorProto.INT64
            self.initializers.append(make_tensor(sn, dt, [1], [sv]))
            out = self._uid(oname.lower())
            self.nodes.append(helper.make_node(oname, [self._current_output, sn], [out]))
            self._current_output = out
            return
        elif op == OpType.ABS:
            out = self._uid("abs")
            self.nodes.append(helper.make_node("Abs", [self._current_output], [out]))
            self._current_output = out
            return
        elif op == OpType.NEG:
            out = self._uid("neg")
            self.nodes.append(helper.make_node("Neg", [self._current_output], [out]))
            self._current_output = out
            return
        elif op == OpType.RELU:
            out = self._uid("relu")
            self.nodes.append(helper.make_node("Relu", [self._current_output], [out]))
            self._current_output = out
            return
        elif op in (OpType.EQUAL, OpType.GREATER, OpType.LESS):
            oname = {OpType.EQUAL:"Equal", OpType.GREATER:"Greater", OpType.LESS:"Less"}[op]
            sv = p["scalar"]
            sn = self._uid("cmpv")
            dt = TensorProto.FLOAT if self._current_dtype == TensorProto.FLOAT else TensorProto.INT64
            self.initializers.append(make_tensor(sn, dt, [1], [sv]))
            out = self._uid("cmp")
            self.nodes.append(helper.make_node(oname, [self._current_output, sn], [out]))
            self._current_dtype = TensorProto.BOOL
            self._current_output = out
            return
        elif op == OpType.CAST_FLOAT:
            out = self._uid("cf")
            self.nodes.append(helper.make_node("Cast", [self._current_output], [out], to=TensorProto.FLOAT))
            self._current_dtype = TensorProto.FLOAT
            self._current_output = out
            return
        elif op == OpType.CAST_INT64:
            out = self._uid("ci")
            self.nodes.append(helper.make_node("Cast", [self._current_output], [out], to=TensorProto.INT64))
            self._current_dtype = TensorProto.INT64
            self._current_output = out
            return
        elif op == OpType.IDENTITY:
            out = self._uid("id")
            self.nodes.append(helper.make_node("Identity", [self._current_output], [out]))
            self._current_output = out
            return
        elif op == OpType.UNSQUEEZE:
            ax = p["axis"]
            an = self._uid("ua")
            self.initializers.append(make_tensor(an, TensorProto.INT64, [1], [ax]))
            out = self._uid("us")
            self.nodes.append(helper.make_node("Unsqueeze", [self._current_output, an], [out]))
            self._current_shape.insert(ax, 1)
            self._current_output = out
            return
        elif op == OpType.SQUEEZE:
            ax = p["axis"]
            an = self._uid("sa")
            self.initializers.append(make_tensor(an, TensorProto.INT64, [1], [ax]))
            out = self._uid("sq")
            self.nodes.append(helper.make_node("Squeeze", [self._current_output, an], [out]))
            self._current_shape.pop(ax)
            self._current_output = out
            return
        elif op == OpType.CONCAT_SELF:
            ax = p["axis"]
            out = self._uid("cc")
            self.nodes.append(helper.make_node("Concat", [self._current_output, self._current_output], [out], axis=ax))
            self._current_shape[ax] *= 2
            self._current_output = out
            return
        elif op == OpType.TILE:
            reps = p["repeats"]
            rn = self._uid("tr")
            self.initializers.append(make_tensor(rn, TensorProto.INT64, [len(reps)], reps))
            out = self._uid("tl")
            self.nodes.append(helper.make_node("Tile", [self._current_output, rn], [out]))
            self._current_shape = [d*r for d,r in zip(self._current_shape, reps)]
            self._current_output = out
            return
        elif op == OpType.RESHAPE:
            ns = p["shape"]
            sn = self._uid("rs")
            self.initializers.append(make_tensor(sn, TensorProto.INT64, [len(ns)], ns))
            out = self._uid("rh")
            self.nodes.append(helper.make_node("Reshape", [self._current_output, sn], [out]))
            self._current_shape = list(ns)
            self._current_output = out
            return
        elif op == OpType.WHERE:
            tv = p.get("true_val", 1.0); fv = p.get("false_val", 0.0)
            tn = self._uid("tv"); fn = self._uid("fv")
            self.initializers.append(make_tensor(tn, TensorProto.FLOAT, [1], [tv]))
            self.initializers.append(make_tensor(fn, TensorProto.FLOAT, [1], [fv]))
            out = self._uid("wh")
            self.nodes.append(helper.make_node("Where", [self._current_output, tn, fn], [out]))
            self._current_dtype = TensorProto.FLOAT
            self._current_output = out
            return
        elif op == OpType.CLIP:
            mn, mx = p.get("min",0.0), p.get("max",9.0)
            mn_n = self._uid("cmn"); mx_n = self._uid("cmx")
            self.initializers.append(make_tensor(mn_n, TensorProto.FLOAT, [1], [mn]))
            self.initializers.append(make_tensor(mx_n, TensorProto.FLOAT, [1], [mx]))
            out = self._uid("cl")
            self.nodes.append(helper.make_node("Clip", [self._current_output, mn_n, mx_n], [out]))
            self._current_output = out
            return
        raise ValueError(f"Unknown op_type: {op}")
    
    def compile(self):
        out_info = helper.make_tensor_value_info(self._current_output, self._current_dtype, [None]*len(self._current_shape))
        graph = helper.make_graph(self.nodes, "arc_graph", [self.input_info], [out_info], self.initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", self.opset)])
        model.ir_version = 9
        return model
    
    def get_session(self):
        if self._dirty or self._session_cache is None:
            model = self.compile()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self._session_cache = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])
        return self._session_cache
    
    def execute(self, input_tensor):
        if len(self.nodes) == 0: return input_tensor.copy()
        return self.get_session().run(None, {self.input_name: input_tensor})[0]
    
    def execute_safe(self, input_tensor):
        try: return self.execute(input_tensor)
        except: return None
    
    def snapshot(self):
        return {"nodes":[n for n in self.nodes], "inits":[t for t in self.initializers], "actions":[a for a in self.action_history], "output":self._current_output, "shape":self._current_shape.copy(), "dtype":self._current_dtype, "counter":self._counter}
    
    def clone(self):
        new = ONNXGraphBuilder(self.input_name, tuple(self.input_shape), self.input_dtype, self.opset)
        snap = self.snapshot()
        new.nodes = snap["nodes"]
        new.initializers = snap["inits"]
        new.action_history = snap["actions"]
        new._current_output = snap["output"]
        new._current_shape = snap["shape"]
        new._current_dtype = snap["dtype"]
        new._counter = snap["counter"]
        return new
