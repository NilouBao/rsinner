"""Admission and exact tensor fingerprints from the local safety branch (15c8f21).

Checks for trusted candidates only. This is not a Python sandbox.
"""
import ast
import hashlib
from .runtime import encode, identity


class Rejected(RuntimeError):
    """Known, reversible rejection. Ambiguous delivery must use ConnectionError instead."""


def static_check(name, spec):
    """Conservative source-only admission. No import, exec or factory before the gate."""
    def reject(why):
        raise Rejected(f"{name}: {why}")

    try:
        tree = ast.parse(spec["source"], filename=f"<slot:{name}>")
        compile(tree, f"<slot:{name}>", "exec")
    except (ValueError, SyntaxError) as exc:
        reject(f"syntax: {exc}")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "build":
        reject("only def build(deps) is allowed, no mutable module state")
    build = tree.body[0]
    params = build.args.posonlyargs + build.args.args
    if len(params) != 1 or build.args.kwonlyargs or build.args.vararg or build.args.kwarg:
        reject("factory signature must be build(deps)")
    dep = params[0].arg
    literals = set()
    for node in ast.walk(build):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == dep:
            if not isinstance(node.slice, ast.Constant) or type(node.slice.value) is not str:
                reject("dynamic dependency")
            if node.slice.value not in spec["deps"]:
                reject(f"undeclared dependency {node.slice.value}")
            literals.add(node.value)
    forbidden = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.Delete,
                 ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom, ast.AugAssign,
                 ast.NamedExpr, ast.With, ast.AsyncWith)
    calls = {"all_reduce", "all_gather", "all_to_all", "all_to_all_single", "reduce_scatter",
             "all_gather_into_tensor", "broadcast", "barrier", "send", "recv", "distributed",
             "process_group", "collective_rpc", "load_state_dict", "state_dict", "register_buffer",
             "register_parameter", "weight", "data", "storage", "untyped_storage", "parameters",
             "named_parameters", "kv_cache", "graph_pool_handle", "set_device", "set_stream",
             "append", "extend", "update", "clear", "pop", "remove", "setdefault", "insert"}
    for node in ast.walk(build):
        if isinstance(node, forbidden):
            reject(f"{type(node).__name__} requires isolation")
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            if getattr(node, "decorator_list", []) or getattr(node, "returns", None):
                reject("decorators and executable annotations are not supported")
            for default in node.args.defaults + node.args.kw_defaults:
                if default is not None and not isinstance(default, ast.Constant):
                    reject("mutable or computed default")
        if isinstance(node, ast.arg) and node.annotation:
            reject("executable annotations are not supported")
        if isinstance(node, ast.Name):
            if node.id == dep and node not in literals:
                reject("dependencies require literal subscripts")
            if node.id.startswith("__") or node.id in {
                "open", "exec", "eval", "compile", "globals", "locals", "vars", "setattr",
                "delattr", "getattr", "breakpoint", "memoryview", "builtins", "input"
            }:
                reject(f"dynamic access {node.id}")
        if isinstance(node, (ast.Attribute, ast.Subscript)) and not isinstance(node.ctx, ast.Load):
            reject("write to shared object or tensor")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("_") or node.attr in calls:
                reject(f"resource or in-place operation {node.attr} requires isolation")
        if isinstance(node, ast.Call) and any(k.arg == "out" for k in node.keywords):
            reject("output alias requires isolation")
    # Reject captured state created once in build. Local temporaries in the invoked function are fine.
    for stmt in build.body:
        if isinstance(stmt, (ast.FunctionDef, ast.Return, ast.Raise)):
            continue
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, (ast.Constant, ast.Subscript, ast.Lambda)):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        reject("stateful or executable factory body")


def tensor_digest(tensor):
    """Exact type, shape and all bytes. Stream contiguous data in 8 MiB slices."""
    import torch
    if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta" or tensor.layout != torch.strided:
        raise Rejected("unsupported tensor storage")
    h = hashlib.sha256()
    h.update(encode([str(tensor.dtype), list(tensor.shape)]).encode())
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    for block in raw.split(8 * 1024 * 1024):
        h.update(memoryview(block.cpu().numpy()))
    return h.hexdigest()


def model_digest(model):
    """Weights and registered buffers, including data writes that bypass version counters."""
    values = {f"{kind}.{k}": tensor_digest(v) for kind, it in
              (("parameter", model.named_parameters()), ("buffer", model.named_buffers()))
              for k, v in it}
    if not values:
        raise Rejected("no tensors to attest")
    return identity(values)
