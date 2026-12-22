"""Fail-closed correctness checks for trusted, stateless candidates. Not a Python sandbox."""
import ast
import hashlib
import json
import math
from .runtime import encode, identity
from .state import StatePolicy, call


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


def compare(expected, actual, atol=0., rtol=0., path="output"):
    """Match nested JSON structure exactly. Only finite floats may use tolerance."""
    if type(actual) is not type(expected):
        raise Rejected(f"{path}: dtype or structure mismatch")
    if type(expected) is dict:
        if "invalid" in expected or "invalid" in actual:
            raise Rejected(f"{path}: invalid tensor output")
        if not expected or actual.keys() != expected.keys():
            raise Rejected(f"{path}: missing or unexpected fields")
        for key in expected:
            compare(expected[key], actual[key], atol, rtol, f"{path}.{key}")
    elif type(expected) is list:
        if not expected or len(actual) != len(expected):
            raise Rejected(f"{path}: shape mismatch")
        for i, (x, y) in enumerate(zip(expected, actual)):
            compare(x, y, atol, rtol, f"{path}[{i}]")
    elif type(expected) is float:
        if not math.isfinite(expected) or not math.isfinite(actual):
            raise Rejected(f"{path}: NaN or infinity")
        limit = atol + rtol * abs(expected)
        if not math.isfinite(limit) or abs(expected-actual) > limit:
            raise Rejected(f"{path}: outside tolerance")
    elif type(expected) not in (str, int) or expected != actual or expected == "":
        raise Rejected(f"{path}: exact mismatch or invalid evidence")


class SafetyPolicy(StatePolicy):
    """One trusted reference per immutable suite. Callbacks run inside a drained gate."""
    def __init__(self, *, suite, snapshot, invalidate, replay, atol=0., rtol=0., cold_replay=None):
        if not suite or any(type(x) not in (float, int) or not math.isfinite(x) or x < 0
                            for x in (atol, rtol)):
            raise ValueError("fixed suite and finite nonnegative tolerances required")
        self.contract = dict(format=1, suite=identity(suite), atol=atol, rtol=rtol,
                             cold=cold_replay is not None)
        self.replay = replay
        self.cold_replay = cold_replay
        self.reference = None
        super().__init__(snapshot=snapshot, install=self._unchanged,
                         invalidate=invalidate, verify=None)

    async def _unchanged(self, saved):
        return await self.read() == saved

    async def restore(self, saved, changed):
        # Immutable resources: no attempted in-place repair. Loop checks again after replay.
        if not await self._unchanged(saved):
            raise RuntimeError("registered resource changed, rebuild from trusted storage")
        await self.reset(changed)

    async def read(self):
        value = await super().read()
        if not value:
            raise ValueError("missing resource fingerprint")
        return value

    async def sample(self, version, changed, ranks, *, cold=False):
        rows = await call(self.cold_replay if cold else self.replay, version)
        if (not isinstance(rows, list) or len(rows) != len(ranks)
                or any(type(r.get("rank")) is not int for r in rows)
                or {r["rank"] for r in rows} != ranks):
            raise ConnectionError("incomplete replay ranks")
        outputs, coverage = {}, {}
        for row in rows:
            rank = str(row["rank"])
            if row["version"] != version:
                raise ConnectionError("replay on stale version")
            hits = row["hits"]
            if any(type(hits.get(k)) is not int or hits[k] <= 0 for k in changed):
                raise Rejected(f"rank {rank}: missing execution of {sorted(changed)}")
            if type(row["outputs"]) is not dict:
                raise Rejected("expected named output evidence")
            outputs[rank] = row["outputs"]
            coverage[rank] = {k: hits[k] for k in changed}
        compare(outputs, outputs)
        outputs = json.loads(encode(outputs))
        return outputs, coverage

    async def check(self, version, kind, changed):
        extra = {}
        try:
            actual, hits = await self.sample(version, changed, self.ranks)
            self.last = actual
            extra = dict(hits=hits, output=identity(actual), reference=identity(self.reference))
            compare(self.reference, actual,
                    self.contract["atol"] if kind == "apply" else 0.,
                    self.contract["rtol"] if kind == "apply" else 0.)
            result = dict(ok=True, **extra)
            if self.cold_replay and kind in ("apply", "restore", "certify"):
                cold, _ = await self.sample(version, changed, self.ranks, cold=True)
                compare(actual, cold)
                result["cold"] = identity(cold)
            return result
        except Rejected as exc:
            return dict(ok=False, reason=str(exc), **extra)
        finally:
            await self.reset(changed)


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


def output_digest(value):
    import torch
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, *[output_digest(x) for x in value]]
    if isinstance(value, dict):
        return {k: output_digest(v) for k, v in value.items()}
    if not isinstance(value, torch.Tensor) or not value.numel() or not torch.isfinite(value).all().item():
        raise Rejected("missing, empty or non-finite tensor")
    return tensor_digest(value)
