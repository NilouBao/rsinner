"""Shared execution point discovery and conservative source-to-slot planning."""
import ast
import hashlib
from difflib import SequenceMatcher
import inspect
from pathlib import Path
import textwrap

from .runtime import order


def dependencies(source):
    """Find literal lookups in build(deps) and its nested functions."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []  # leave diagnostics to the candidate compiler
    names = set()
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name != "build":
            continue
        args = fn.args.posonlyargs + fn.args.args
        if not args:
            continue
        for node in ast.walk(fn):
            if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                    and node.value.id == args[0].arg and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, str)):
                names.add(node.slice.value)
    return sorted(names)


def inventory(model, *, backend="vllm"):
    """Concrete, path-qualified sites only. No silent choice between multiple layers."""
    sites = {}
    for path, mod in model.named_modules():
        if {"visual", "vision_model", "vision_tower", "vision"} & set(path.split(".")):
            continue
        def add(kind, method="forward"):
            if callable(getattr(mod, method, None)):
                sites[f"{kind}:{path}"] = dict(path=path, method=method, type=type(mod).__name__)
        if path.endswith(".self_attn"):
            add("attention")
        if backend == "sglang" and hasattr(mod, "attn"):
            add("attention", "self_attention")
        if path.endswith(".mlp"):
            add("moe" if hasattr(mod, "experts") else "mlp")
        if backend == "sglang":
            add("lm_head", "_compute_lm_head")
        elif not path:
            add("lm_head", "compute_logits")
            add("output")
    return sites


def resolve(sites, names):
    """Short form means first match, kind:* explicitly expands to all instances."""
    chosen = {}
    seen = set()
    for name in names:
        kind, sep, path = name.partition(":")
        kinds = {"moe", "mlp"} if kind == "ffn" else {kind}
        matches = [(k, v) for k, v in sites.items() if k.split(":")[0] in kinds
                   and (not sep or path == "*" or path == v["path"])]
        if not matches:
            raise ValueError(f"unavailable site: {name}")
        for key, desc in matches if path == "*" else matches[:1]:
            method = (desc["path"], desc["method"])
            if method in seen:
                raise ValueError(f"duplicate binding: {name}")
            seen.add(method)
            chosen[key if path == "*" else name] = desc
    if not chosen:
        raise ValueError("no methods selected")
    return chosen


def source_index(model, sites):
    """Index original line ranges and statically resolved helper calls, before binding."""
    owners = dict(model.named_modules())
    cached = {}

    def visit(owner, fn, seen):
        fn = inspect.unwrap(getattr(fn, "__func__", fn))
        key = (type(owner), id(fn))
        if key in seen or not inspect.isfunction(fn):
            return []
        seen.add(key)
        if key not in cached:
            try:
                lines, line = inspect.getsourcelines(fn)
                file = str(Path(inspect.getsourcefile(fn)).resolve())
                tree = ast.parse(textwrap.dedent("".join(lines)))
            except (TypeError, OSError, SyntaxError):
                return []
            cached[key] = (dict(file=file, start=line, end=line+len(lines)-1,
                                symbol=fn.__qualname__), tree)
        span, tree = cached[key]
        spans = [span]
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            call = node.func
            if (isinstance(call, ast.Attribute) and isinstance(call.value, ast.Name)
                    and call.value.id == "self"):
                helper = inspect.getattr_static(type(owner), call.attr, None)
                if isinstance(helper, (staticmethod, classmethod)):
                    helper = helper.__func__
            elif isinstance(call, ast.Name):
                helper = fn.__globals__.get(call.id)
            else:
                continue
            if inspect.isfunction(helper):
                spans.extend(visit(owner, helper, seen))
        return spans

    result = {}
    for key, spec in sites.items():
        owner = owners[spec["path"]]
        result[key] = dict(spec, spans=visit(owner, getattr(owner, spec["method"]), set()))
    return result


def impact(index, edits, manifest):
    """edits are (file, first, last) ranges in the original revision, inclusive."""
    roots, unknown = set(), []
    for file, start, end in edits:
        if start < 1 or end < start:
            raise ValueError("invalid line range")
        path = str(Path(file).resolve())
        matches = {k for k, spec in index.items() for s in spec["spans"]
                   if s["file"] == path and s["start"] <= start and end <= s["end"]}
        if not matches:
            unknown.append([path, start, end])
        roots.update(matches)
    selected = manifest["host"]["sites"]
    bindings = {(s["path"], s["method"]): k for k, s in selected.items()}
    direct, missing = set(), []
    for key in sorted(roots):
        desc = index[key]
        name = bindings.get((desc["path"], desc["method"]))
        names = [s for s in manifest["slots"] if s == name or
                 (name and s.startswith(name+"@") and s[len(name)+1:].isdigit())]
        if names:
            direct.update(names)
        else:
            missing.append(key)
    affected = []
    for name in order(manifest):
        if name in direct or set(manifest["slots"][name]["deps"]).intersection(affected):
            affected.append(name)
    return dict(direct=sorted(direct), affected=affected, unbound=missing,
                unknown=unknown, requires_review=bool(unknown or missing or not direct))


class SourceWatch:
    """Compare indexed files with their pre-binding contents. Never import edited files."""
    def __init__(self, model, *, backend="vllm"):
        self.index = source_index(model, inventory(model, backend=backend))
        # Indexers can supply Windows short paths or paths through a junction.
        # Use the same resolved filename for overlay keys and impact ranges.
        files = set()
        for spec in self.index.values():
            for span in spec["spans"]:
                span["file"] = str(Path(span["file"]).resolve())
                files.add(span["file"])
        self.originals = {file: Path(file).read_bytes().splitlines() for file in sorted(files)}

    def scan(self, manifest, *, revisions=None):
        """Check disk, optionally overlaying proposed file contents supplied as bytes."""
        normalized = {}
        for name, source in (revisions or {}).items():
            key = str(Path(name).resolve())
            if key in normalized and normalized[key] != source:
                raise ValueError("conflicting revisions for the same file")
            normalized[key] = source
        revisions = normalized
        if revisions.keys() - self.originals.keys():
            raise ValueError("revision outside indexed files")
        edits = []
        digests = {}
        for file, old in self.originals.items():
            path = Path(file)
            if file in revisions:
                new = revisions[file].splitlines()
            else:
                new = path.read_bytes().splitlines() if path.is_file() else []
            if old == new:
                continue
            digests[file] = hashlib.sha256(b"\n".join(new)).hexdigest()
            for operation, first, last, _, _ in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
                if operation == "equal":
                    continue
                if operation == "insert":
                    # Insertion on a method boundary is ambiguous. Include both neighbours.
                    edits.append((file, max(1, first), first+1))
                else:
                    edits.append((file, first+1, last))
        result = impact(self.index, edits, manifest)
        result.update(edits=edits, digests=digests, opaque=[k for k, s in self.index.items() if not s["spans"]])
        result["requires_review"] = bool(result["opaque"] or (edits and result["requires_review"]))
        return result
