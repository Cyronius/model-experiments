# Reads a small SPICE subset (R, C, V, D, NPN Q, .model, .param knobs) into a cnet circuit. 2026-12-06
import ast
import math
import operator
import re

SUFFIX = {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}
NUMBER = re.compile(r"(?<![\w.])(\d+\.?\d*|\.\d+)(e[+-]?\d+)?(meg|[tgkmunpf])?[a-z]*")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
FUNCS = {"min": min, "max": max, "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "abs": abs}


def _plain(m):
    return repr(float(m.group(1) + (m.group(2) or "")) * SUFFIX.get(m.group(3), 1.0))


def _eval(node, names):
    if isinstance(node, ast.Expression):
        return _eval(node.body, names)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.left, names), _eval(node.right, names))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.operand, names))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS:
        return FUNCS[node.func.id](*[_eval(a, names) for a in node.args])
    raise ValueError(f"not allowed in a netlist expression: {ast.dump(node)}")


def value(text, names):
    text = NUMBER.sub(_plain, text.strip().strip("{}'"))
    return _eval(ast.parse(text, mode="eval"), names)


def _lines(text):
    out = []
    for raw in text.lower().splitlines()[1:]:  # SPICE ignores the first line (the title)
        line = raw.split(";")[0].strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("+"):
            out[-1] += " " + line[1:]
        else:
            out.append(line)
    return out


class Netlist:
    def __init__(self, path):
        self.path = path
        self.text = open(path).read()
        self.params, self.models, self.parts = {}, {}, []
        for line in _lines(self.text):
            if line.startswith(".param"):
                for name, expr in re.findall(r"(\w+)\s*=\s*(\{[^}]*\}|\S+)", line[6:]):
                    self.params[name] = value(expr, self.params)
            elif line.startswith(".model"):
                name, kind, body = re.match(r"\.model\s+(\S+)\s+(\w+)\s*\(?(.*?)\)?\s*$", line).groups()
                self.models[name] = (kind, {k: value(v, {}) for k, v in re.findall(r"(\w+)\s*=\s*(\S+)", body)})
            elif line.startswith(".end"):
                break
            elif line[0] in "rcvdq":
                name, rest = line.split(None, 1)
                self.parts.append((name, re.findall(r"\{[^}]*\}|\S+", rest)))
            else:
                raise ValueError(f"unsupported netlist line: {line}")

    def circuit(self, swap=None, **knobs):
        unknown = set(knobs) - set(self.params)
        assert not unknown, f"no such knob: {unknown}"
        names, nodes, comps = {**self.params, **knobs}, {"0": 0, "gnd": 0}, []
        node = lambda n: nodes.setdefault(n, len(set(nodes.values())))
        for name, f in self.parts:
            k = name[0]
            if k == "r":
                comps.append(("R", (node(f[0]), node(f[1])), (max(value(f[2], names), 1e-3),)))
            elif k == "c":
                comps.append(("C", (node(f[0]), node(f[1])), (value(f[2], names),)))
            elif k == "v" and name == "vin":
                comps.append(("VS", (node(f[0]), node(f[1])), ()))
            elif k == "v":
                comps.append(("V", (node(f[0]), node(f[1])), (value(f[-1], names),)))
            else:
                model = (swap or {}).get(f[-1], f[-1])
                kind, p = self.models[model]
                if k == "d":
                    comps.append(("D", (node(f[0]), node(f[1])), (p["is"], p.get("n", 1.0))))
                else:
                    assert kind == "npn", "only NPN transistors are supported"
                    comps.append(("Q", (node(f[0]), node(f[1]), node(f[2])), (p["is"], p.get("bf", 100.0), p.get("br", 1.0))))
        return {"n_nodes": len(set(nodes.values())), "comps": comps, "out": nodes["out"], "nodes": nodes,
                "gmin": 1e-12, "gmin_d": 1e-12}
