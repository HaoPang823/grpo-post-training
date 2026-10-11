"""Tool layer: schema -> parse -> execute -> re-inject.

This is the whole of "Function Calling", and it is worth being explicit that we are NOT using a native
tool-calling API here.  The local model is a 1.5B instruct model, whose native function-calling reliability
is poor, so the tool surface is a TEXT PROTOCOL we parse ourselves.  The four steps are identical either way:

    1. declare the tools in the prompt        (schema)
    2. the model emits an action              (tool_call)
    3. we parse, validate and execute it      (dispatch)
    4. the result goes back into the message list as an observation

Writing step 3 by hand is the point: a framework's value here is exactly the part you skip.

Two tools is deliberate -- one tool cannot show tool SELECTION, and more than two adds ambiguity that
belongs to the model, not to the loop.  `--fail-rate` injects tool failures so the degradation path
(does the agent retry, give up, or hallucinate an answer?) is observable instead of assumed.
"""
import ast
import operator
import random

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
       ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}


def safe_calc(expr):
    """Arithmetic without `eval`.  `eval` on model output is the standard way this demo becomes a security
    hole; an AST whitelist accepts only number literals and the operators above, so nothing else can run."""
    node = ast.parse(expr.strip(), mode="eval").body

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression element: %s" % type(n).__name__)
    return ev(node)


class Tools:
    def __init__(self, docs, fail_rate=0.0, seed=0, enabled=("search", "calculator")):
        self.docs = docs
        self.fail_rate = fail_rate
        self.rng = random.Random(seed)
        # `enabled` is a first-class concept, not a runtime patch: the one-tool ablation has to remove the
        # tool from the SCHEMA too.  Hiding it only at dispatch time would test nothing about tool SELECTION
        # -- the model would still be choosing between two advertised options.
        self.enabled = tuple(enabled)
        self.calls = {}

    def schema(self):
        """Step 1: the declaration that goes into the prompt.  The wording IS the interface -- most
        wrong-tool failures are traceable to an ambiguous description, not to model capability, which is why
        run_ablations.py can swap these strings and watch the failure taxonomy move."""
        lines = []
        if "search" in self.enabled:
            lines.append("search[query]      - look up a fact. One entity name per call, "
                         "e.g. search[Halden Merrow]")
        if "calculator" in self.enabled:
            lines.append("calculator[expr]   - evaluate arithmetic, e.g. calculator[3*7+1]")
        return "\n".join(lines)

    def run(self, name, arg):
        if name not in self.enabled:
            return None, "unknown tool '%s'" % name
        self.calls[name] = self.calls.get(name, 0) + 1
        if self.fail_rate and self.rng.random() < self.fail_rate:
            return None, "tool '%s' failed (injected)" % name          # step 3 can fail; that is the point
        if name == "search":
            from corpus import search
            hits = search(self.docs, arg, k=3)
            return (hits, " ; ".join(d["text"] for d in hits)) if hits else ([], "no results")
        if name == "calculator":
            try:
                return safe_calc(arg), repr(safe_calc(arg))
            except Exception as e:
                return None, "calculator error: %s" % e
        return None, "unknown tool '%s'" % name


if __name__ == "__main__":
    t = Tools([])
    print(t.schema())
    print("safe_calc('3*7+1') =", safe_calc("3*7+1"))
    for bad in ("__import__('os').system('echo pwned')", "open('x')", "1 if 1 else 2"):
        try:
            print("safe_calc(%r) ->" % bad[:40], safe_calc(bad))
        except Exception as e:
            print("safe_calc(%r) blocked: %s" % (bad[:40], type(e).__name__))
