"""LaTeX left in a table cell, as plain text. Used by collect.tex_to_text (cluster) and v9/make_tex.py (PC, which also
cleans exports written before 12-21, where \\multicolumn, \\quad, \\beta and braces were left in the text)."""
import re

GREEK = {"alpha", "beta", "gamma", "delta", "epsilon", "eta", "theta", "lambda", "mu", "pi", "rho", "sigma", "tau", "phi"}


def _groups(s, i, n):
    """End index after n brace groups starting at s[i:], and the text of the last one (None when not well formed)."""
    last = None
    for _ in range(n):
        while i < len(s) and s[i] == " ":
            i += 1
        if i >= len(s) or s[i] != "{":
            return None, None
        depth, j = 0, i
        while j < len(s):
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            if depth == 0:
                break
            j += 1
        if depth:
            return None, None
        last, i = s[i + 1:j], j + 1
    return i, last


def unwrap(s, cmd, n):
    """\\cmd{..}..{last} -> last (n brace groups)."""
    out, k = [], 0
    while True:
        m = s.find("\\" + cmd, k)
        if m < 0:
            return "".join(out) + s[k:]
        end, last = _groups(s, m + len(cmd) + 1, n)
        if end is None:
            out.append(s[k:m + len(cmd) + 1]); k = m + len(cmd) + 1
            continue
        out.append(s[k:m] + last); k = end


def plain(s):
    s = re.sub(r"\\pending\{[^}]*\}", "pending", s)
    s = unwrap(s, "multicolumn", 3)
    s = unwrap(s, "multirow", 3)
    for cmd in ("textbf", "emph", "textit", "mathrm", "text", "underline", "textcolor"):
        s = unwrap(s, cmd, 2 if cmd == "textcolor" else 1)
    s = (s.replace("$-$", "-").replace("$\\pm$", "±").replace("\\pm", "±").replace("\\%", "%").replace("\\,", " ")
         .replace("\\qquad", "  ").replace("\\quad", "  ").replace("\\times", "x").replace("\\ ", " ").replace("--", "–"))
    s = re.sub(r"\\([A-Za-z]+)", lambda m: m[1] if m[1] in GREEK else m[1], s)
    return s.replace("$", "").replace("{", "").replace("}", "").replace("~", " ")
