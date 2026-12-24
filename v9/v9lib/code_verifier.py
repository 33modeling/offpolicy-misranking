"""Code verifier v4: a language name on its own first line of a fenced block is not Python source.

CODE_PROMPT (srgc_rebuttal/build_inputs.py) asks for

    ```
    python
    CODE
    ```

and the training verifier (srgc_rebuttal.verifiers:code_reward, v3) removes `python` only when it stands on the line of
the fence. An answer in the requested form is run with `python` as its first statement, fails with a NameError and gets
reward 0. v4 removes that line and is v3 in everything else (same block, limits, child isolation, parent-side checks).

v3 stays the default. It is the reward of every run so far and its file is part of the implementation digest that saved
runs are checked against (switching/coderepo.py), so neither it nor its package may change; that is why v4 lives here.
A new study that registers v4 names it in its plan: "verifier": "v9lib.code_verifier:code_reward_v4".
"""

from __future__ import annotations

import re

CODE_REWARD_VERSION = "parent-checked-values-v4"
LANGUAGE_LINE = re.compile(r"\A\s*(?:python3?|py)[ \t]*\r?\n", re.IGNORECASE)


def language_line(response):
    """True when v3 would run a language name as the first line of the answer."""
    from srgc_rebuttal.verifiers import CODE_BLOCK
    blocks = CODE_BLOCK.findall(response)
    return bool(blocks) and LANGUAGE_LINE.match(blocks[-1]) is not None


def extract_code(response):
    from srgc_rebuttal import verifiers
    code = verifiers.extract_code(response)
    return LANGUAGE_LINE.sub("", code + "\n", count=1).strip() if language_line(response) else code


def code_reward_v4(record, response):
    from srgc_rebuttal import verifiers
    if language_line(response):
        response = f"```python\n{extract_code(response)}\n```"
    return verifiers.code_reward(record, response)
