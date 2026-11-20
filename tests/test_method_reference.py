"""make_method_reference.py: LaTeX escaping, skipping of private and undocumented names, and the CLI on a tiny package."""

import os
import subprocess
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "thesis", "make_method_reference.py")
sys.path.insert(0, os.path.join(ROOT, "scripts", "thesis"))

from make_method_reference import escape, render_inline, summary  # noqa: E402

MODULE = '''
"""Tiny module for the test: 50 % of R & D costs $3 (see spec docs/x.md).

Second paragraph, never shown.
"""


def public_fn(x):
    """Return x_1 + {y} # 2 ~ z ^ w \\\\ v -> u with ``a_b`` and +-5 ms.

    Parameters
    ----------
    x : int
    """
    return x


def _private_fn():
    """Hidden helper."""


def undocumented():
    return 1


def main():
    """Command-line entry point."""


class PublicClass:
    """A public class. Its second sentence is dropped."""

    def method(self):
        """Methods are not listed."""


class _PrivateClass:
    """Hidden class."""
'''


def _package(tmp_path):
    pkg = tmp_path / "tinypkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod_a.py").write_text(MODULE)
    (pkg / "_hidden.py").write_text('"""Private module."""\n\ndef visible():\n    """Should not appear."""\n')
    return pkg


def test_escape_special_characters():
    assert escape("a_b & 50 % $x # {y} ~ ^ \\") == (
        r"a\_b \& 50 \% \$x \# \{y\} \textasciitilde{} \textasciicircum{} \textbackslash{}")
    assert escape("x -> y, +-1, --flag") == r"x $\to$ y, $\pm$1, -{}-flag"
    assert escape("ŷ ≤ 50 ms, μ = 3") == r"$\hat{y}$ $\le$ 50 ms, $\mu$ = 3"


def test_inline_literals_become_texttt():
    assert render_inline("use ``k_i`` and `s`") == r"use \texttt{k\_\allowbreak{}i} and \texttt{s}"


def test_summary_is_first_sentence_without_sections():
    assert summary("First line\ncontinues here. Second sentence.\n\nBody.") == "First line continues here."
    assert summary("Do it, e.g. now.\nArgs:\n  x: y") == "Do it, e.g. now."
    assert summary("Fit the model (spec docs/a.md §3).") == "Fit the model."
    assert summary(None) == ""


def test_cli_on_tiny_package(tmp_path):
    _package(tmp_path)
    out = tmp_path / "ref.tex"
    r = subprocess.run([sys.executable, SCRIPT, "--root", str(tmp_path), "--modules", "tinypkg", "--out", str(out)],
                       capture_output=True, text=True, check=True)
    tex = out.read_text()
    # public names are listed with their first sentence, escaped
    assert r"\texttt{public\_\allowbreak{}fn}" in tex
    assert (r"Return x\_1 + \{y\} \# 2 \textasciitilde{} z \textasciicircum{} w \textbackslash{} v "
            r"$\to$ u with \texttt{a\_\allowbreak{}b} and $\pm$5 ms.") in tex
    assert r"\texttt{PublicClass} (class) & A public class." in tex
    assert "Its second sentence" not in tex
    # module summary escaped, internal pointer removed, second paragraph dropped
    assert r"Tiny module for the test: 50 \% of R \& D costs \$3." in tex
    assert "Second paragraph" not in tex
    # private, boilerplate, undocumented names, methods and private modules are skipped
    for hidden in ("private", "Private", "Hidden", "entry point", "Methods are", "visible", "undocumented"):
        assert hidden not in tex, hidden
    assert r"\texttt{main}" not in tex
    assert "undocumented has no docstring" in r.stderr
    # table structure: booktabs tabularx with a caption, balanced environments
    assert tex.count(r"\begin{tabularx}") == tex.count(r"\end{tabularx}") == 1
    assert r"\captionof{table}" in tex and r"\toprule" in tex and r"\bottomrule" in tex


def test_long_group_is_split_into_parts(tmp_path):
    pkg = tmp_path / "big"
    pkg.mkdir()
    body = "\n".join(f'def f{i}():\n    """Function number {i} of a long module."""\n' for i in range(120))
    (pkg / "long.py").write_text('"""Long module."""\n\n' + body)
    out = tmp_path / "ref.tex"
    subprocess.run([sys.executable, SCRIPT, "--root", str(tmp_path), "--modules", "big/long.py", "--out", str(out)],
                   capture_output=True, text=True, check=True)
    tex = out.read_text()
    n = tex.count(r"\begin{tabularx}")
    assert n >= 3
    assert tex.count(r"\captionof{table}") == 1 and tex.count(r"\captionof*{table}") == n - 1
    assert all(f"\\texttt{{f{i}}}" in tex for i in range(120))
