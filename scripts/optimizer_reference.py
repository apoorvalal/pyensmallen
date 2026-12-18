"""Write the Quarto reference from the installed pybind11 signatures."""

import re
import textwrap
from html import escape
from pathlib import Path

import pyensmallen as pe


def constructors(cls):
    # pybind11 exposes overloads as individual lines in __init__.__doc__.
    lines = re.findall(r"__init__\(self: [^,)]*(.*?)\) -> None", cls.__init__.__doc__)
    if not lines:
        raise ValueError(f"Cannot read {cls.__name__} constructor")
    for line in lines:
        args = []
        for field in re.split(r", (?=\w+: )", line)[1:]:
            name = field.split(":", 1)[0]
            # FrankWolfe's second positional argument is named 'lambda' in C++.
            default = field.partition(" = ")[2]
            arg = "weights" if name == "lambda" else name
            args.append(f"{arg}={default}" if default else arg)
        signature = f"{cls.__name__}({', '.join(args)})"
        yield textwrap.fill(
            signature, width=72, subsequent_indent="    ", break_long_words=False
        )


def render():
    solvers = {}
    for public in pe.__all__:
        cls = getattr(pe, public)
        if hasattr(cls, "optimize"):
            solvers.setdefault(cls.__name__, []).append(public)

    parts = []

    def group(title, description, names):
        parts.extend([f"### {title}", description])
        for name in names:
            if name not in solvers:  # Some solvers require ensmallen 3.11.
                continue
            aliases = [alias for alias in solvers.pop(name) if alias != name]
            heading = " / ".join([name, *aliases])
            cls = getattr(pe, name)
            calls = "\n".join(constructors(cls))
            props = [key for key, obj in vars(cls).items() if isinstance(obj, property)]
            controls = (
                f"<p>Properties <code>{', '.join(props)}</code></p>"
                if props
                else ""
            )
            parts.append(
                f'<details class="solver" id="{name}">\n'
                f"<summary><code>{heading}</code></summary>\n"
                f"<pre><code>{escape(calls)}</code></pre>\n{controls}\n</details>"
            )

    group(
        "Full gradient",
        "`optimize(loss, start)` calls `loss(params, gradient)`. Return a scalar and fill the gradient in place.",
        [
            "L_BFGS",
            "GradientDescent",
            "Lookahead",
            "DeltaBarDelta",
            "MomentumDeltaBarDelta",
            "CyclicCD",
            "GreedyCD",
            "RandomCD",
        ],
    )
    group(
        "Mini-batches",
        "These accept the full gradient interface and `optimize_batches(loss, start, n_samples, seed=0)`. "
        "The batch loss receives `(params, gradient, indices)`.",
        sorted(
            name for name in solvers if hasattr(getattr(pe, name), "optimize_batches")
        ),
    )
    group(
        "Penalties and constraints",
        "FBS, FASTA and FISTA add an L1 penalty to the smooth loss. "
        "`FrankWolfe(p, weights)` takes positive weights by position and constrains the Lp norm "
        "of `weights * params` to at most one. `SimplexFrankWolfe` uses the unit simplex. "
        "`AugLagrangian` takes a list of equality constraints after `loss, start`.",
        ["FBS", "FASTA", "FISTA", "FrankWolfe", "SimplexFrankWolfe", "AugLagrangian"],
    )
    group(
        "Value only",
        "`optimize(value, start)` takes a scalar function of the parameter vector. "
        "For `GridSearch`, pass category counts in place of the start vector.",
        [
            "CMAES",
            "ActiveCMAES",
            "IPOP_CMAES",
            "BIPOP_CMAES",
            "CNE",
            "DE",
            "PSO",
            "SA",
            "SPSA",
            "GridSearch",
        ],
    )
    group(
        "Two objectives",
        "`optimize([f, g], start)` returns the final population and the two objective values per candidate.",
        ["MOEAD", "BBSMOEAD", "DirichletMOEAD"],
    )
    group(
        "Semidefinite programs",
        "`PrimalDualSolver().optimize(C, constraints, b)` minimizes the trace of `C @ X` over "
        "positive semidefinite matrices subject to `trace(constraints[i] @ X) == b[i]`. "
        "`LRSDP` takes an initial factor as a fourth argument and returns a factor `R` with `X = R @ R.T`.",
        ["PrimalDualSolver", "LRSDP"],
    )
    group(
        "Native least squares",
        "`ParallelSGD().optimize(X, y, start)` takes a design including any intercept. "
        "Check `pe.__openmp__` for thread support.",
        ["ParallelSGD"],
    )
    if solvers:
        raise ValueError(f"Add these optimizers to the reference: {list(solvers)}")
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    (root / "docs/reference/_optimizers.qmd").write_text(render(), encoding="utf-8")
