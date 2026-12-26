import re
import numpy as np
import matplotlib.pyplot as plt
from pypdf import PdfReader
from sklearn.linear_model import LinearRegression
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)

# ---------------------------------------------------------
# 1. Three Separate Matrices (From Your PDF and Two Photos)
# ---------------------------------------------------------
MATRICES = {
    "Matrix 1 (PDF 3x4 -> 12x8 Jacobian)": [
        ["(u1 + v1)/2", "(4*u2 + 128*v2)/2", "(256*u3 + 128*v3)/2", "(256*u4 + 128*v4)/2"],
        ["(u1 + v1)/2", "(64*u2 + 64*v2)/2", "(256*u3 + 256*v3)/2", "(256*u4 + 256*v4)/2"],
        ["(u1 + v1)/2", "(128*u2 + v2)/2",  "(128*u3 + 256*v3)/2", "(128*u4 + 256*v4)/2"],
    ],
    "Matrix 2 (Photo 1: 6x5 -> 30x10 Jacobian)": [
        ["(u1 + v1)/2", "(u2 + 320*v2)/2",     "(64*u3 + 4*v3)/2",  "(64*u4 + 4*v4)/2",  "(64*u5 + 4*v5)/2"],
        ["(u1 + v1)/2", "(u2 + 240*v2)/2",     "(32*u3 + 8*v3)/2",  "(64*u4 + 8*v4)/2",  "(64*u5 + 8*v5)/2"],
        ["(u1 + v1)/2", "(60*u2 + 120*v2)/2",  "(32*u3 + 16*v3)/2", "(32*u4 + 16*v4)/2", "(32*u5 + 16*v5)/2"],
        ["(u1 + v1)/2", "(120*u2 + 60*v2)/2",  "(16*u3 + 32*v3)/2", "(16*u4 + 32*v4)/2", "(16*u5 + 32*v5)/2"],
        ["(u1 + v1)/2", "(240*u2 + v2)/2",     "(8*u3 + 30*v3)/2",  "(8*u4 + 64*v4)/2",  "(8*u5 + 64*v5)/2"],
        ["(u1 + v1)/2", "(320*u2 + v2)/2",     "(4*u3 + 64*v3)/2",  "(4*u4 + 64*v4)/2",  "(4*u5 + 16*v5)/2"],
    ],
    "Matrix 3 (Photo 2: 5x4 -> 20x8 Jacobian)": [
        ["(u1 + v1)/2", "(4*u2 + 2048*v2)/2",   "(256*u3 + 32*v3)/2",  "(256*u4 + 32*v4)/2"],
        ["(u1 + v1)/2", "(128*u2 + 1536*v2)/2", "(256*u3 + 64*v3)/2",  "(256*u4 + 64*v4)/2"],
        ["(u1 + v1)/2", "(256*u2 + 768*v2)/2",  "(128*u3 + 128*v3)/2", "(128*u4 + 128*v4)/2"],
        ["(u1 + v1)/2", "(512*u2 + 384*v2)/2",  "(64*u3 + 256*v3)/2",  "(64*u4 + 256*v4)/2"],
        ["(u1 + v1)/2", "(1024*u2 + 4*v2)/2",   "(32*u3 + 256*v3)/2",  "(32*u4 + 256*v4)/2"],
    ],
}

# ---------------------------------------------------------
# 2. GoodNotes LaTeX PDF Extractor (For Additional Pages)
# ---------------------------------------------------------
def extract_goodnotes_latex_grid(pdf_path, n_cols, page_number=0):
    """
    Reads GoodNotes' LaTeX OCR output from a PDF page and converts \frac{num}{den}
    blocks into a 2D list of clean math strings.
    """
    reader = PdfReader(pdf_path)
    if page_number >= len(reader.pages):
        raise IndexError(f"PDF only has {len(reader.pages)} page(s).")

    raw_text = reader.pages[page_number].extract_text()
    cleaned = re.sub(r"([a-zA-Z])_\{(\d+)\}", r"\1\2", raw_text)
    fractions = re.findall(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", cleaned)

    if not fractions:
        raise ValueError("No LaTeX \\frac{...}{...} blocks found in the PDF.")

    expr_strings = [f"({num})/({den})" for num, den in fractions]

    if len(expr_strings) % n_cols != 0:
        raise ValueError(
            f"Found {len(expr_strings)} expressions, which doesn't divide evenly into {n_cols} columns."
        )

    return [expr_strings[i : i + n_cols] for i in range(0, len(expr_strings), n_cols)]

# ---------------------------------------------------------
# 3. Symbolic Builder, Scikit-Learn Jacobian & Matplotlib Plot
# ---------------------------------------------------------
def build_matrix_function(expr_grid):
    """Converts a single 2D matrix of math strings into a fast NumPy function."""
    transformations = standard_transformations + (implicit_multiplication_application,)
    parsed_grid = []
    all_symbols = set()

    for row in expr_grid:
        parsed_row = []
        for item in row:
            expr = parse_expr(item, transformations=transformations)
            parsed_row.append(expr)
            all_symbols.update(expr.free_symbols)
        parsed_grid.append(parsed_row)

    def natural_sort_key(symbol):
        match = re.match(r"^([a-zA-Z]+)(\d*)$", str(symbol))
        if match:
            prefix, num = match.groups()
            return (prefix, int(num) if num else -1)
        return (str(symbol), -1)

    sorted_vars = sorted(all_symbols, key=natural_sort_key)
    var_names = [str(s) for s in sorted_vars]

    sym_matrix = sp.Matrix(parsed_grid)
    fast_func = sp.lambdify(sorted_vars, sym_matrix, modules="numpy")

    def matrix_func(x):
        return np.array(fast_func(*x), dtype=float)

    return matrix_func, var_names

def compute_linear_jacobian(matrix_func, num_inputs, flatten_order="F", n_samples=60):
    """Computes the exact Jacobian matrix using scikit-learn LinearRegression."""
    rng = np.random.default_rng(seed=42)
    X = rng.standard_normal((n_samples, num_inputs))
    Y = np.array([matrix_func(x).flatten(order=flatten_order) for x in X])

    model = LinearRegression()
    model.fit(X, Y)

    if not np.allclose(model.predict(X), Y, atol=1e-7):
        raise ValueError("Matrix function is non-linear; cannot compute an exact linear Jacobian.")

    return np.round(model.coef_, decimals=6)

def plot_jacobian(jacobian, input_labels, title="Jacobian Matrix Heatmap"):
    """Visualizes a single Jacobian matrix as an annotated heatmap."""
    fig_height = max(6, jacobian.shape[0] * 0.35)
    fig, ax = plt.subplots(figsize=(9, fig_height))
    cax = ax.matshow(jacobian, cmap="Blues")
    fig.colorbar(cax, label="Partial Derivative Value")

    for (i, j), val in np.ndenumerate(jacobian):
        if val != 0:
            ax.text(j, i, f"{val:g}", ha="center", va="center", color="black", fontsize=8)

    ax.set_xticks(range(len(input_labels)))
    ax.set_xticklabels(input_labels)
    ax.set_yticks(range(jacobian.shape[0]))
    ax.set_yticklabels([f"f_{i+1}" for i in range(jacobian.shape[0])])

    ax.set_xlabel("Input Variables")
    ax.set_ylabel("Flattened Matrix Outputs (Column-Major)")
    ax.set_title(title, pad=15)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
# 4. Process Each Matrix Separately
# ---------------------------------------------------------
if __name__ == "__main__":
    jacobian_results = {}

    for name, grid in MATRICES.items():
        print("=" * 60)
        print(f"Processing: {name}")
        
        matrix_fn, variables = build_matrix_function(grid)
        J = compute_linear_jacobian(matrix_fn, num_inputs=len(variables), flatten_order="F")
        
        # Store each Jacobian separately in a dictionary for later use
        jacobian_results[name] = {
            "jacobian": J,
            "variables": variables,
        }

        print(f"Variables ({len(variables)}): {variables}")
        print(f"Jacobian Shape: {J.shape}\n")
        print(J)
        print()

        # Generates a separate heatmap window/figure for each matrix
        plot_jacobian(J, input_labels=variables, title=name)
