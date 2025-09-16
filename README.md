# Advanced 2D & 3D Graphing Plotter

A Python-based interactive application for plotting 2D and 3D mathematical functions with customizable ranges and sampling. The tool uses **SymPy** for parsing user-entered expressions and **Matplotlib** for plotting.

---

## ✨ Features

- **2D Plotting**
  - Enter any function `y = f(x)` with SymPy-supported syntax.
  - Customize domain bounds (`x_min`, `x_max`) and sampling density.
  - Handles undefined values gracefully (NaN/Inf filtered out).

- **3D Plotting**
  - Enter functions `z = f(x, y)` with SymPy-supported syntax.
  - Customize bounds for both `x` and `y`.
  - Renders surfaces with adjustable resolution.
  - Includes color mapping for better visualization.

- **Robustness**
  - Error handling for invalid inputs.
  - Smooth performance with vectorized NumPy evaluation.
  - Supports a wide variety of functions (trigonometric, exponential, logarithmic, etc.).

---

## 🛠 Requirements

- Python 3.8+
- Libraries:
  - `numpy`
  - `matplotlib`
  - `sympy`

Install dependencies with:

```bash
pip install numpy matplotlib sympy
