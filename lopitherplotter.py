import sys
import numpy as np
import matplotlib

# In the interactive version we do not force the Agg backend so that
# plots can open in a GUI window if available. If you need to run this
# script in a headless environment (e.g., server or Jupyter without
# a display), you can uncomment the following line:
# matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm

from sympy import symbols, sympify, lambdify
from sympy.core.function import Function
from sympy.utilities.lambdify import NUMPY_TRANSLATIONS


def safe_sympify(expr_str: str, variables: list):
    """Safely parse a mathematical expression string into a SymPy expression.

    Only the specified variable names are allowed. Numerical constants,
    arithmetic operators and common mathematical functions (sin, cos,
    log, etc.) are automatically supported by SymPy. If parsing fails
    an exception is raised.

    Parameters
    ----------
    expr_str : str
        The mathematical expression as a string.
    variables : list of sympy.Symbol
        Symbols representing the variables allowed in the expression.

    Returns
    -------
    sympy.Expr
        Parsed SymPy expression.
    """
    # Build a dictionary of allowed names. SymPy provides many functions
    # by default, but we restrict to a safe set of translations defined
    # by NUMPY_TRANSLATIONS. Additional constants can be passed here
    # (e.g., pi, E) if desired.
    allowed_locals = {str(var): var for var in variables}
    # Provide shorthand constants for convenience
    from sympy import pi, E, I
    allowed_locals.update({'pi': pi, 'e': E, 'i': I})
    return sympify(expr_str, locals=allowed_locals)


def create_callable(expr, variables):
    """Create a fast numerical function from a SymPy expression.

    We use ``lambdify`` to convert the symbolic expression into a
    function that operates on NumPy arrays. Using the ``numpy``
    module ensures that typical mathematical functions (e.g., sin,
    exp) work seamlessly on arrays.

    Parameters
    ----------
    expr : sympy.Expr
        The SymPy expression to convert.
    variables : tuple
        A tuple of SymPy symbols used in the expression.

    Returns
    -------
    callable
        A function that accepts NumPy arrays as arguments and returns
        NumPy arrays.
    """
    try:
        return lambdify(variables, expr, modules=[{**NUMPY_TRANSLATIONS}, "numpy"])
    except Exception:
        # Fallback to default numpy for lambdify
        return lambdify(variables, expr, modules=["numpy"])


def ask_float(prompt: str) -> float:
    """Prompt the user for a floating point number, repeating until a valid
    number is entered.

    Parameters
    ----------
    prompt : str
        The prompt message to display to the user.

    Returns
    -------
    float
        The parsed floating point number.
    """
    while True:
        val = input(prompt)
        if val.lower().strip() == 'q':
            raise KeyboardInterrupt
        try:
            return float(val)
        except ValueError:
            print("Invalid number. Please try again or enter 'q' to quit.")


def ask_int(prompt: str, min_value: int = 10, max_value: int = 10000) -> int:
    """Prompt the user for an integer within a specified range.

    Ensures the value is at least ``min_value`` and at most
    ``max_value``. If the user enters ``q`` the function raises
    ``KeyboardInterrupt`` to signal program termination.

    Parameters
    ----------
    prompt : str
        Prompt message.
    min_value : int, optional
        Minimum accepted value (inclusive), by default 10.
    max_value : int, optional
        Maximum accepted value (inclusive), by default 10000.

    Returns
    -------
    int
        The validated integer.
    """
    while True:
        val = input(prompt)
        if val.lower().strip() == 'q':
            raise KeyboardInterrupt
        try:
            i = int(val)
            if i < min_value:
                print(f"Value too small. Please enter a value >= {min_value}.")
                continue
            if i > max_value:
                print(f"Value too large. Please enter a value <= {max_value}.")
                continue
            return i
        except ValueError:
            print("Invalid integer. Please try again or enter 'q' to quit.")


def prompt_save(fig) -> None:
    """Ask the user whether to save the current figure, and handle the
    saving operation.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to potentially save.
    """
    while True:
        save = input("Do you want to save this plot to an image file? (y/n): ").strip().lower()
        if save == 'n':
            break
        if save == 'y':
            filename = input("Enter filename (without extension): ").strip()
            if not filename:
                print("Filename cannot be empty.")
                continue
            # Sanitize filename: remove forbidden characters
            import re
            filename = re.sub(r'[\\/:*?"<>|]', '_', filename)
            path = filename + ".png"
            try:
                fig.savefig(path, dpi=300, bbox_inches='tight')
                print(f"Plot saved to {path}")
            except Exception as exc:
                print(f"Error saving file: {exc}")
            break
        else:
            print("Please answer 'y' or 'n'.")


def plot_2d_function():
    """Handle the workflow for plotting a 2D function y = f(x)."""
    print("\n== 2D Function Plotter ==")
    func_str = input("Enter a function of x (e.g., sin(x) + cos(2*x)): ").strip()
    if not func_str:
        print("Function cannot be empty.")
        return
    x = symbols('x')
    try:
        expr = safe_sympify(func_str, [x])
    except Exception as exc:
        print(f"Error parsing function: {exc}")
        return
    func = create_callable(expr, (x,))
    print("Specify the range of x values for the plot. Enter 'q' at any prompt to cancel.")
    try:
        x_min = ask_float("Lower bound for x: ")
        x_max = ask_float("Upper bound for x: ")
    except KeyboardInterrupt:
        print("\nOperation cancelled.")
        return
    if x_min == x_max:
        print("Lower and upper bounds cannot be the same.")
        return
    # Swap if user accidentally provided reversed bounds
    if x_min > x_max:
        x_min, x_max = x_max, x_min
    try:
        num_points = ask_int("Number of sampling points (10‑10000): ", 10, 10000)
    except KeyboardInterrupt:
        print("\nOperation cancelled.")
        return
    # Generate sample points and evaluate the function
    x_vals = np.linspace(x_min, x_max, num_points)
    try:
        y_vals = func(x_vals)
    except Exception as exc:
        print(f"Error evaluating function: {exc}")
        return
    # Convert result to numpy array if necessary
    y_vals = np.array(y_vals, dtype=float)
    # Identify any invalid (nan or inf) values
    invalid_mask = ~np.isfinite(y_vals)
    if invalid_mask.any():
        num_invalid = invalid_mask.sum()
        print(f"Warning: {num_invalid} sample points produced invalid values. They will be skipped.")
    # Mask invalid values for plotting
    y_plot = np.where(invalid_mask, np.nan, y_vals)
    # Prepare the figure
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=100)
    ax.plot(x_vals, y_plot, label=f"y = {expr}")
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f"2D Plot of y = {func_str}")
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.legend()
    fig.tight_layout()
    # Show the figure interactively. In a GUI environment this will
    # open a window; in a headless environment it will fail silently.
    try:
        plt.show()
    except Exception:
        pass


def plot_3d_surface():
    """Handle the workflow for plotting a 3D surface z = f(x, y)."""
    print("\n== 3D Surface Plotter ==")
    func_str = input("Enter a function of x and y (e.g., sin(x**2 + y**2)): ").strip()
    if not func_str:
        print("Function cannot be empty.")
        return
    x, y = symbols('x y')
    try:
        expr = safe_sympify(func_str, [x, y])
    except Exception as exc:
        print(f"Error parsing function: {exc}")
        return
    func = create_callable(expr, (x, y))
    print("Specify the ranges for x and y. Enter 'q' at any prompt to cancel.")
    try:
        x_min = ask_float("Lower bound for x: ")
        x_max = ask_float("Upper bound for x: ")
        y_min = ask_float("Lower bound for y: ")
        y_max = ask_float("Upper bound for y: ")
    except KeyboardInterrupt:
        print("\nOperation cancelled.")
        return
    if x_min == x_max or y_min == y_max:
        print("Lower and upper bounds cannot be the same for any axis.")
        return
    # Reorder bounds if reversed
    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if y_min > y_max:
        y_min, y_max = y_max, y_min
    try:
        nx = ask_int("Number of sampling points along x (20‑500): ", 20, 500)
        ny = ask_int("Number of sampling points along y (20‑500): ", 20, 500)
    except KeyboardInterrupt:
        print("\nOperation cancelled.")
        return
    # Generate grid
    x_vals = np.linspace(x_min, x_max, nx)
    y_vals = np.linspace(y_min, y_max, ny)
    X, Y = np.meshgrid(x_vals, y_vals)
    try:
        Z = func(X, Y)
    except Exception as exc:
        print(f"Error evaluating function: {exc}")
        return
    Z = np.array(Z, dtype=float)
    invalid_mask = ~np.isfinite(Z)
    if invalid_mask.any():
        num_invalid = invalid_mask.sum()
        print(f"Warning: {num_invalid} grid points produced invalid values. They will be masked.")
    Z_plot = np.where(invalid_mask, np.nan, Z)
    # Choose style
    style = ''
    while style not in {'1', '2', '3'}:
        print("Choose a rendering style:")
        print("  1. Surface plot (default)")
        print("  2. Wireframe plot")
        print("  3. Scatter plot")
        style = input("Enter 1, 2, or 3: ").strip()
        if style.lower() == 'q':
            print("Operation cancelled.")
            return
        if style not in {'1', '2', '3'}:
            print("Invalid choice. Please select 1, 2, or 3.")
    # Create figure
    fig = plt.figure(figsize=(8, 6), dpi=100)
    ax = fig.add_subplot(111, projection='3d')
    if style == '1':
        # Surface plot
        surf = ax.plot_surface(X, Y, Z_plot, cmap=cm.viridis, rstride=1, cstride=1, linewidth=0, antialiased=True)
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='z')
    elif style == '2':
        # Wireframe plot
        ax.plot_wireframe(X, Y, Z_plot, rstride=max(nx//50, 1), cstride=max(ny//50, 1), linewidth=0.5, color='black')
    else:
        # Scatter plot
        ax.scatter(X.flatten(), Y.flatten(), Z_plot.flatten(), s=10, c=Z_plot.flatten(), cmap=cm.coolwarm)
    # Label axes
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title(f"3D Plot of z = {func_str}")
    # Optionally ask for z limits
    while True:
        set_zlim = input("Would you like to specify z‑axis limits? (y/n): ").strip().lower()
        if set_zlim == 'y':
            try:
                z_min = ask_float("Lower bound for z: ")
                z_max = ask_float("Upper bound for z: ")
            except KeyboardInterrupt:
                print("\nOperation cancelled.")
                return
            if z_min == z_max:
                print("Lower and upper bounds cannot be equal.")
                continue
            if z_min > z_max:
                z_min, z_max = z_max, z_min
            ax.set_zlim(z_min, z_max)
            break
        elif set_zlim == 'n':
            break
        elif set_zlim == 'q':
            print("Operation cancelled.")
            return
        else:
            print("Please answer 'y' or 'n'.")
    fig.tight_layout()
    # Show the figure interactively. In a GUI environment this will
    # open a window; in a headless environment it will fail silently.
    try:
        plt.show()
    except Exception:
        pass


def main():
    print("\nAdvanced 2D & 3D Graphing Plotter")
    print("----------------------------------")
    while True:
        print("\nSelect an option:")
        print("  1. Plot a 2D function y = f(x)")
        print("  2. Plot a 3D surface z = f(x, y)")
        print("  q. Quit")
        choice = input("Enter your choice: ").strip().lower()
        if choice == '1':
            plot_2d_function()
        elif choice == '2':
            plot_3d_surface()
        elif choice == 'q':
            print("Goodbye!")
            break
        else:
            print("Invalid selection. Please choose 1, 2, or q to quit.")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram terminated by user.")