import chaospy as cp
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from utils.sampling import control_variates, importance_sampling, monte_carlo


def f(x: npt.NDArray) -> npt.NDArray:
    # define the target function.
    # ====================================================================
    return np.exp(x)
    # ====================================================================


def analytical_integral() -> float:
    # compute the analytical integral of f on [0, 1].
    # ====================================================================
    return float(np.e - 1.0)
    # ====================================================================


def run_monte_carlo(Ns: tuple[int, ...], seed: int = 42) -> list[float]:
    # run the Monte Carlo method and return the absolute error
    # of the estimation.
    # ====================================================================
    p = cp.Uniform(0.0, 1.0)
    ref = analytical_integral()
    errors: list[float] = []
    for i, n_samples in enumerate(Ns):
        estimate, _ = monte_carlo(p, n_samples, f, seed=seed + i)
        errors.append(abs(float(estimate.squeeze()) - ref))
    return errors
    # ====================================================================


def run_control_variates(
    Ns: tuple[int, ...], seed: int = 42
):
    # run the control variate method for and return the absolute
    # errors of the resulting estimations.
    # ====================================================================
    p = cp.Uniform(0.0, 1.0)
    ref = analytical_integral()

    h1 = lambda x: x
    h2 = lambda x: 1.0 + x
    h3 = lambda x: 1.0 + x + (x**2) / 2.0

    control_data = [
        (h1, 0.5),
        (h2, 1.5),
        (h3, 5.0 / 3.0),
    ]

    all_errors: list[list[float]] = []
    for j, (phi, control_mean) in enumerate(control_data):
        errors: list[float] = []
        for i, n_samples in enumerate(Ns):
            estimate = control_variates(
                p, n_samples, f, phi, control_mean, seed=seed + 10 * j + i
            )
            errors.append(abs(float(estimate.squeeze()) - ref))
        all_errors.append(errors)

    return tuple(all_errors)
    # ====================================================================


def run_importance_sampling(
    Ns: tuple[int, ...], seed: int = 42
):
    # TODO: run the importance sampling method and return the absolute
    # errors of the resulting estimations.
    # ====================================================================
    p = cp.Uniform(0.0, 1.0)
    ref = analytical_integral()

    q1 = cp.Beta(5.0, 1.0)
    q2 = cp.Beta(0.5, 0.5)
    proposals = [q1, q2]

    all_errors: list[list[float]] = []
    for j, q in enumerate(proposals):
        errors: list[float] = []
        for i, n_samples in enumerate(Ns):
            estimate = importance_sampling(
                p, q, n_samples, f, seed=seed + 20 * j + i
            )
            errors.append(abs(float(estimate.squeeze()) - ref))
        all_errors.append(errors)

    return tuple(all_errors)
    # ====================================================================


if __name__ == "__main__":
    # TODO: define the parameters of the simulation.
    # ====================================================================
    Ns = (10, 100, 1000, 10000)
    seed = 42
    # ====================================================================

    # TODO: run all the methods.
    # ====================================================================
    mc_errors = run_monte_carlo(Ns, seed=seed)
    cv_h1_errors, cv_h2_errors, cv_h3_errors = run_control_variates(
        Ns, seed=seed
    )
    is_beta_51_errors, is_beta_05_errors = run_importance_sampling(
        Ns, seed=seed
    )

    print("Absolute errors for integral of exp(x) on [0,1]:")
    print(f"Reference value: {analytical_integral():.10f}")
    print(f"Standard MC:                {mc_errors}")
    print(f"Control variates h1=x:      {cv_h1_errors}")
    print(f"Control variates h2=1+x:    {cv_h2_errors}")
    print(f"Control variates h3=taylor: {cv_h3_errors}")
    print(f"Importance Beta(5,1):       {is_beta_51_errors}")
    print(f"Importance Beta(0.5,0.5):   {is_beta_05_errors}")
    # ====================================================================

    # TODO: plot the results on the log-log scale.
    # ====================================================================
    plt.figure(figsize=(9, 6))
    plt.loglog(Ns, mc_errors, marker="o", label="MC")
    plt.loglog(Ns, cv_h1_errors, marker="o", label="CV h1(x)=x")
    plt.loglog(Ns, cv_h2_errors, marker="o", label="CV h2(x)=1+x")
    plt.loglog(Ns, cv_h3_errors, marker="o", label="CV h3(x)=1+x+x^2/2")
    plt.loglog(
        Ns, is_beta_51_errors, marker="o", label="IS Beta(alpha=5, beta=1)"
    )
    plt.loglog(
        Ns,
        is_beta_05_errors,
        marker="o",
        label="IS Beta(alpha=0.5, beta=0.5)",
    )
    plt.xlabel("Number of samples N")
    plt.ylabel("Absolute error")
    plt.title("Assignment 3: Monte Carlo variants")
    plt.grid(True, which="both", ls="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()
    # ====================================================================
