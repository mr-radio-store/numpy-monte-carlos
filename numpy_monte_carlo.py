# =====================================
# Dynamic Monte Carlo Simulation (Pi + 2D Gaussian)
# =====================================

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Headless-safe for RPi5
import matplotlib.pyplot as plt

# -------------------------------------
# 1. Parameters
# -------------------------------------
N_total = 50000        # Total random points
batch_size = 5000      # Points added per iteration
np.random.seed(42)

# Storage for estimates
pi_estimates = []
prob_estimates = []

# Prepare figure
plt.figure(figsize=(10,10))
plt.title("Dynamic Monte Carlo Simulation – Pi & 2D Gaussian")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.grid(True)

# -------------------------------------
# 2. Simulation loop (dynamic accumulation)
# -------------------------------------
x_total = np.array([])
y_total = np.array([])
x_gauss_total = np.array([])
y_gauss_total = np.array([])

for i in range(0, N_total, batch_size):
    # Uniform points for Pi estimation
    x_batch = np.random.rand(batch_size)
    y_batch = np.random.rand(batch_size)
    inside_circle = (x_batch**2 + y_batch**2) < 1

    # Update totals
    x_total = np.concatenate((x_total, x_batch))
    y_total = np.concatenate((y_total, y_batch))

    # Pi estimate
    pi_est = 4 * np.sum(x_total**2 + y_total**2 < 1) / len(x_total)
    pi_estimates.append(pi_est)

    # Gaussian points
    xg_batch = np.random.normal(0, 1, batch_size)
    yg_batch = np.random.normal(0, 1, batch_size)
    inside_circle_gauss = (xg_batch**2 + yg_batch**2) < 0.5**2
    x_gauss_total = np.concatenate((x_gauss_total, xg_batch))
    y_gauss_total = np.concatenate((y_gauss_total, yg_batch))
    prob_estimates.append(np.sum(x_gauss_total**2 + y_gauss_total**2 < 0.5**2) / len(x_gauss_total))

# -------------------------------------
# 3. Plot final results
# -------------------------------------
# Uniform points for Pi
plt.scatter(x_total[ (x_total**2 + y_total**2) < 1 ],
            y_total[ (x_total**2 + y_total**2) < 1 ],
            color='green', s=1, alpha=0.5, label='Inside Circle (Pi)')
plt.scatter(x_total[ (x_total**2 + y_total**2) >= 1 ],
            y_total[ (x_total**2 + y_total**2) >= 1 ],
            color='red', s=1, alpha=0.5, label='Outside Circle (Pi)')

# Gaussian points (shifted)
plt.scatter(x_gauss_total + 2.5, y_gauss_total + 2.5, color='blue', s=1, alpha=0.5, label='2D Gaussian')

# Annotate final estimates
plt.text(0.05, 1.05, f'Final Pi estimate: {pi_estimates[-1]:.6f}', fontsize=10, color='green')
plt.text(2.5, 3.6, f'Final Gaussian prob: {prob_estimates[-1]:.6f}', fontsize=10, color='blue')

plt.legend(loc='upper right')
plt.tight_layout()

# -------------------------------------
# 4. Save figure
# -------------------------------------
plt.savefig("monte_carlo_dynamic.png", dpi=150)
print("✅ Figure saved as monte_carlo_dynamic.png")
print(f"Final Pi estimate: {pi_estimates[-1]:.6f}")
print(f"Final Gaussian probability inside circle: {prob_estimates[-1]:.6f}")
