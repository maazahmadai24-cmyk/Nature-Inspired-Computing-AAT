"""
Nature Inspired Computing (24AM5PCNIC) - AAT
Comparative Analysis of Genetic Algorithm (GA) and Particle Swarm
Optimization (PSO) for Function Optimization Using Python Simulation.

Minimizes the 10-dimensional Sphere function with both algorithms and
saves the convergence plot and final-fitness bar chart to ./results/.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

DIM = 10
POP = 30
ITERS = 100
LOW, HIGH = -5.12, 5.12

def sphere(x):
    return np.sum(x ** 2)

def genetic_algorithm(seed):
    rng = np.random.default_rng(seed)
    pop = rng.uniform(LOW, HIGH, (POP, DIM))
    fitness = np.array([sphere(x) for x in pop])
    history = [fitness.min()]

    for _ in range(ITERS):
        new_pop = [pop[np.argmin(fitness)].copy()]  # elitism

        while len(new_pop) < POP:
            ids = rng.integers(0, POP, 3)
            p1 = pop[ids[np.argmin(fitness[ids])]]
            ids = rng.integers(0, POP, 3)
            p2 = pop[ids[np.argmin(fitness[ids])]]

            alpha = rng.uniform(-0.25, 1.25, DIM)
            child = alpha * p1 + (1 - alpha) * p2

            if rng.random() < 0.25:
                child += rng.normal(0, 0.15 * (HIGH-LOW), DIM)

            new_pop.append(np.clip(child, LOW, HIGH))

        pop = np.array(new_pop)
        fitness = np.array([sphere(x) for x in pop])
        history.append(fitness.min())

    return history

def particle_swarm(seed):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(LOW, HIGH, (POP, DIM))
    vel = rng.uniform(-1, 1, (POP, DIM))

    pbest = pos.copy()
    pbest_fit = np.array([sphere(x) for x in pos])
    g = np.argmin(pbest_fit)
    gbest = pbest[g].copy()
    best_value = pbest_fit[g]
    history = [best_value]

    for t in range(ITERS):
        w = 0.9 - 0.5 * t / (ITERS - 1)
        r1 = rng.random((POP, DIM))
        r2 = rng.random((POP, DIM))

        vel = (w * vel
               + 1.7 * r1 * (pbest - pos)
               + 1.7 * r2 * (gbest - pos))
        vel = np.clip(vel, -2, 2)
        pos = np.clip(pos + vel, LOW, HIGH)

        values = np.array([sphere(x) for x in pos])
        improved = values < pbest_fit
        pbest[improved] = pos[improved]
        pbest_fit[improved] = values[improved]

        g = np.argmin(pbest_fit)
        if pbest_fit[g] < best_value:
            best_value = pbest_fit[g]
            gbest = pbest[g].copy()

        history.append(best_value)

    return history

# Repeat the experiment with independent random seeds.
RUNS = 10
ga_runs = np.array([genetic_algorithm(1000+i) for i in range(RUNS)])
pso_runs = np.array([particle_swarm(2000+i) for i in range(RUNS)])

ga_mean = ga_runs.mean(axis=0)
pso_mean = pso_runs.mean(axis=0)

print("GA mean final value:", ga_runs[:, -1].mean())
print("PSO mean final value:", pso_runs[:, -1].mean())
print("GA std deviation:", ga_runs[:, -1].std(ddof=1))
print("PSO std deviation:", pso_runs[:, -1].std(ddof=1))

plt.semilogy(np.maximum(ga_mean, 1e-12), label="GA")
plt.semilogy(np.maximum(pso_mean, 1e-12), label="PSO")
plt.xlabel("Iteration")
plt.ylabel("Best objective value (log scale)")
plt.title("GA vs PSO: Average convergence")
plt.grid(True)
plt.legend()
plt.savefig("results/convergence.png", dpi=150, bbox_inches="tight")
plt.show()

plt.bar(["GA", "PSO"],
        [ga_runs[:, -1].mean(), pso_runs[:, -1].mean()])
plt.ylabel("Mean final objective value")
plt.title("Final solution quality")
plt.savefig("results/final_fitness.png", dpi=150, bbox_inches="tight")
plt.show()
