# ============================================================
# Genetic Algorithm Experiments – 8 Queens & Map Coloring
# Final Full Version (Abgabefertig)
# ============================================================

import random, time, os
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any
import numpy as np
import pandas as pd

# ============================================================
# Utility functions
# ============================================================

def count_diagonal_conflicts(perm: List[int]) -> int:
    n = len(perm)
    c = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(i - j) == abs(perm[i] - perm[j]):
                c += 1
    return c


def roulette_wheel_select(pop, fits, k=1):
    mn = min(fits)
    off = -mn + 1e-9 if mn <= 0 else 0.0
    shifted = [f + off for f in fits]
    tot = sum(shifted)
    probs = [s / tot for s in shifted] if tot > 0 else [1 / len(pop)] * len(pop)
    idx = np.random.choice(len(pop), size=k, replace=True, p=probs)
    return [pop[i] for i in idx]


def tournament_select(pop, fits, k=3, picks=1):
    out = []
    for _ in range(picks):
        idx = random.sample(range(len(pop)), k)
        best = max(idx, key=lambda i: fits[i])
        out.append(pop[best])
    return out

# ============================================================
# Crossover operators
# ============================================================

def pmx(parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
    """Safe PMX crossover for permutations."""
    n = len(parent1)
    a, b = sorted(random.sample(range(n), 2))
    p1, p2 = parent1[:], parent2[:]
    p1seg = set(p1[a:b + 1])
    p2seg = set(p2[a:b + 1])
    mapAtoB = {p1[i]: p2[i] for i in range(a, b + 1)}
    mapBtoA = {p2[i]: p1[i] for i in range(a, b + 1)}

    def make_child(keep_parent, other_parent, keep_seg_set, forward_map):
        child = [None] * n
        child[a:b + 1] = keep_parent[a:b + 1]
        for i in list(range(0, a)) + list(range(b + 1, n)):
            gene = other_parent[i]
            seen = set()
            while gene in keep_seg_set:
                if gene in seen:
                    break
                seen.add(gene)
                gene = forward_map.get(gene, gene)
            child[i] = gene
        return child

    c1 = make_child(p1, p2, p1seg, mapAtoB)
    c2 = make_child(p2, p1, p2seg, mapBtoA)
    return c1, c2


def ox(parent1: List[int], parent2: List[int]):
    """Safe Order Crossover (OX) that avoids infinite loops."""
    n = len(parent1)
    a, b = sorted(random.sample(range(n), 2))

    def make_child(p1, p2):
        child = [None] * n
        child[a:b + 1] = p1[a:b + 1]
        pos = (b + 1) % n
        added = set(child[a:b + 1])
        for gene in p2:
            if gene not in added:
                child[pos] = gene
                added.add(gene)
                pos = (pos + 1) % n
                if None not in child:
                    break
        for i in range(n):
            if child[i] is None:
                remaining = [x for x in p1 if x not in added]
                child[i] = random.choice(remaining)
                added.add(child[i])
        return child

    return make_child(parent1, parent2), make_child(parent2, parent1)


def one_point_crossover(v1, v2):
    n = len(v1)
    if n == 1:
        return v1[:], v2[:]
    cut = random.randint(1, n - 1)
    return v1[:cut] + v2[cut:], v2[:cut] + v1[cut:]


def uniform_crossover(v1, v2, p=0.5):
    c1, c2 = [], []
    for a, b in zip(v1, v2):
        if random.random() < p:
            c1.append(a)
            c2.append(b)
        else:
            c1.append(b)
            c2.append(a)
    return c1, c2

# ============================================================
# Mutation
# ============================================================

def swap_mutation(perm: List[int]) -> List[int]:
    i, j = random.sample(range(len(perm)), 2)
    out = perm[:]
    out[i], out[j] = out[j], out[i]
    return out


def recolor_mutation(cols: List[int], num_colors: int, conflicted: List[int] = None) -> List[int]:
    cols = cols[:]
    if conflicted and len(conflicted) > 0 and random.random() < 0.8:
        idx = random.choice(conflicted)
    else:
        idx = random.randrange(len(cols))
    old = cols[idx]
    choices = list(range(num_colors))
    if old in choices:
        choices.remove(old)
    if choices:
        cols[idx] = random.choice(choices)
    return cols

# ============================================================
# Problem definitions
# ============================================================

@dataclass
class NQueensProblem:
    n: int = 8
    def random_individual(self):
        p = list(range(self.n))
        random.shuffle(p)
        return p
    def fitness(self, ind):
        total = self.n * (self.n - 1) // 2
        return total - count_diagonal_conflicts(ind)
    def is_goal(self, best_fit):
        return best_fit == (self.n * (self.n - 1) // 2)
    def crossover(self, p1, p2, kind='pmx'):
        return pmx(p1, p2) if kind == 'pmx' else ox(p1, p2)
    def mutate(self, ind):
        return swap_mutation(ind)


@dataclass
class MapColoringProblem:
    edges: List[Tuple[int, int]]
    n: int
    start_colors: int = 5
    big_M: int = 1000
    def random_individual(self):
        return [random.randrange(self.start_colors) for _ in range(self.n)]
    def conflicts_and_colors_used(self, ind):
        c = sum(1 for (u, v) in self.edges if ind[u] == ind[v])
        used = len(set(ind))
        return c, used
    def fitness(self, ind):
        c, used = self.conflicts_and_colors_used(ind)
        return -(self.big_M * c + used)
    def is_goal(self, ind):
        c, _ = self.conflicts_and_colors_used(ind)
        return c == 0
    def crossover(self, p1, p2, kind='uniform'):
        return uniform_crossover(p1, p2) if kind == 'uniform' else one_point_crossover(p1, p2)
    def mutate(self, ind):
        conflicted = set()
        for (u, v) in self.edges:
            if ind[u] == ind[v]:
                conflicted.add(u)
                conflicted.add(v)
        return recolor_mutation(ind, self.start_colors, list(conflicted))

# ============================================================
# GA Framework
# ============================================================

@dataclass
class GAConfig:
    population_size: int = 60
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1
    elitism: int = 2
    selection: str = 'tournament'
    tournament_k: int = 3
    max_generations: int = 600


@dataclass
class GARunResult:
    best_fitness: float
    best_individual: Any
    generations: int
    success: bool
    runtime_sec: float
    extra: Dict[str, Any] = field(default_factory=dict)


def genetic_algorithm(problem, cfg: GAConfig, crossover_kind: str, seed=None) -> GARunResult:
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
    t0 = time.time()

    pop = [problem.random_individual() for _ in range(cfg.population_size)]
    fits = [problem.fitness(ind) for ind in pop]
    best_idx = int(np.argmax(fits))
    best, best_fit = pop[best_idx], fits[best_idx]

    gen = 0
    success = False
    while gen < cfg.max_generations:
        gen += 1
        if cfg.selection == 'tournament':
            parents = tournament_select(pop, fits, k=cfg.tournament_k, picks=cfg.population_size)
        else:
            parents = roulette_wheel_select(pop, fits, k=cfg.population_size)

        offspring = []
        i = 0
        while i < cfg.population_size:
            p1 = parents[i]
            p2 = parents[(i + 1) % cfg.population_size]
            if random.random() < cfg.crossover_rate:
                c1, c2 = problem.crossover(p1, p2, kind=crossover_kind)
            else:
                c1, c2 = p1[:], p2[:]
            if random.random() < cfg.mutation_rate:
                c1 = problem.mutate(c1)
            if random.random() < cfg.mutation_rate:
                c2 = problem.mutate(c2)
            offspring.append(c1)
            if len(offspring) < cfg.population_size:
                offspring.append(c2)
            i += 2

        off_fits = [problem.fitness(ind) for ind in offspring]
        combined = pop + offspring
        combined_fits = fits + off_fits
        elite_idx = np.argsort(combined_fits)[-cfg.elitism:][::-1]
        elites = [combined[i] for i in elite_idx]
        elite_fits = [combined_fits[i] for i in elite_idx]

        remaining = cfg.population_size - cfg.elitism
        rest_idx = np.argsort(off_fits)[-remaining:][::-1]
        pop = elites + [offspring[i] for i in rest_idx]
        fits = elite_fits + [off_fits[i] for i in rest_idx]

        idx = int(np.argmax(fits))
        if fits[idx] > best_fit:
            best_fit = fits[idx]
            best = pop[idx]

        if isinstance(problem, MapColoringProblem):
            if problem.is_goal(best):
                success = True
                break
        else:
            if problem.is_goal(best_fit):
                success = True
                break

    runtime = time.time() - t0
    if isinstance(problem, MapColoringProblem):
        c, u = problem.conflicts_and_colors_used(best)
        extra = {"conflicts": c, "colors_used": u}
    else:
        extra = {"conflicts": count_diagonal_conflicts(best)}
    return GARunResult(best_fit, best, gen, success, runtime, extra)

# ============================================================
# Experiment runner
# ============================================================

def run_experiments(problem, settings_grid, runs_per_setting=100, base_seed=0):
    rows = []
    for sidx, setting in enumerate(settings_grid):
        cfg = setting['cfg']
        cx = setting['crossover']
        for r in range(runs_per_setting):
            seed = base_seed + sidx * 100000 + r
            res = genetic_algorithm(problem, cfg, cx, seed=seed)
            row = {
                "setting_id": sidx, "run": r,
                "selection": cfg.selection, "pop": cfg.population_size,
                "cx_rate": cfg.crossover_rate, "mut_rate": cfg.mutation_rate,
                "elitism": cfg.elitism, "tournament_k": cfg.tournament_k,
                "crossover": cx, "best_fitness": res.best_fitness,
                "generations": res.generations, "success": int(res.success),
                "runtime_sec": res.runtime_sec
            }
            row.update(res.extra)
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, name: str):
    group = ["setting_id", "selection", "pop", "cx_rate", "mut_rate", "elitism", "tournament_k", "crossover"]
    agg = {
        "success_rate": ("success", "mean"),
        "avg_generations": ("generations", "mean"),
        "avg_best_fitness": ("best_fitness", "mean"),
        "avg_runtime_sec": ("runtime_sec", "mean")
    }
    if "conflicts" in df.columns:
        agg["avg_conflicts"] = ("conflicts", "mean")
    if "colors_used" in df.columns:
        agg["avg_colors_used"] = ("colors_used", "mean")
    out = df.groupby(group).agg(**agg).reset_index()
    out["problem"] = name
    return out

# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs("results", exist_ok=True)

    # ---------- 8 Queens ----------
    nq = NQueensProblem(n=8)
    nq_grid = []
    for selection in ["tournament", "roulette"]:
        for crossover in ["pmx", "ox"]:
            for mut in [0.05, 0.1]:
                cfg = GAConfig(population_size=60, crossover_rate=0.9,
                               mutation_rate=mut, elitism=2,
                               selection=selection, tournament_k=3,
                               max_generations=600)
                nq_grid.append({"cfg": cfg, "crossover": crossover})

    nq_df = run_experiments(nq, nq_grid, runs_per_setting=100, base_seed=123)
    nq_sum = summarize(nq_df, "NQueens-8")
    nq_df.to_csv("results/nqueens_runs.csv", index=False)
    nq_sum.to_csv("results/nqueens_summary.csv", index=False)

    # ---------- Map Coloring ----------
    DEFAULT_EDGES = [
        (0, 1), (0, 2), (1, 2), (1, 3),
        (2, 3), (2, 4), (3, 4), (3, 5), (4, 5)
    ]
    mc = MapColoringProblem(edges=DEFAULT_EDGES, n=6, start_colors=5, big_M=1000)
    mc_grid = []
    for selection in ["tournament", "roulette"]:
        for crossover in ["uniform", "one_point"]:
            for mut in [0.10, 0.20]:
                cfg = GAConfig(population_size=60, crossover_rate=0.9,
                               mutation_rate=mut, elitism=2,
                               selection=selection, tournament_k=3,
                               max_generations=600)
                mc_grid.append({"cfg": cfg, "crossover": crossover})

    mc_df = run_experiments(mc, mc_grid, runs_per_setting=100, base_seed=456)
    mc_sum = summarize(mc_df, "MapColoring-6")
    mc_df.to_csv("results/mapcolor_runs.csv", index=False)
    mc_sum.to_csv("results/mapcolor_summary.csv", index=False)


if __name__ == "__main__":
    main()
