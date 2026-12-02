"""Dataset for DSC611 PA2: solutions evaluated by NSGA-II on DTLZ2 (3 objectives, 10 decision variables),
the same benchmark setting as the GNNAEA paper (Wang et al., CEC 2024).
Each row = one evaluated candidate solution. Features = the 10 decision variables only.
Label = how good the solution is, from non-dominated sorting rank over the whole archive.
Usage: python generate_dtlz_dataset.py [pop] [generations] [seed]"""
import sys, numpy as np, pandas as pd
from scipy.stats import qmc

D, M = 10, 3
def dtlz2(X):
    g = ((X[:, M-1:] - 0.5) ** 2).sum(1)
    c, s = np.cos(X * np.pi / 2), np.sin(X * np.pi / 2)
    f = np.column_stack([(1+g)*c[:,0]*c[:,1], (1+g)*c[:,0]*s[:,1], (1+g)*s[:,0]])
    return f, g

def nd_sort(F):
    """Return front rank (1 = non-dominated) for every row of F (minimisation)."""
    n = len(F); dom = (F[:, None, :] <= F[None, :, :]).all(2) & (F[:, None, :] < F[None, :, :]).any(2)  # dom[i,j]: i dominates j
    cnt = dom.sum(0); rank = np.zeros(n, int); cur = np.where(cnt == 0)[0]; r = 1
    while len(cur):
        rank[cur] = r; cnt = cnt - dom[cur].sum(0); cnt[cur] = -1; r += 1
        cur = np.where(cnt == 0)[0]
    return rank

def crowding(F, rank):
    cd = np.zeros(len(F))
    for r in np.unique(rank):
        idx = np.where(rank == r)[0]
        if len(idx) <= 2: cd[idx] = np.inf; continue
        for m in range(F.shape[1]):
            o = idx[np.argsort(F[idx, m])]; span = F[o[-1], m] - F[o[0], m] + 1e-12
            cd[o[0]] = cd[o[-1]] = np.inf; cd[o[1:-1]] += (F[o[2:], m] - F[o[:-2], m]) / span
    return cd

def variation(P, rng, eta_c=15, eta_m=20):
    n = len(P); idx = rng.permutation(n); Q = []
    for a, b in zip(idx[0::2], idx[1::2]):
        p1, p2 = P[a], P[b]; u = rng.random(D); beta = np.where(u <= .5, (2*u)**(1/(eta_c+1)), (1/(2*(1-u)))**(1/(eta_c+1)))
        Q += [np.clip(.5*((1+beta)*p1 + (1-beta)*p2), 0, 1), np.clip(.5*((1-beta)*p1 + (1+beta)*p2), 0, 1)]
    Q = np.array(Q); mut = rng.random(Q.shape) < 1/D; u = rng.random(Q.shape)
    delta = np.where(u < .5, (2*u)**(1/(eta_m+1)) - 1, 1 - (2*(1-u))**(1/(eta_m+1)))
    return np.clip(Q + mut * delta, 0, 1)

def main(pop=60, gens=20, seed=2026):
    rng = np.random.default_rng(seed)
    P = qmc.LatinHypercube(d=D, seed=seed).random(pop); FP, _ = dtlz2(P)
    archive = [(P.copy(), 0)]
    for gen in range(1, gens + 1):
        Q = variation(P, rng); FQ, _ = dtlz2(Q); archive.append((Q.copy(), gen))
        R = np.vstack([P, Q]); FR = np.vstack([FP, FQ]); rk = nd_sort(FR); cd = crowding(FR, rk)
        order = np.lexsort((-cd, rk))[:pop]; P, FP = R[order], FR[order]
    X = np.vstack([a for a, _ in archive]); gen_idx = np.concatenate([[g]*len(a) for a, g in archive])
    F, g = dtlz2(X); rank = nd_sort(F)
    df = pd.DataFrame(X, columns=[f"x{i+1}" for i in range(D)])
    df["f1"], df["f2"], df["f3"] = F.T; df["g_distance"] = g; df["generation"] = gen_idx; df["front_rank"] = rank
    df.insert(0, "solution_id", range(len(df))); df.to_csv("dtlz2_nsga2_archive.csv", index=False)
    print(df.shape); print("front rank counts:", df.front_rank.value_counts().sort_index().to_dict())
    print(df.groupby("generation").front_rank.mean().round(2).to_dict())

if __name__ == "__main__":
    a = sys.argv[1:]; main(int(a[0]) if a else 60, int(a[1]) if len(a) > 1 else 20, int(a[2]) if len(a) > 2 else 2026)
