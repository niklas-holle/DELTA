"""DynSSM*, minimal: our unofficial re-implementation of DynSSM (Arrafi et al. 2026, arXiv:2605.08489; the authors' code is
not public, assumptions and deviations are listed in README.md) under the DynSSM protocol on
the RACECAR data, one seed. Training: one-step pairs of Putnam run2_1 + 2 x run4_2 (window and target at v_x >= 5 m/s),
Adam, batch 128, 100 epochs; kept is the epoch with the smallest one-step loss on Putnam run4_1. Test: recursive rollout
(prediction enters the window, inputs from the recording, positions on a flat plane) from every start of LVMS A and B
with 14 rows of history; mean position error after 15 (0.6 s) and 50 steps (2 s), without and with DELTA. DELTA is the
observer of delta_min.py, fed with the one-step residuals of the network that are known before each start.
Data: deep_dynamics/data/ of the Deep Dynamics repository (github.com/linklab-uva/deep-dynamics, commit 88c85653).
Usage: python dynssm_min.py <path to deep-dynamics/deep_dynamics/data> [seed]"""
import sys
import numpy as np
import torch
from torch import nn
import delta_min as dm              # DELTA: the same observer as for the physics host
DATA = (sys.argv[1] if len(sys.argv) > 1 else 'deep_dynamics/data') + '/'
M, LF, LR, HCG, G, DT, H, DEV = 790.0, 1.248, 1.7328, 0.3, 9.81, 0.04, 15, 'cuda' if torch.cuda.is_available() else 'cpu'
LO = np.array([5, .5, 100, -2, 5, .5, 100, -2, 100, 0, .1, .1, 500, -.02, -300, -.02, -300])   # Bf Cf Df Ef Br Cr Dr Er
HI = np.array([30, 2, 1e4, 0, 30, 2, 1e4, 0, 1e4, 1, 1.4, 1, 2000, .02, 300, .02, 300])       # Cm1 Cm2 Cr0 Cr2 Iz Shf Svf Shr Svr
COLS = ('vx', 'vy', 'r', 'thr', 'steer', 'thr_cmd', 'steer_cmd')
def load(name):                     # DDM signals: thr = throttle/100 or -brake/2757.9, cmd = change to the next row
    f = DATA + name + '.csv'
    a = dict(zip([c.split('(')[0].strip() for c in open(f).readline().lstrip('#').strip().split(',')], np.loadtxt(f, delimiter=',', skiprows=1).T))
    thr = np.where(a['brake_ped_cmd'] > 0.0, -a['brake_ped_cmd'] / 2757.89990234, a['throttle_ped_cmd'] / 100.0)
    return dict(vx=a['vx'], vy=a['vy'], r=a['omega'], thr=thr, steer=a['delta'], thr_cmd=np.r_[np.diff(thr), 0.0],
                steer_cmd=np.r_[np.diff(a['delta']), 0.0], x=a['x'], y=a['y'], psi=a['phi'])
def win(d, rows):                   # windows (S, 15, 7) of the rows r-14 .. r
    return np.stack([d[c][np.asarray(rows)[:, None] + np.arange(1 - H, 1)] for c in COLS], -1)
def onestep(names):                 # one-step pairs, all window rows and the target at least 5 m/s
    F, Y = [], []
    for d in map(load, names):
        r = np.arange(H - 1, len(d['vx']) - 1)
        r = r[(d['vx'][r[:, None] + np.arange(1 - H, 2)] >= 5.0).all(axis=1)]
        F.append(win(d, r)), Y.append(np.stack([d[c][r + 1] for c in COLS[:3]], -1))
    return np.concatenate(F).astype(np.float32), np.concatenate(Y).astype(np.float32)
def ode(x, p):                      # physics layer, Eq. 1-13 and 32, on the last raw row x (S, 7)
    Bf, Cf, Df, Ef, Br, Cr, Dr, Er, Cm1, Cm2, Cr0, Cr2, Iz, Shf, Svf, Shr, Svr = p.unbind(-1)
    vx, vy, r, thr, st = x[:, 0], x[:, 1], x[:, 2], x[:, 3] + x[:, 5], x[:, 4] + x[:, 6]
    af, ar = st - torch.atan2(LF * r + vy, torch.abs(vx)) + Shf, torch.atan2(LR * r - vy, torch.abs(vx)) + Shr
    Frx = (Cm1 - Cm2 * vx) * thr - Cr0 - Cr2 * vx ** 2
    ax = Frx / M                    # each intermediate once, so that the gradients add up as in the full implementation
    Fzf, Fzr = (M * G * LR - HCG * M * ax) / (LF + LR), (M * G * LF + HCG * M * ax) / (LF + LR)
    tire = lambda a, B, C, D, E, Sv, Fz: (Sv + D * torch.sin(C * torch.atan((b := B * a) - E * (b - torch.atan(b))))) * Fz / (M * G / 2.0)
    Ff, Fr = tire(af, Bf, Cf, Df, Ef, Svf, Fzf), tire(ar, Br, Cr, Dr, Er, Svr, Fzr)
    return x[:, :3] + DT * torch.stack([(Frx - Ff * torch.sin(st)) / M + vy * r, (Fr + Ff * torch.cos(st)) / M - vx * r,
                                        (LF * Ff * torch.cos(st) - LR * Fr) / Iz], -1)
def mlp(*d): return nn.Sequential(*[m for a, b in zip(d, d[1:]) for m in (nn.Linear(a, b), nn.Mish())])
class DynSSM(nn.Module):            # layer sizes back-calculated from the parameter counts in Tab. IV of the DynSSM paper
    def __init__(s, F, Y):
        super().__init__()
        f = F.reshape(-1, 7)
        for k, v in dict(lo=LO, hi=HI, theta0=(LO + HI) / 2, mean=f.mean(0), std=np.maximum(f.std(0), 1e-6), s_y=np.maximum(Y.std(0), 1e-6),
                         s_delta=np.maximum((Y - F[:, -1, :3]).std(0), 1e-6)).items():
            s.register_buffer(k, torch.as_tensor(np.asarray(v), dtype=torch.float32).clone())
        s.gru, s.B, s.C = nn.GRU(7, 48, batch_first=True), nn.Linear(7, 64), nn.Linear(64, 16)
        a = torch.linspace(0.5, 0.995, 64)
        s.w = nn.Parameter(torch.log(a / (1 - a)))
        s.fuse, s.cond, s.head = mlp(71, 128, 128), mlp(135, 128), nn.Linear(128, 17)
        s.res, s.r_out, s.g_out = mlp(158, 128, 64), nn.Linear(64, 3), nn.Linear(64, 3)
    def forward(s, x):              # raw window (S, 15, 7) -> next (vx, vy, r), normalised coefficients
        xn, a = (x - s.mean) / s.std, torch.sigmoid(s.w)
        k = torch.arange(H - 1, -1, -1, device=x.device, dtype=x.dtype)
        f_ssm = s.C((s.B(xn) * (a[None, :] ** k[:, None] * (1 - a)[None, :])).sum(1))         # diagonal SSM
        c = s.cond(torch.cat([s.fuse(torch.cat([f_ssm, s.gru(xn)[0][:, -1], xn[:, -1]], -1)), xn[:, -1]], -1))
        th = torch.clamp(s.theta0 + torch.tanh(s.head(c)) * (s.hi - s.lo), s.lo, s.hi)      # bounded coefficients
        tt, sp = (th - s.theta0) / (s.hi - s.lo), ode(x[:, -1], th)
        e = s.res(torch.cat([c, tt, x[:, -1], sp, sp - x[:, -1, :3]], -1))                  # gated residual
        return sp + s.s_delta * torch.sigmoid(s.g_out(e)) * s.r_out(e), tt
def loss(m, x, y):                  # L_pred and L_theta
    s, tt = m(x)
    return (((s - y) / m.s_y) ** 2).mean(), 1e-3 * (tt ** 2).mean()
def train(seed=42, epochs=100, bs=128):
    F, Y = onestep(['Putnam_park2023_run2_1'] + 2 * ['Putnam_park2023_run4_2'])
    FV, YV = (torch.as_tensor(v, device=DEV) for v in onestep(['Putnam_park2023_run4_1']))
    torch.manual_seed(seed)
    rng, m = np.random.default_rng(seed), DynSSM(F, Y).to(DEV)
    F, Y = torch.as_tensor(F, device=DEV), torch.as_tensor(Y, device=DEV)
    opt, best = torch.optim.Adam(m.parameters(), lr=1e-3, capturable=DEV == 'cuda'), (np.inf, 0, None)
    def step(i): opt.zero_grad(); sum(loss(m, F[i], Y[i])).backward(); opt.step()
    for w in range(3): step(slice(w * bs, (w + 1) * bs))           # three warm-up steps, as the CUDA-graph training of the paper
    for ep in range(1, epochs + 1):
        p = torch.as_tensor(rng.permutation(len(F)), device=DEV)
        for b in range(0, len(p) - bs + 1, bs): step(p[b:b + bs])
        with torch.no_grad(): v = sum(float(loss(m, FV[j:j + 8192], YV[j:j + 8192])[0]) * len(FV[j:j + 8192]) for j in range(0, len(FV), 8192)) / len(FV)
        if v < best[0]: best = (v, ep, {k: t.clone() for k, t in m.state_dict().items()})
    m.load_state_dict(best[2])
    return m, best[1]
@torch.no_grad()
def residuals(m, d, R):             # one-step residuals (v_{j+1} - f(window j)) / dt of the rows R, the input of DELTA
    o = torch.cat([m(torch.tensor(win(d, R[j:j + 8192]), dtype=torch.float32, device=DEV))[0] for j in range(0, len(R), 8192)])
    o = torch.stack([o[:, 0].clamp(min=0.1), o[:, 1], o[:, 2]], -1).double().cpu().numpy()
    return (np.stack([d[c][R + 1] for c in COLS[:3]], -1) - o) / DT
@torch.no_grad()
def rollout(m, d, s, tab=None, rec=None, K=50):    # displacement (S, K): prediction enters the window, recorded inputs, flat
    X = torch.tensor(win(d, s), dtype=torch.float32, device=DEV)
    i = np.asarray(s)[:, None] + 1 + np.arange(K)
    U = torch.tensor(np.stack([d['thr_cmd'][i], d['steer_cmd'][i]], -1), dtype=torch.float32, device=DEV)
    x, y, psi = (torch.tensor(d[c][s], dtype=torch.float32, device=DEV) for c in ('x', 'y', 'psi'))
    vx, vy, r, P = X[:, -1, 0], X[:, -1, 1], X[:, -1, 2], []
    if tab is not None:             # DELTA, Eq. 7: table at the predicted state plus the decaying fast term
        tab, a = torch.tensor(tab, dtype=torch.float32, device=DEV), torch.arange(len(s), device=DEV)
        VB, AB = (torch.tensor(b, dtype=torch.float32, device=DEV) for b in ([10, 20, 30, 40, 50, 60], [2, 6, 12]))
        look = lambda v, w: tab[a, torch.bucketize(v.contiguous(), VB, right=True) * 4 + torch.bucketize((v * w).abs(), AB, right=True)]
        has, ins = torch.tensor(np.isfinite(rec).all(1), device=DEV), torch.tensor(np.nan_to_num(rec), dtype=torch.float32, device=DEV)
        d0 = torch.where(has[:, None], ins - look(vx, r), torch.zeros_like(ins))
    for t in range(K):
        n = m(X)[0]
        x, y, psi = x + DT * (vx * torch.cos(psi) - vy * torch.sin(psi)), y + DT * (vx * torch.sin(psi) + vy * torch.cos(psi)), psi + DT * r
        vx, vy, r, c = n[:, 0].clamp(min=0.1), n[:, 1], n[:, 2], None if tab is None else look(vx, r) + d0 * float(np.exp(-t * DT / dm.TAU))
        if c is not None: vx, vy, r = vx + DT * c[:, 0], vy + DT * c[:, 1], r + DT * c[:, 2]
        X = torch.cat([X[:, 1:], torch.cat([torch.stack([vx, vy, r, X[:, -1, 3] + X[:, -1, 5], X[:, -1, 4] + X[:, -1, 6]], -1), U[:, t]], -1)[:, None]], 1)
        P.append(torch.stack([x, y], -1))
    P = torch.stack(P, 1).cpu().numpy()
    return np.hypot(P[..., 0] - d['x'][i], P[..., 1] - d['y'][i])
def evaluate(m):                    # FDE after 15 and 50 steps over every start of LVMS A and B, without and with DELTA
    e = {'DynSSM*': [], 'DynSSM* + DELTA': []}
    for name in ('LVMS_23_01_04_A', 'LVMS_23_01_04_B'):
        raw = load(name)
        d = {k: np.r_[v, np.repeat(v[-1], 35)] for k, v in raw.items()}       # 35 copies of the last row for the 2 s horizon
        S, R = np.arange(H - 1, len(raw['vx']) - 15), np.arange(H - 1, len(raw['vx']) - 1)
        tab, rec = dm.observer(S, R, residuals(m, raw, R), dm.cell(raw['vx'][R], raw['r'][R]))   # residuals known before each start
        for j in range(0, len(S), 2048):
            e['DynSSM*'].append(rollout(m, d, S[j:j + 2048]))
            e['DynSSM* + DELTA'].append(rollout(m, d, S[j:j + 2048], tab[j:j + 2048], rec[j:j + 2048]))
    return {k: (np.concatenate(v)[:, 14].mean(), np.concatenate(v)[:, 49].mean()) for k, v in e.items()}
if __name__ == '__main__':
    m, ep = train(seed=int(sys.argv[2]) if len(sys.argv) > 2 else 42)
    print(f'epoch {ep}, FDE 0.6 s / 2 s [m] over the starts of LVMS A and B:')
    for k, (f15, f50) in evaluate(m.eval()).items():
        print(f'  {k:16s} {f15:.4f} / {f50:.4f}')
