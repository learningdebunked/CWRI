#!/usr/bin/env python3
"""
Federated learning and privacy experiments (Table 4).

Why this script exists
----------------------
The manuscript reports a federated AUC of 0.856, an epsilon sweep, a
membership-inference attack success rate of 52.3%, and client-dropout
degradation figures. None of these had producing code in the repository, and
two of the stated configuration choices did not match the implementation:
the manuscript specifies Dirichlet alpha=0.5 partitioning while the code
partitioned by label-sorted shards, and no membership-inference attack existed
at all.

This script supplies the missing experiments. Dirichlet partitioning has been
added to FederatedLearning.partition_data (Hsu et al., arXiv:1909.06335), and a
standard confidence-threshold membership-inference attack (Shokri et al.,
IEEE S&P 2017) is implemented below. Differential privacy uses Opacus.

These are reimplementations. The numbers they produce are NOT the numbers
originally reported, and the manuscript reports these in their place.

Outputs
-------
results/federated_privacy.csv
"""

import sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from src.data.synthetic_generator import SyntheticDataGenerator

SEED = 42
N_CLIENTS = 10
PER_CLIENT = 3000
ROUNDS = 50
LOCAL_EPOCHS = 1
ALPHA = 0.5
DELTA = 1e-5
NOISE_MULTIPLIERS = [8.0, 4.0, 2.0, 1.2, 0.8]

FEATURES = ["age", "gender", "bmi", "systolic_bp", "total_cholesterol",
            "hdl_cholesterol", "fasting_glucose", "smoker",
            "exercise_propensity", "diet_quality_base"]


def build_cohort(n):
    np.random.seed(SEED)
    gen = SyntheticDataGenerator(random_seed=SEED)
    df = gen.generate_participant_profiles(n_participants=n, include_cvd_outcome=True)
    y = (df["cvd_risk_score"] > df["cvd_risk_score"].median()).astype(int).values \
        if "cvd_outcome" not in df.columns else df["cvd_outcome"].astype(int).values
    X = df[FEATURES].values.astype(np.float32)
    return X, y


def mlp(d):
    return nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(32, 1))


def train_local(model, Xc, yc, epochs=LOCAL_EPOCHS, noise_multiplier=None):
    """
    Train one client. If noise_multiplier is given, train under DP-SGD.

    Privacy is accounted over the whole composition (every client, every round)
    by the caller, not per call, so that the reported epsilon is the total
    budget rather than a per-round one.
    """
    model = model.train()
    ds = torch.utils.data.TensorDataset(torch.tensor(Xc), torch.tensor(yc, dtype=torch.float32))
    dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.BCEWithLogitsLoss()
    steps = 0
    if noise_multiplier is not None:
        from opacus import PrivacyEngine
        pe = PrivacyEngine(accountant="rdp")
        model, opt, dl = pe.make_private(
            module=model, optimizer=opt, data_loader=dl,
            noise_multiplier=noise_multiplier, max_grad_norm=1.0)
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            loss = crit(model(xb).squeeze(-1), yb)
            loss.backward()
            opt.step()
            steps += 1
    sd = {k.replace("_module.", ""): v for k, v in model.state_dict().items()}
    return sd, steps, (len(dl.dataset), 128)


def federated(Xtr, ytr, Xte, yte, partition, noise_multiplier=None, dropout=0.0, seed=SEED):
    """FedAvg over N_CLIENTS. Returns (test AUC, global model)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    gm = mlp(d)
    acct_steps, acct_rate = 0, 0.0
    for rnd in range(ROUNDS):
        live = [c for c in range(len(partition)) if rng.random() >= dropout]
        if not live:
            continue
        states, sizes = [], []
        for c in live:
            idx = partition[c]
            if len(idx) < 64 or len(np.unique(ytr[idx])) < 2:
                continue
            lm = mlp(d); lm.load_state_dict(gm.state_dict())
            sd, st, (n_c, bs) = train_local(lm, Xtr[idx], ytr[idx],
                                            noise_multiplier=noise_multiplier)
            states.append(sd); sizes.append(len(idx))
            acct_steps += st; acct_rate = max(acct_rate, bs / n_c)
        if not states:
            continue
        w = np.array(sizes, dtype=float); w /= w.sum()
        new = {}
        for k in states[0]:
            new[k] = sum(float(wi) * st[k].float() for wi, st in zip(w, states))
        gm.load_state_dict(new)
    gm.eval()
    with torch.no_grad():
        p = torch.sigmoid(gm(torch.tensor(Xte)).squeeze(-1)).numpy()
    eps = None
    if noise_multiplier is not None:
        from opacus.accountants import RDPAccountant
        acc = RDPAccountant()
        for _ in range(acct_steps):
            acc.step(noise_multiplier=noise_multiplier, sample_rate=acct_rate)
        eps = acc.get_epsilon(delta=DELTA)
    return roc_auc_score(yte, p), gm, eps


def centralized(Xtr, ytr, Xte, yte, seed=SEED):
    torch.manual_seed(seed)
    m = mlp(Xtr.shape[1])
    train_local(m, Xtr, ytr, epochs=20)
    m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(torch.tensor(Xte)).squeeze(-1)).numpy()
    return roc_auc_score(yte, p), m


def membership_inference(model, X_members, y_members, X_non, y_non):
    """
    Confidence-threshold membership-inference attack (Shokri et al., 2017).

    The adversary has black-box access and predicts 'member' when the model's
    loss on a record falls below a threshold. The threshold is chosen on a
    balanced evaluation set, so 50% is the random baseline. Returns the best
    achievable balanced accuracy, which is the strongest form of this attack.
    """
    model.eval()
    crit = nn.BCEWithLogitsLoss(reduction="none")
    def losses(X, y):
        with torch.no_grad():
            lo = model(torch.tensor(X)).squeeze(-1)
            return crit(lo, torch.tensor(y, dtype=torch.float32)).numpy()
    n = min(len(X_members), len(X_non))
    lm = losses(X_members[:n], y_members[:n])
    ln = losses(X_non[:n], y_non[:n])
    cand = np.unique(np.concatenate([lm, ln]))
    if len(cand) > 2000:
        cand = np.quantile(cand, np.linspace(0, 1, 2000))
    best = 0.5
    for t in cand:
        acc = 0.5 * ((lm <= t).mean() + (ln > t).mean())
        best = max(best, acc)
    return best, n


def sigma_for_target(target_eps, rounds, partition, per_client_batch=128):
    """
    Noise multiplier needed to hit a TOTAL epsilon over the whole composition.

    Steps compose across every client and every round, so reaching a small total
    budget requires either very few rounds or very large noise. This is the
    calculation the manuscript's stated epsilon=1.0 depends on.
    """
    from opacus.accountants.utils import get_noise_multiplier
    steps, rate = 0, 0.0
    for idx in partition:
        n = len(idx)
        if n < 64:
            continue
        b = int(np.ceil(n / per_client_batch))
        steps += b * rounds
        rate = max(rate, per_client_batch / n)
    return get_noise_multiplier(target_epsilon=target_eps, target_delta=DELTA,
                                sample_rate=rate, steps=steps), steps, rate


def main():
    n_total = N_CLIENTS * PER_CLIENT
    X, y = build_cohort(int(n_total / 0.8))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    Xtr, ytr = Xtr[:n_total], ytr[:n_total]
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32)

    print("=" * 78)
    print("Federated learning and privacy experiments (reimplemented)")
    print("=" * 78)
    print(f"synthetic cohort: train {len(Xtr):,} ({N_CLIENTS} clients x {PER_CLIENT:,}) | "
          f"test {len(Xte):,} | event rate {y.mean()*100:.1f}%")
    print(f"rounds {ROUNDS} | local epochs {LOCAL_EPOCHS} | Dirichlet alpha {ALPHA} | delta {DELTA}")
    print()

    # FederatedLearning.partition_data returns client data, not indices; this
    # reproduces the same Dirichlet draw over indices so that client membership
    # can be tracked for the membership-inference attack.
    np.random.seed(SEED)
    idx_all = np.arange(len(Xtr))
    splits = [[] for _ in range(N_CLIENTS)]
    for cls in np.unique(ytr):
        ci = idx_all[ytr == cls]; np.random.shuffle(ci)
        props = np.random.dirichlet(np.repeat(ALPHA, N_CLIENTS))
        cuts = (np.cumsum(props) * len(ci)).astype(int)[:-1]
        for c, part in enumerate(np.split(ci, cuts)):
            splits[c].extend(part.tolist())
    partition = [np.array(sorted(s), dtype=int) for s in splits]
    print("client sizes:", [len(p) for p in partition])
    print("client event rates:", [f"{ytr[p].mean():.2f}" if len(p) else "-" for p in partition])
    print()

    rows = []

    print("1) Centralized baseline and federated (no DP)")
    print("-" * 78)
    auc_c, m_c = centralized(Xtr, ytr, Xte, yte)
    print(f"  centralized            AUC {auc_c:.4f}")
    auc_f, m_f, _ = federated(Xtr, ytr, Xte, yte, partition)
    print(f"  federated (no DP)      AUC {auc_f:.4f}   delta {auc_f-auc_c:+.4f}")
    rows += [{"experiment": "centralized", "epsilon": None, "auc": auc_c},
             {"experiment": "federated_noDP", "epsilon": None, "auc": auc_f}]
    print()

    print("2) Privacy-utility sweep (federated + DP-SGD)")
    print("-" * 78)
    print(f"{'sigma':>7}{'total eps':>12}{'AUC':>10}{'vs no-DP':>11}")
    print("-" * 78)
    dp_models = {}
    for sig in NOISE_MULTIPLIERS:
        a, m, eps = federated(Xtr, ytr, Xte, yte, partition, noise_multiplier=sig)
        dp_models[sig] = (m, eps)
        print(f"{sig:>7.1f}{eps:>12.2f}{a:>10.4f}{a-auc_f:>+11.4f}")
        rows.append({"experiment": "federated_DP", "sigma": sig, "epsilon": eps, "auc": a})
    print()

    print("3) Reaching the stated privacy budget of epsilon = 1.0")
    print("-" * 78)
    for target, rnds in [(1.0, ROUNDS), (1.0, 5), (5.0, 5)]:
        try:
            sig, steps, rate = sigma_for_target(target, rnds, partition)
        except Exception as e:
            print(f"  target eps {target} over {rnds} rounds: UNREACHABLE ({e})")
            rows.append({"experiment": "target_eps", "epsilon": target,
                         "rounds": rnds, "auc": None, "note": "unreachable"})
            continue
        saved = globals()["ROUNDS"]
        globals()["ROUNDS"] = rnds
        a, _, eps_act = federated(Xtr, ytr, Xte, yte, partition, noise_multiplier=sig)
        globals()["ROUNDS"] = saved
        print(f"  target eps {target} over {rnds:>2} rounds: sigma {sig:.2f} -> "
              f"actual eps {eps_act:.2f}, AUC {a:.4f}")
        rows.append({"experiment": "target_eps", "epsilon": eps_act, "sigma": sig,
                     "rounds": rnds, "auc": a})
    print()

    print("4) Membership inference attack (balanced, 50% = random)")
    print("-" * 78)
    mia_c, n_mia = membership_inference(m_c, Xtr, ytr, Xte, yte)
    print(f"  centralized model            {mia_c*100:.1f}%   (n={n_mia:,} per group)")
    rows.append({"experiment": "mia_centralized", "epsilon": None, "auc": mia_c})
    for sig in [NOISE_MULTIPLIERS[2]]:
        m_dp, eps_dp = dp_models[sig]
        mia_d, _ = membership_inference(m_dp, Xtr, ytr, Xte, yte)
        print(f"  federated + DP (eps={eps_dp:.2f})   {mia_d*100:.1f}%")
        rows.append({"experiment": "mia_federated_DP", "sigma": sig,
                     "epsilon": eps_dp, "auc": mia_d})
    print()

    print("5) Client dropout (federated, no DP)")
    print("-" * 78)
    for dr in [0.10, 0.20]:
        a, _, _ = federated(Xtr, ytr, Xte, yte, partition, dropout=dr)
        print(f"  {int(dr*100)}% dropout             AUC {a:.4f}   degradation {auc_f-a:+.4f}")
        rows.append({"experiment": f"dropout_{int(dr*100)}pct", "epsilon": None, "auc": a})

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("results/federated_privacy.csv", index=False)
    print("\nwrote results/federated_privacy.csv")


if __name__ == "__main__":
    main()
