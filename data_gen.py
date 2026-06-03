import numpy as np
import torch


# Step 1: Configuration + setup


def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)


# dataset sizes
N_train = 20000
N_val = 5000
N_test = 5000

# noise levels for the two mechanisms
noise_AB = 0.05
noise_BC = 0.05

# set the seed at import time
set_seed(0)


# Step 2: Mechanism 1 (A → B)
def mechanism_AB(A, noise_std=noise_AB):
    """
    A: numpy array of shape (N, 4)
    returns B: numpy array of shape (N, 3)
    """
    A1 = A[:, 0]
    A2 = A[:, 1]
    A3 = A[:, 2]
    A4 = A[:, 3]

    eps = np.random.normal(0, noise_std, size=(A.shape[0], 3))

    B1 = np.sin(A1) + 0.5 * (A2**2) + eps[:, 0]
    B2 = A3 * (1.0 / (1.0 + np.exp(-A4))) + eps[:, 1]  # sigmoid(A4)
    B3 = np.exp(-np.abs(A2)) + 0.1 * A1 + eps[:, 2]

    B = np.column_stack([B1, B2, B3])
    return B


# Step 3: Mechanism 1 under intervention (A → B′)
def mechanism_AB_intervened(A, noise_std=noise_AB):
    """
    A: numpy array of shape (N, 4)
    returns B': numpy array of shape (N, 3)

    Stronger intervention on A → B:
      - Larger phase shift in the sinusoid
      - More aggressive change in quadratic term (plus a small cubic)
      - Stronger scaling in the sigmoid interaction
      - Clearer change in the linear dependence on A1 in B3
    """
    A1 = A[:, 0]
    A2 = A[:, 1]
    A3 = A[:, 2]
    A4 = A[:, 3]

    eps = np.random.normal(0, noise_std, size=(A.shape[0], 3))

    # Original (for reference):
    # B1 = sin(A1) + 0.5 * (A2**2)
    # B2 = A3 * sigmoid(A4)
    # B3 = exp(-|A2|) + 0.1 * A1

    # ---- Stronger intervention ----
    # 1) Bigger phase shift + stronger dependence on A2 (add cubic term)
    # B1p = np.sin(A1 + 1.0) + 0.8 * (A2**2) + 0.15 * (A2**3) + eps[:, 0]

    # # 2) Stronger scaling of the sigmoid interaction, plus a mild extra linear term in A4
    # sigA4 = 1.0 / (1.0 + np.exp(-A4))
    # B2p = 1.4 * A3 * sigA4 + 0.3 * A4 + eps[:, 1]

    # # 3) Change the balance between the exp term and the linear A1 term
    # B3p = 0.7 * np.exp(-np.abs(A2)) - 0.25 * A1 + eps[:, 2]

    # Bp = np.column_stack([B1p, B2p, B3p])

    # ---- Strongest intervention ----

    # 1) Replace sinusoid + polynomial with tanh + exp scaling
    B1p = 1.2 * np.tanh(A1) + 0.5 * np.exp(-0.5 * (A2**2)) + 0.3 * (A1*A2) + eps[:, 0]

    # 2) Replace sigmoid interaction with ReLU and cross-terms
    relu_A4 = np.maximum(A4, 0)
    B2p = 0.8 * relu_A4 * A3 + 0.4 * (A1 * A3) - 0.6 * A2 + eps[:, 1]

    # 3) Flip exponential term, remove linear A1 dependence, add strong cross-term
    B3p = -1.0 * np.exp(-np.abs(A2)) + 0.7 * (A2 * A4) + 0.2 * np.sin(A1 + A3) + eps[:, 2]
    print("AAs")

    Bp = np.column_stack([B1p, B2p, B3p])
    return Bp




# Step 4: Mechanism 2 (B → C)


# fixed weights for Mechanism 2
w1 = np.random.randn(3)
w2 = np.random.randn(3)


def mechanism_BC(B, noise_std=noise_BC):
    """
    B: numpy array of shape (N, 3)
    returns C: numpy array of shape (N, 3)
    """
    eps = np.random.normal(0, noise_std, size=(B.shape[0], 3))

    # dot products
    z1 = B @ w1
    z2 = B @ w2

    C1 = np.tanh(z1) + np.maximum(z2, 0) + eps[:, 0]  # ReLU(z2)
    C2 = (B[:, 0] * B[:, 1]) + np.cos(B[:, 2]) + eps[:, 1]
    C3 = 1.0 / (1.0 + np.exp(-(B[:, 0] + 0.3 * B[:, 2]))) + eps[:, 2]  # sigmoid

    C = np.column_stack([C1, C2, C3])
    return C

# Step 4b: Mechanism 3 (C → D)

# fixed weights for Mechanism 3
w3 = np.random.randn(3)
w4 = np.random.randn(3)

def mechanism_CD(C, noise_std=noise_BC):
    """
    C: numpy array of shape (N, 3)
    returns D: numpy array of shape (N, 3)
    """
    eps = np.random.normal(0, noise_std, size=(C.shape[0], 3))

    # dot products
    u1 = C @ w3
    u2 = C @ w4

    D1 = np.tanh(u1) + np.maximum(u2, 0) + eps[:, 0]      # tanh + ReLU
    D2 = (C[:, 0] * C[:, 2]) + np.sin(C[:, 1]) + eps[:, 1]
    D3 = 1.0 / (1.0 + np.exp(-(C[:, 1] + 0.5 * C[:, 2]))) + eps[:, 2]  # sigmoid

    D = np.column_stack([D1, D2, D3])
    return D


# DATA GENERATION PIPELINE 

# Step 1: Sample A from N(0, I)
def sample_A(n_samples):
    """
    Draws A ~ N(0, I), shape (n, 4)
    """
    return np.random.randn(n_samples, 4)


# Step 2: Generate observational dataset (A → B → C)
def generate_dataset(n_samples):
    """
    Builds the full observational dataset:
       A → B → C → D
    Returns dict with numpy arrays.
    """
    A = sample_A(n_samples)
    B = mechanism_AB(A)
    C = mechanism_BC(B)
    D = mechanism_CD(C)

    return {
        "A": A,
        "B": B,
        "C": C,
        "D": D,
    }


# Step 3: Generate interventional dataset (A → B' → C')
def generate_interventional_dataset(n_samples):
    """
    Builds the interventional dataset:
        A → B' → C' → D'
    using the modified A→B' mechanism, and the same B→C, C→D mechanisms.
    """
    A = sample_A(n_samples)
    Bp = mechanism_AB_intervened(A)
    Cp = mechanism_BC(Bp)
    Dp = mechanism_CD(Cp)

    return {
        "A": A,
        "B": Bp,
        "C": Cp,
        "D": Dp,
    }



# Step 4: Split into train/val/test
def create_splits(data, n_train, n_val, n_test):
    """
    data: dict {"A":..., "B":..., "C":..., "D":...}
    Returns a dict with split datasets.
    """
    N = data["A"].shape[0]
    assert N == (n_train + n_val + n_test)

    idx = np.arange(N)
    np.random.shuffle(idx)

    keys = data.keys()  # will be ["A","B","C","D"]

    def take(indices):
        return {k: v[indices] for k, v in data.items()}

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train+n_val]
    test_idx = idx[n_train+n_val:]

    return {
        "train": take(train_idx),
        "val": take(val_idx),
        "test": take(test_idx),
    }



# Step 5: Package everything (main entry point)
def package_all_datasets(
    N_train=N_train,
    N_val=N_val,
    N_test=N_test,
    N_interv=5000,
    N_few_shot=100,
    include_few_shot=True,
):
    """
    Generates:
      - observational train/val/test
      - interventional test set
      - optional few-shot adaptation set

    Returns a dict with all components.
    """

    # 1. Full observational dataset
    total_obs = N_train + N_val + N_test
    full_obs_data = generate_dataset(total_obs)

    # 2. Splits
    splits = create_splits(full_obs_data, N_train, N_val, N_test)

    # 3. Interventional test
    interv_test = generate_interventional_dataset(N_interv)

    # 4. Few-shot adaptation data (optional)
    if include_few_shot:
        few_shot = generate_interventional_dataset(N_few_shot)
    else:
        few_shot = None

    return {
        "observational": splits,
        "interventional_test": interv_test,
        "few_shot": few_shot,
    }
