# Bi-Molecular Coupling Energy Prediction (Classical KRR + Quantum Kernel Baseline)

This project predicts **bi-molecular coupling energies** for dimers formed by two molecules (A and B) across different geometries.  
It implements:

- **Classical Kernel Ridge Regression (KRR)** on **Coulomb-matrix upper-triangular features**
- A **Quantum Kernel Ridge Regression baseline** using **PennyLane** (quantum feature map + state overlap kernel)

The pipeline includes **grouped evaluation** (by `molA`) to avoid leakage and a **log–log learning curve** to analyze data scaling.


> Notes:
> - `Coord_supermol.xyz` can be large. Consider using Git LFS if GitHub rejects the file due to size limits.

---

## Dataset Overview

- Molecule A: **200 geometries**
- Molecule B: **200 geometries**
- Total dimers: **200 × 200 = 40,000**
- Each dimer has a coupling energy target (`coupling_energy`).

The `Coord_supermol.xyz` file contains **40,000 XYZ frames**, where each frame represents the **combined (A+B) supermolecule geometry**.

---

## Method Summary

### 1) Coulomb Matrix Representation

For each supermolecule geometry (30 atoms), a **30×30 Coulomb matrix** is computed:

- Diagonal: `0.5 * Z^2.4`
- Off-diagonal: `Zi * Zj / distance(i,j)`

To reduce sensitivity to atom ordering, the matrix is made more consistent by **sorting rows/cols** by row norms.

### 2) Upper-Triangular Feature Vector

Since the Coulomb matrix is symmetric, the **upper triangular** elements are extracted:

- `30×30` → `30*(30+1)/2 = 465` features

This yields:

- `X shape = (40000, 465)`
- `y shape = (40000,)`

### 3) Classical Model: Kernel Ridge Regression (KRR)

- Pipeline: `StandardScaler → KernelRidge(kernel="rbf")`
- Validation: **GroupShuffleSplit by molA** (reduces leakage)
- Hyperparameters: `alpha`, `gamma` tuned with grouped CV
- Evaluation: MAE and True vs Predicted scatter plot

### 4) Learning Curve (Required)

A log–log learning curve evaluates MAE vs training size using the grouped holdout test set.

### 5) Quantum Baseline: Quantum Kernel KRR (PennyLane)

- Reduce features to `N_QUBITS` dimensions via PCA
- Encode features into a quantum state using a feature map circuit
- Kernel: `k(x,x') = |<phi(x) | phi(x')>|^2`
- Train KRR with `kernel="precomputed"`
- Evaluate MAE on the same grouped holdout set

> Quantum kernel training uses a small subset (e.g., 200–500) due to computational cost.

---

## Requirements

Recommended environment:

- Python 3.10+
- numpy, pandas, scikit-learn, matplotlib
- pennylane (for quantum baseline)



