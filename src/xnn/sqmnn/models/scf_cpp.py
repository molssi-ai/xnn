"""The SCF iterations of small systems on the CPU in C++ (optional, off by default).

:class:`CppLoop` has the interface of :class:`~.scf_host.HostLoop` and computes the same stages with the same
formulas and index maps in a C++ kernel, on buffers that live as long as the loop: Fock matrices and energy, the
DIIS ring and its solve, the eigenvalue problems (LAPACK through PyTorch), aufbau and Fermi occupations,
densities, commit and the changes, one call of the kernel per iteration. The orbital rotations and the bond-order
term stay the forms of the host loop, between two calls. :func:`~.scf.scf_solve` selects it where
:func:`supports` holds.

The kernels are turned on and built through :mod:`xnn.common.models.cpu_extension`.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from .bond_order import BondOrder, fock_host
from .scf_host import AufbauBoundary, degenerate_mean, gradient_tolerance

_SOURCE = r"""
#include <torch/extension.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

namespace {

// the largest bases whose matrix products (F P, and C occ C^T) run in plain loops (BLAS through ATen above)
const int64_t PRODUCT_BASIS = 28;
const int64_t DENSITY_BASIS = 56;
// the largest block of an atom (s, p and d orbitals, squared)
const int64_t BLOCK = 81;

#if defined(__GNUC__)
#define XNN_INLINE inline __attribute__((always_inline))
#else
#define XNN_INLINE inline
#endif

// the larger of two numbers, a NaN kept
template <typename T> static inline T larger(T m, T v) { return (v > m || v != v) ? v : m; }

struct Loop {
  virtual ~Loop() {}
  virtual void start(const at::Tensor& P) = 0;
  virtual void settle(bool on, double tol_density, double tol_energy) = 0;
  virtual void reset() = 0;
  virtual void fock() = 0;
  virtual void add(const at::Tensor& energy, const at::Tensor& F) = 0;
  virtual at::Tensor energies() const = 0;
  virtual void extrapolate() = 0;
  virtual void diagonalize() = 0;
  virtual void occupy(double kt) = 0;
  virtual void rotated(const at::Tensor& C) = 0;
  virtual void commit() = 0;
  virtual std::tuple<double, double, double> changes() = 0;
  virtual at::Tensor buffer(int64_t which) = 0;
};

// sum of a[i] b[i] in four partial sums (no chain of additions)
template <typename T> static inline double dot(const T* a, const T* b, int64_t len) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  int64_t i = 0;
  for (; i + 4 <= len; i += 4) {
    s0 += double(a[i]) * double(b[i]);
    s1 += double(a[i + 1]) * double(b[i + 1]);
    s2 += double(a[i + 2]) * double(b[i + 2]);
    s3 += double(a[i + 3]) * double(b[i + 3]);
  }
  for (; i < len; ++i) s0 += double(a[i]) * double(b[i]);
  return (s0 + s1) + (s2 + s3);
}

// sum of a[i] (b[i] + c[i]) likewise
template <typename T> static inline double dot(const T* a, const T* b, const T* c, int64_t len) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  int64_t i = 0;
  for (; i + 4 <= len; i += 4) {
    s0 += double(a[i]) * (double(b[i]) + double(c[i]));
    s1 += double(a[i + 1]) * (double(b[i + 1]) + double(c[i + 1]));
    s2 += double(a[i + 2]) * (double(b[i + 2]) + double(c[i + 2]));
    s3 += double(a[i + 3]) * (double(b[i + 3]) + double(c[i + 3]));
  }
  for (; i < len; ++i) s0 += double(a[i]) * (double(b[i]) + double(c[i]));
  return (s0 + s1) + (s2 + s3);
}

// the pairs of a group: their atoms and their packed integrals, the Coulomb form (count, kpa kpa, kpb kpb)
// and the exchange form (count, kpa kpb, kpa kpb)
template <typename T> struct Group {
  int64_t kpa, kpb, count;
  at::Tensor ia_t, ib_t, wc_t, wx_t;
  const int64_t *ia, *ib;
  const T *wc, *wx;
};

template <typename T> struct LoopT : Loop {
  int64_t S, B, n, nn, k, kk, N, size, filled, count = 0;
  bool unrestricted;
  T weight, tol[3] = {T(0), T(0), T(0)};
  at::Tensor H_t, ao_t, struct_t, one_t, exch_t, nocc_t;
  const T *H, *one, *exch;
  const int64_t *ao, *st, *nocc;
  std::vector<int64_t> norb;
  std::vector<Group<T>> groups;
  // the state (tensors, so that the PyTorch side reads them in place)
  at::Tensor P_t, C_t, Fx_t, Pn_t, Cn_t, F_t, FP_t, tot_t, occ_t, occn_t, eps_t, dP_t, dE_t, dG_t, eold_t;
  at::Tensor active_t, settling_t, stuck_t, loose_t;
  T *P, *C, *Fx, *Pn, *Cn, *F, *FP, *tot, *occ, *occn, *eps, *dP, *dE, *dG, *eold, *loose;
  bool *active, *settling, *stuck;
  // scratch and the DIIS ring: Fock matrices and errors (B, size, S n n), overlaps (B, size, size)
  std::vector<T> atom, err, focks, errors, gram, lu, rhs, column;
  std::vector<double> energy;

  LoopT(const at::Tensor& H_, const at::Tensor& ao_, const at::Tensor& struct_, const at::Tensor& one_,
        const at::Tensor& exch_, const std::vector<int64_t>& kpa, const std::vector<int64_t>& kpb,
        const std::vector<at::Tensor>& ia, const std::vector<at::Tensor>& ib, const std::vector<at::Tensor>& wc,
        const std::vector<at::Tensor>& wx, const at::Tensor& nocc_, double weight_, bool unrestricted_,
        int64_t size_, int64_t filled_)
      : H_t(H_), ao_t(ao_), struct_t(struct_), one_t(one_), exch_t(exch_), nocc_t(nocc_) {
    unrestricted = unrestricted_;
    S = unrestricted ? 2 : 1;
    B = H_t.size(0);
    n = H_t.size(1);
    nn = n * n;
    N = ao_t.size(0);
    k = ao_t.size(1);
    kk = k * k;
    size = size_;
    filled = std::min(filled_, n);
    weight = T(weight_);
    H = H_t.template data_ptr<T>();
    one = one_t.template data_ptr<T>();
    exch = exch_t.template data_ptr<T>();
    ao = ao_t.template data_ptr<int64_t>();
    st = struct_t.template data_ptr<int64_t>();
    nocc = nocc_t.template data_ptr<int64_t>();
    norb.assign(N, 0);
    for (int64_t a = 0; a < N; ++a)
      for (int64_t m = 0; m < k; ++m) norb[a] += ao[a * k + m] < n;
    for (size_t g = 0; g < kpa.size(); ++g) {
      Group<T> group{kpa[g], kpb[g], ia[g].size(0), ia[g], ib[g], wc[g], wx[g], nullptr, nullptr, nullptr, nullptr};
      group.ia = group.ia_t.template data_ptr<int64_t>();
      group.ib = group.ib_t.template data_ptr<int64_t>();
      group.wc = group.wc_t.template data_ptr<T>();
      group.wx = group.wx_t.template data_ptr<T>();
      groups.push_back(group);
    }
    const auto options = H_t.options();
    const auto flags = at::TensorOptions().dtype(at::kBool);
    P_t = at::zeros({S, B, n, n}, options);
    C_t = at::zeros({S, B, n, n}, options);
    Fx_t = at::zeros({S, B, n, n}, options);
    Pn_t = at::zeros({S, B, n, n}, options);
    Cn_t = at::zeros({S, B, n, n}, options);
    F_t = at::zeros({S, B, n, n}, options);
    FP_t = at::zeros({S, B, n, n}, options);
    tot_t = at::zeros({B, n, n}, options);
    occ_t = at::zeros({S, B, n}, options);
    occn_t = at::zeros({S, B, n}, options);
    eps_t = at::zeros({S, B, n}, options);
    dP_t = at::zeros({B}, options);
    dE_t = at::zeros({B}, options);
    dG_t = at::zeros({B}, options);
    eold_t = at::full({B}, std::numeric_limits<double>::infinity(), options);
    active_t = at::ones({B}, flags);
    settling_t = at::zeros({B}, flags);
    stuck_t = at::zeros({B}, flags);
    loose_t = at::zeros({B}, options);
    P = P_t.template data_ptr<T>();
    C = C_t.template data_ptr<T>();
    Fx = Fx_t.template data_ptr<T>();
    Pn = Pn_t.template data_ptr<T>();
    Cn = Cn_t.template data_ptr<T>();
    F = F_t.template data_ptr<T>();
    FP = FP_t.template data_ptr<T>();
    tot = tot_t.template data_ptr<T>();
    occ = occ_t.template data_ptr<T>();
    occn = occn_t.template data_ptr<T>();
    eps = eps_t.template data_ptr<T>();
    dP = dP_t.template data_ptr<T>();
    dE = dE_t.template data_ptr<T>();
    dG = dG_t.template data_ptr<T>();
    eold = eold_t.template data_ptr<T>();
    active = active_t.template data_ptr<bool>();
    settling = settling_t.template data_ptr<bool>();
    stuck = stuck_t.template data_ptr<bool>();
    loose = loose_t.template data_ptr<T>();
    atom.assign(N * kk, T(0));
    err.assign(S * B * nn, T(0));
    focks.assign(B * size * S * nn, T(0));
    errors.assign(B * size * S * nn, T(0));
    gram.assign(B * size * size, T(0));
    lu.assign(size * size, T(0));
    rhs.assign(size, T(0));
    column.assign(n, T(0));
    energy.assign(B, 0.0);
  }

  void start(const at::Tensor& P0) override {
    P_t.copy_(P0);
    for (int64_t b = 0; b < B; ++b) {
      eold[b] = std::numeric_limits<T>::infinity();
      active[b] = true;
      stuck[b] = false;
    }
    count = 0;
  }

  void settle(bool on, double tol_density, double tol_energy) override {
    tol[0] = T(tol_density);
    tol[1] = T(tol_energy);
    tol[2] = T((sizeof(T) == 4 ? 40.0 : 1.0e4) * (std::isinf(tol_density) ? 1.0e-5 : tol_density));
    for (int64_t b = 0; b < B; ++b) settling[b] = on;
  }

  void reset() override { count = 0; }

  // one-center terms of the block of atom a (ka orbitals): acc[mu nu] = sum over la si of (mu nu | la si)
  // P[la si], minus the exchange form with the exchange density unless closed (one matrix of both)
  XNN_INLINE void atom_terms(int64_t a, int64_t ka, const T* Pt, const T* Ps, T exchange, bool closed) {
    const int64_t* o = ao + a * k;
    const T* pt = Pt + st[a] * nn;
    const T* ps = Ps + st[a] * nn;
    const T* mc = one + a * kk * kk;
    const T* mx = exch + a * kk * kk;
    T p[BLOCK], x[BLOCK], acc[BLOCK], acx[BLOCK];
    for (int64_t mu = 0; mu < ka; ++mu)
      for (int64_t nu = 0; nu < ka; ++nu) {
        p[mu * ka + nu] = pt[o[mu] * n + o[nu]];
        x[mu * ka + nu] = ps[o[mu] * n + o[nu]];
        acc[mu * ka + nu] = T(0);
        acx[mu * ka + nu] = T(0);
      }
    // the sums in the order of la si, one term of every element per step (no chain of additions)
    for (int64_t la = 0; la < ka; ++la)
      for (int64_t si = 0; si < ka; ++si) {
        const T v = p[la * ka + si];
        const T* col = mc + la * k + si;
        for (int64_t mu = 0; mu < ka; ++mu)
          for (int64_t nu = 0; nu < ka; ++nu) acc[mu * ka + nu] += col[(mu * k + nu) * kk] * v;
      }
    if (!closed) {
      for (int64_t la = 0; la < ka; ++la)
        for (int64_t si = 0; si < ka; ++si) {
          const T v = x[la * ka + si];
          const T* col = mx + la * k + si;
          for (int64_t mu = 0; mu < ka; ++mu)
            for (int64_t nu = 0; nu < ka; ++nu) acx[mu * ka + nu] += col[(mu * k + nu) * kk] * v;
        }
    }
    T* out = atom.data() + a * kk;
    for (int64_t mu = 0; mu < ka; ++mu)
      for (int64_t nu = 0; nu < ka; ++nu)
        out[mu * k + nu] = closed ? acc[mu * ka + nu] : acc[mu * ka + nu] - exchange * acx[mu * ka + nu];
  }

  // two-center terms of pair p of a group, with ka and kb orbitals on its atoms
  XNN_INLINE void pair_terms(const Group<T>& g, int64_t p, int64_t ka, int64_t kb, const T* Pt, const T* Ps,
                             T exchange, T* Fs) {
    const int64_t a = g.ia[p], b = g.ib[p], s = st[a], kpa = g.kpa, kpb = g.kpb;
    const int64_t* oa = ao + a * k;
    const int64_t* ob = ao + b * k;
    const T* pt = Pt + s * nn;
    const T* ps = Ps + s * nn;
    T paa[BLOCK], pbb[BLOCK], xab[BLOCK], acc_a[BLOCK], acc_b[BLOCK], acc_x[BLOCK];
    for (int64_t mu = 0; mu < ka; ++mu)
      for (int64_t nu = 0; nu < ka; ++nu) {
        paa[mu * ka + nu] = pt[oa[mu] * n + oa[nu]];
        acc_a[mu * ka + nu] = T(0);
      }
    for (int64_t la = 0; la < kb; ++la)
      for (int64_t si = 0; si < kb; ++si) {
        pbb[la * kb + si] = pt[ob[la] * n + ob[si]];
        acc_b[la * kb + si] = T(0);
      }
    for (int64_t nu = 0; nu < ka; ++nu)
      for (int64_t si = 0; si < kb; ++si) {
        xab[nu * kb + si] = ps[oa[nu] * n + ob[si]];
        acc_x[nu * kb + si] = T(0);
      }
    // Coulomb terms, (mu nu | la si) at rows mu kpa + nu and columns la kpb + si: with the density of B into
    // the block of A (the sums in the order of la si), with that of A into the block of B (in the order of
    // mu nu)
    const int64_t width = kpb * kpb;
    const T* wc = g.wc + p * kpa * kpa * width;
    for (int64_t la = 0; la < kb; ++la)
      for (int64_t si = 0; si < kb; ++si) {
        const T v = pbb[la * kb + si];
        const T* col = wc + la * kpb + si;
        for (int64_t mu = 0; mu < ka; ++mu)
          for (int64_t nu = 0; nu < ka; ++nu) acc_a[mu * ka + nu] += col[(mu * kpa + nu) * width] * v;
      }
    for (int64_t mu = 0; mu < ka; ++mu)
      for (int64_t nu = 0; nu < ka; ++nu) {
        const T v = paa[mu * ka + nu];
        const T* row = wc + (mu * kpa + nu) * width;
        for (int64_t la = 0; la < kb; ++la)
          for (int64_t si = 0; si < kb; ++si) acc_b[la * kb + si] += row[la * kpb + si] * v;
      }
    T* fa = atom.data() + a * kk;
    T* fb = atom.data() + b * kk;
    for (int64_t mu = 0; mu < ka; ++mu)
      for (int64_t nu = 0; nu < ka; ++nu) fa[mu * k + nu] += acc_a[mu * ka + nu];
    for (int64_t la = 0; la < kb; ++la)
      for (int64_t si = 0; si < kb; ++si) fb[la * k + si] += acc_b[la * kb + si];
    // exchange terms, rows mu kpb + la and columns nu kpb + si (the sums in the order of nu si): the block
    // (A, B) and its transpose (B, A); every element has one source
    const int64_t wide = kpa * kpb;
    const T* wx = g.wx + p * wide * wide;
    for (int64_t nu = 0; nu < ka; ++nu)
      for (int64_t si = 0; si < kb; ++si) {
        const T v = xab[nu * kb + si];
        const T* col = wx + nu * kpb + si;
        for (int64_t mu = 0; mu < ka; ++mu)
          for (int64_t la = 0; la < kb; ++la) acc_x[mu * kb + la] += col[(mu * kpb + la) * wide] * v;
      }
    const T* h = H + s * nn;
    T* f = Fs + s * nn;
    for (int64_t mu = 0; mu < ka; ++mu)
      for (int64_t la = 0; la < kb; ++la) {
        const T v = -exchange * acc_x[mu * kb + la];
        const int64_t ab = oa[mu] * n + ob[la], ba = ob[la] * n + oa[mu];
        f[ab] = h[ab] + v;
        f[ba] = h[ba] + v;
      }
  }

  // the core Hamiltonian plus the two-electron part of the total densities Pt and the exchange densities Ps
  void build(const T* Pt, const T* Ps, T exchange, bool closed, T* Fs) {
    std::memcpy(Fs, H, sizeof(T) * B * nn);
    // the usual orbital counts (s, s and p) with their loops unrolled, any other as they come
    for (int64_t a = 0; a < N; ++a) {
      const int64_t ka = norb[a];
      if (ka == 1) atom_terms(a, 1, Pt, Ps, exchange, closed);
      else if (ka == 4) atom_terms(a, 4, Pt, Ps, exchange, closed);
      else atom_terms(a, ka, Pt, Ps, exchange, closed);
    }
    for (const Group<T>& g : groups) {
      for (int64_t p = 0; p < g.count; ++p) {
        const int64_t ka = norb[g.ia[p]], kb = norb[g.ib[p]];
        if (ka == 0 || kb == 0) continue;    // an atom without orbitals (the ghosts of a bucket)
        if (ka == 4 && kb == 4) pair_terms(g, p, 4, 4, Pt, Ps, exchange, Fs);
        else if (ka == 4 && kb == 1) pair_terms(g, p, 4, 1, Pt, Ps, exchange, Fs);
        else if (ka == 1 && kb == 4) pair_terms(g, p, 1, 4, Pt, Ps, exchange, Fs);
        else if (ka == 1 && kb == 1) pair_terms(g, p, 1, 1, Pt, Ps, exchange, Fs);
        else pair_terms(g, p, ka, kb, Pt, Ps, exchange, Fs);
      }
    }
    for (int64_t a = 0; a < N; ++a) {
      const int64_t ka = norb[a];
      const int64_t* o = ao + a * k;
      const T* h = H + st[a] * nn;
      const T* blk = atom.data() + a * kk;
      T* f = Fs + st[a] * nn;
      for (int64_t mu = 0; mu < ka; ++mu)
        for (int64_t nu = 0; nu < ka; ++nu) {
          const int64_t at = o[mu] * n + o[nu];
          f[at] = h[at] + blk[mu * k + nu];
        }
    }
  }

  // Fock matrices and electronic energies of the current densities
  void fock() override {
    if (unrestricted) {
      for (int64_t i = 0; i < B * nn; ++i) tot[i] = P[i] + P[B * nn + i];
      build(tot, P, T(1), false, F);
      build(tot, P + B * nn, T(1), false, F + B * nn);
    } else {
      build(P, P, T(0.5), true, F);
    }
    const int64_t all = B * nn;
    for (int64_t b = 0; b < B; ++b) {
      const T* h = H + b * nn;
      const T* p = P + b * nn;
      const T* f = F + b * nn;
      if (unrestricted) {
        energy[b] = 0.5 * (dot(tot + b * nn, h, nn) + (dot(p, f, nn) + dot(p + all, f + all, nn)));
      } else {
        energy[b] = 0.5 * dot(p, h, f, nn);
      }
    }
  }

  // a term outside the quadratic Hamiltonian: its energies (B,) and, where not empty, Fock matrices (B, n, n)
  void add(const at::Tensor& E_, const at::Tensor& F_) override {
    const double* e = E_.template data_ptr<double>();
    for (int64_t b = 0; b < B; ++b) energy[b] += e[b];
    if (F_.numel() == 0) return;
    const T* f = F_.template data_ptr<T>();
    for (int64_t s = 0; s < S; ++s)
      for (int64_t i = 0; i < B * nn; ++i) F[s * B * nn + i] += f[i];
  }

  at::Tensor energies() const override { return at::tensor(at::ArrayRef<double>(energy), at::kDouble); }

  void product(const T* a, const T* b, T* c) const {
    for (int64_t i = 0; i < n; ++i) {
      T* ci = c + i * n;
      for (int64_t j = 0; j < n; ++j) ci[j] = T(0);
      for (int64_t m = 0; m < n; ++m) {
        const T v = a[i * n + m];
        const T* bm = b + m * n;
        for (int64_t j = 0; j < n; ++j) ci[j] += v * bm[j];
      }
    }
  }

  // y = A^-1 1 of the m by m matrix in lu (partial pivoting); false where it is singular
  bool solve(int64_t m) {
    T* A = lu.data();
    T* y = rhs.data();
    for (int64_t i = 0; i < m; ++i) y[i] = T(1);
    for (int64_t c = 0; c < m; ++c) {
      int64_t piv = c;
      for (int64_t r = c + 1; r < m; ++r)
        if (std::abs(A[r * m + c]) > std::abs(A[piv * m + c])) piv = r;
      if (A[piv * m + c] == T(0)) return false;
      if (piv != c) {
        for (int64_t j = 0; j < m; ++j) std::swap(A[c * m + j], A[piv * m + j]);
        std::swap(y[c], y[piv]);
      }
      for (int64_t r = c + 1; r < m; ++r) {
        const T l = A[r * m + c] / A[c * m + c];
        for (int64_t j = c + 1; j < m; ++j) A[r * m + j] -= l * A[c * m + j];
        y[r] -= l * y[c];
      }
    }
    for (int64_t r = m - 1; r >= 0; --r) {
      T v = y[r];
      for (int64_t j = r + 1; j < m; ++j) v -= A[r * m + j] * y[j];
      y[r] = v / A[r * m + r];
    }
    return true;
  }

  // the orbital gradient F P - P F, the DIIS extrapolation of the Fock matrices and the energy change
  void extrapolate() override {
    if (n > PRODUCT_BASIS) {
      at::matmul_out(FP_t, F_t, P_t);
    } else {
      for (int64_t m = 0; m < S * B; ++m) product(F + m * nn, P + m * nn, FP + m * nn);
    }
    // F and P are symmetric: P F = (F P)^T
    for (int64_t b = 0; b < B; ++b) {
      T g = T(0);
      for (int64_t s = 0; s < S; ++s) {
        const T* fp = FP + (s * B + b) * nn;
        T* e = err.data() + (s * B + b) * nn;
        for (int64_t i = 0; i < n; ++i)
          for (int64_t j = 0; j < n; ++j) {
            const T v = fp[i * n + j] - fp[j * n + i];
            e[i * n + j] = v;
            g = larger(g, std::abs(v));
          }
      }
      dG[b] = active[b] ? g : T(0);
    }
    const int64_t slot = count % size;
    count += 1;
    const int64_t m = std::min(count, size), len = S * nn;
    for (int64_t b = 0; b < B; ++b) {
      T* ring_e = errors.data() + b * size * len;
      T* ring_f = focks.data() + b * size * len;
      T* G = gram.data() + b * size * size;
      for (int64_t s = 0; s < S; ++s) {
        std::memcpy(ring_e + slot * len + s * nn, err.data() + (s * B + b) * nn, sizeof(T) * nn);
        std::memcpy(ring_f + slot * len + s * nn, F + (s * B + b) * nn, sizeof(T) * nn);
      }
      // the overlaps of the new error with the stored ones (the rest of the matrix is kept)
      const T* e = ring_e + slot * len;
      for (int64_t j = 0; j < m; ++j) {
        const T overlap = T(dot(ring_e + j * len, e, len));
        G[slot * size + j] = overlap;
        G[j * size + slot] = overlap;
      }
      // a structure whose density and energy stopped changing takes a plain step, as one without a history
      // or with a singular system
      bool ok = m >= 2 && !stuck[b];
      if (ok) {
        T scale = T(0);
        for (int64_t j = 0; j < m; ++j) scale = larger(scale, std::abs(G[j * size + j]));
        scale = std::max(scale, T(1e-30));
        for (int64_t i = 0; i < m; ++i)
          for (int64_t j = 0; j < m; ++j) lu[i * m + j] = G[i * size + j] / scale + (i == j ? T(1e-12) : T(0));
        // min c^T B c with sum(c) = 1: c = B^-1 1 / (1^T B^-1 1)
        ok = solve(m);
      }
      T total = T(0);
      for (int64_t j = 0; j < m; ++j) total += rhs[j];
      for (int64_t s = 0; s < S; ++s) {
        T* fx = Fx + (s * B + b) * nn;
        if (!ok) {
          std::memcpy(fx, F + (s * B + b) * nn, sizeof(T) * nn);
          continue;
        }
        for (int64_t i = 0; i < nn; ++i) fx[i] = T(0);
        for (int64_t j = 0; j < m; ++j) {
          const T c = rhs[j] / total;
          const T* fj = ring_f + j * len + s * nn;
          for (int64_t i = 0; i < nn; ++i) fx[i] += c * fj[i];
        }
      }
      // changes within the round-off of the energy (16 units in its last place) count as none
      const T en = T(energy[b]);
      const T de = std::abs(en - eold[b]) - T(16) * std::numeric_limits<T>::epsilon() * std::abs(en);
      dE[b] = active[b] ? std::max(de, T(0)) : T(0);
      eold[b] = en;
    }
  }

  // eigenvalues and orbitals of the extrapolated Fock matrices of the structures still iterating
  void diagonalize() override {
    std::vector<int64_t> idx;
    for (int64_t b = 0; b < B; ++b)
      if (active[b]) idx.push_back(b);
    if (int64_t(idx.size()) == B) {
      at::linalg_eigh_out(eps_t, Cn_t, Fx_t, "L");
      return;
    }
    if (idx.empty()) return;
    const at::Tensor index = at::tensor(idx, at::TensorOptions().dtype(at::kLong));
    const auto pairs = at::linalg_eigh(Fx_t.index_select(1, index), "L");
    eps_t.index_copy_(1, index, std::get<0>(pairs));
    Cn_t.index_copy_(1, index, std::get<1>(pairs));
  }

  // Fermi-Dirac occupations at temperature kt holding the electrons of each spin (bisection of the level)
  void fermi(T kt) {
    for (int64_t m = 0; m < S * B; ++m) {
      const T* e = eps + m * n;
      T* o = occn + m * n;
      const T target = T(nocc[m]) * weight;
      T low = e[0], high = e[0];
      for (int64_t i = 1; i < n; ++i) {
        low = std::min(low, e[i]);
        high = std::max(high, e[i]);
      }
      T lo = low - T(50.0 * double(kt)) - T(1), hi = high + T(50.0 * double(kt)) + T(1);
      for (int step = 0; step < 100; ++step) {
        const T mu = T(0.5) * (lo + hi);
        // at an end of the bracket: the steps after this one change nothing
        const bool last = mu == lo || mu == hi;
        T sum = T(0);
        for (int64_t i = 0; i < n; ++i) sum += weight * (T(1) / (T(1) + std::exp(-((mu - e[i]) / kt))));
        if (sum > target) hi = mu; else lo = mu;
        if (last) break;
      }
      const T mu = T(0.5) * (lo + hi);
      for (int64_t i = 0; i < n; ++i) o[i] = weight * (T(1) / (T(1) + std::exp(-((mu - e[i]) / kt))));
    }
  }

  // P = C diag(occ) C^T of the new orbitals over the first m (the occupied ones) and its change
  void density(int64_t m) {
    if (n > DENSITY_BASIS) {
      int64_t top = 0;
      for (int64_t r = 0; r < S * B; ++r)
        for (int64_t i = top; i < m; ++i)
          if (occn[r * n + i] != T(0)) top = i + 1;
      const at::Tensor Cm = Cn_t.narrow(-1, 0, top);
      Pn_t.copy_(at::matmul(Cm * occn_t.narrow(-1, 0, top).unsqueeze(-2), Cm.transpose(-1, -2)));
    } else {
      T* ct = column.data();
      for (int64_t r = 0; r < S * B; ++r) {
        const T* c = Cn + r * nn;
        const T* o = occn + r * n;
        T* p = Pn + r * nn;
        for (int64_t i = 0; i < nn; ++i) p[i] = T(0);
        for (int64_t q = 0; q < m; ++q) {
          if (o[q] == T(0)) continue;
          for (int64_t i = 0; i < n; ++i) ct[i] = c[i * n + q];
          for (int64_t i = 0; i < n; ++i) {
            const T v = ct[i] * o[q];
            T* pi = p + i * n;
            for (int64_t j = 0; j <= i; ++j) pi[j] += v * ct[j];
          }
        }
        for (int64_t i = 0; i < n; ++i)
          for (int64_t j = 0; j < i; ++j) p[j * n + i] = p[i * n + j];
      }
    }
    for (int64_t b = 0; b < B; ++b) {
      T change = T(0);
      for (int64_t s = 0; s < S; ++s) {
        const T* a = Pn + (s * B + b) * nn;
        const T* c = P + (s * B + b) * nn;
        for (int64_t i = 0; i < nn; ++i) change = larger(change, std::abs(a[i] - c[i]));
      }
      dP[b] = active[b] ? change : T(0);
    }
  }

  void occupy(double kt) override {
    if (kt > 0.0) {
      fermi(T(kt));
      density(n);
      return;
    }
    // the eigenvalues come in ascending order: the lowest orbitals of each spin
    for (int64_t m = 0; m < S * B; ++m)
      for (int64_t i = 0; i < n; ++i) occn[m * n + i] = i < nocc[m] ? weight : T(0);
    density(filled);
  }

  // rotated orbitals with the occupations as they are
  void rotated(const at::Tensor& C_) override {
    Cn_t.copy_(C_);
    std::memcpy(occn, occ, sizeof(T) * S * B * n);
    density(filled);
  }

  void commit() override {
    for (int64_t b = 0; b < B; ++b) {
      if (!active[b]) {
        stuck[b] = false;
        continue;
      }
      for (int64_t s = 0; s < S; ++s) {
        std::memcpy(P + (s * B + b) * nn, Pn + (s * B + b) * nn, sizeof(T) * nn);
        std::memcpy(C + (s * B + b) * nn, Cn + (s * B + b) * nn, sizeof(T) * nn);
        std::memcpy(occ + (s * B + b) * n, occn + (s * B + b) * n, sizeof(T) * n);
      }
      // a structure converged in this iteration stops here; one whose density and energy no longer change
      // while the orbital gradient stays takes a plain step next (the density change by 1e-5 without a
      // density criterion)
      const bool settled = dE[b] < tol[1] && settling[b];
      const bool done = settled && dP[b] < (loose[b] > tol[0] ? loose[b] : tol[0]) && dG[b] < tol[2];
      stuck[b] = settled && dP[b] < (std::isinf(double(tol[0])) ? T(1.0e-5) : tol[0]) && !done;
      active[b] = !done;
    }
  }

  std::tuple<double, double, double> changes() override {
    T p = T(0), e = T(0), g = T(0);
    for (int64_t b = 0; b < B; ++b) {
      p = larger(p, dP[b]);
      e = larger(e, dE[b]);
      g = larger(g, dG[b]);
    }
    return std::make_tuple(double(p), double(e), double(g));
  }

  at::Tensor buffer(int64_t which) override {
    switch (which) {
      case 0: return P_t;
      case 1: return C_t;
      case 2: return active_t;
      case 3: return dP_t;
      case 4: return dE_t;
      case 5: return dG_t;
      case 6: return Fx_t;
      case 7: return Pn_t;
      case 8: return Cn_t;
      case 9: return occ_t;
      case 10: return occn_t;
      case 11: return eps_t;
      case 12: return eold_t;
      case 13: return stuck_t;
      case 14: return settling_t;
      case 15: return F_t;
      case 16: return tot_t;
      default: return loose_t;
    }
  }
};

inline Loop* loop(const py::capsule& state) { return static_cast<Loop*>(state.get_pointer()); }

}  // namespace

py::capsule create(at::Tensor H, at::Tensor ao, at::Tensor atom_struct, at::Tensor one, at::Tensor exchange,
                   std::vector<int64_t> kpa, std::vector<int64_t> kpb, std::vector<at::Tensor> ia,
                   std::vector<at::Tensor> ib, std::vector<at::Tensor> wc, std::vector<at::Tensor> wx,
                   at::Tensor n_occ, double weight, bool unrestricted, int64_t size, int64_t filled) {
  const auto real = H.scalar_type();
  TORCH_CHECK(real == at::kDouble || real == at::kFloat, "float32 or float64 matrices");
  TORCH_CHECK(one.scalar_type() == real && exchange.scalar_type() == real, "integrals of the type of H");
  for (size_t g = 0; g < wc.size(); ++g)
    TORCH_CHECK(wc[g].scalar_type() == real && wx[g].scalar_type() == real, "integrals of the type of H");
  TORCH_CHECK(ao.size(1) * ao.size(1) <= BLOCK, "atom blocks of at most 9 orbitals");
  Loop* made;
  if (real == at::kDouble) {
    made = new LoopT<double>(H, ao, atom_struct, one, exchange, kpa, kpb, ia, ib, wc, wx, n_occ, weight,
                             unrestricted, size, filled);
  } else {
    made = new LoopT<float>(H, ao, atom_struct, one, exchange, kpa, kpb, ia, ib, wc, wx, n_occ, weight,
                            unrestricted, size, filled);
  }
  return py::capsule(made, [](void* p) { delete static_cast<Loop*>(p); });
}

void start(py::capsule state, at::Tensor P) { loop(state)->start(P); }

void settle(py::capsule state, bool on, double tol_density, double tol_energy) {
  loop(state)->settle(on, tol_density, tol_energy);
}

void reset(py::capsule state) { loop(state)->reset(); }

// the stages of queue in order, three bits each from the lowest (1 Fock matrices and their extrapolation,
// 2 diagonalization, 3 occupations at kt and densities, 4 commit), and the changes after them
std::tuple<double, double, double> run(py::capsule state, int64_t queue, double kt) {
  Loop* l = loop(state);
  for (; queue != 0; queue >>= 3) {
    switch (queue & 7) {
      case 1:
        l->fock();
        l->extrapolate();
        break;
      case 2:
        l->diagonalize();
        break;
      case 3:
        l->occupy(kt);
        break;
      default:
        l->commit();
    }
  }
  return l->changes();
}

void fock(py::capsule state) { loop(state)->fock(); }

at::Tensor energies(py::capsule state) { return loop(state)->energies(); }

void extrapolate(py::capsule state, at::Tensor energy, at::Tensor F) {
  Loop* l = loop(state);
  l->add(energy, F);
  l->extrapolate();
}

void rotated(py::capsule state, at::Tensor C) { loop(state)->rotated(C); }

std::tuple<double, double, double> changes(py::capsule state) { return loop(state)->changes(); }

at::Tensor buffer(py::capsule state, int64_t which) { return loop(state)->buffer(which); }
"""

_FUNCTIONS = ["create", "start", "settle", "reset", "run", "fock", "energies", "extrapolate", "rotated", "changes",
              "buffer"]
# the buffers of a loop by name (the argument of the kernel's ``buffer``)
_BUFFERS = {name: i for i, name in enumerate(("P", "C", "active", "dP", "dE", "dG", "Fx", "P_new", "C_new", "occ",
                                              "occ_new", "eps", "e_old", "stuck", "settling", "F", "total",
                                              "loose"))}
# the buffers of a rotated state held through a diagonalization (see CppLoop.hold)
_HELD = ("C_new", "occ_new", "P_new", "dP", "eps")
# the stages of the kernel's ``run``
_FOCK, _DIAGONALIZE, _OCCUPY, _COMMIT = 1, 2, 3, 4
#: Largest number of orbitals per atom block of the kernels (s, p and d orbitals).
MAX_BLOCK = 9


def _module():
    from xnn.common.models.cpu_extension import load
    return load("xnn_sqmnn_scf_cpu", _SOURCE, _FUNCTIONS)


def available() -> bool:
    """Whether the C++ kernels build here (checked once)."""
    return _module() is not None


def supports(layout, H: Tensor) -> bool:
    """Whether the SCF iterations of a run on the host (see :func:`~.scf_host.fits`) run in C++: float32 or
    float64 core Hamiltonians ``H``, atom blocks of ``layout`` of at most :data:`MAX_BLOCK` orbitals, and the
    kernels turned on and built."""
    return (H.dtype == torch.float64 or H.dtype == torch.float32) and layout.k <= MAX_BLOCK and available()


def fock_matrices(layout, H: Tensor, W1: Dict[str, Tensor], W2, P: Tensor, unrestricted: bool) -> Tensor:
    """The Fock matrices ``(S, B, n, n)`` of densities ``P`` from the packed integrals of :func:`~.scf.solve_scf`
    (the kernel of a loop without iterations; see :func:`supports`)."""
    S, B = P.shape[0], P.shape[1]
    loop = CppLoop(layout, H, W1, W2, torch.zeros((S, B), dtype=torch.long), 1.0 if unrestricted else 2.0,
                   unrestricted, 1, 0, [None] * S)
    loop.start(P)
    return loop.fock_energy()[0]


class _Ring:
    """The DIIS history of a :class:`CppLoop` (kept by the kernel)."""

    def __init__(self, loop: "CppLoop"):
        self._loop = loop

    def reset(self) -> None:
        self._loop._reset()


class CppLoop:
    """The stages of :class:`~.scf_host.HostLoop` in C++, for :func:`~.scf.solve_scf`: the same arguments,
    methods and state.

    The stages called are queued and run in order in one call of the kernel when their results are needed:
    at :meth:`occupy` (an iteration of :func:`~.scf.solve_scf` is one call: the commit of the previous one,
    Fock matrices, diagonalization, occupations and densities) and whenever the state is read. The state is read
    as tensors that share the buffers' memory, and as arrays under the names of the host loop's arrays (``Fx``,
    ``P_new``, ``C_new``, ``occ``, ``occ_new``, ``eps``, ``e_old``, ``stuck``, ``settling``).
    """

    def __init__(self, layout, H: Tensor, W1: Dict[str, Tensor], W2, n_occ: Tensor, weight: float,
                 unrestricted: bool, diis_size: int, filled: int, blocks: List[Optional[int]],
                 bond_order: Optional[BondOrder] = None):
        self.bond_order = bond_order
        self.blocks = blocks
        self.flag = torch.zeros([H.shape[0]], dtype=torch.bool)
        self.schedule = None
        self.shift = 0.0
        self.weight = weight
        self.unrestricted = unrestricted
        self.filled = filled
        one = W1["coulomb"]
        if not unrestricted:
            # closed shell: one matrix of the Coulomb and exchange terms
            one = W1["closed"] if "closed" in W1 else one - 0.5 * W1["exchange"]
        kpa, kpb, ia, ib, wc, wx = [], [], [], [], [], []
        for (ka, kb, _, ia_g, ib_g), (_, _, _, Wc, Wx) in zip(layout.pair_groups(), W2):
            kpa.append(ka)
            kpb.append(kb)
            ia.append(ia_g.contiguous())
            ib.append(ib_g.contiguous())
            wc.append(Wc.detach().contiguous())
            wx.append(Wx.detach().contiguous())
        self._lib = _module()
        self._state = self._lib.create(H.detach().contiguous(), layout.ao.contiguous(),
                                       layout.atom_struct.contiguous(), one.detach().contiguous(),
                                       W1["exchange"].detach().contiguous(), kpa, kpb, ia, ib, wc, wx,
                                       n_occ.long().contiguous(), weight, unrestricted, diis_size, filled)
        # the stages called and not yet run (three bits each, the first lowest), the temperature of the queued
        # occupations, and the changes after the last run (None: to be read)
        self._queue = 0
        self._queued = 0
        self._kt = 0.0
        self._last = None
        # the buffers the progress of an iteration reads (their storage is fixed), and the kernel's tolerances
        self._views = [self._lib.buffer(self._state, _BUFFERS[name]).numpy()
                       for name in ("dP", "dE", "dG", "settling", "active")]
        self._tol = [0.0] * 3
        self._loose = self._lib.buffer(self._state, _BUFFERS["loose"]).numpy()
        # the orbital energies and orbitals of an iteration, and its aufbau boundary
        self._eps, self._C_new = (self._lib.buffer(self._state, _BUFFERS[name]).numpy() for name in ("eps", "C_new"))
        self._boundary = AufbauBoundary(n_occ.long().numpy(), H.shape[-1])

    def _defer(self, stage: int) -> None:
        if self._queued == 16:
            self._run()
        self._queue |= stage << (3 * self._queued)
        self._queued += 1

    def _run(self) -> None:
        if self._queued:
            queue = self._queue
            self._queue = self._queued = 0
            self._last = self._lib.run(self._state, queue, self._kt)

    def _buffer(self, name: str) -> Tensor:
        self._run()
        return self._lib.buffer(self._state, _BUFFERS[name])

    def __getattr__(self, name: str):
        # the arrays of the host loop: views of the buffers
        if name in _BUFFERS:
            return self._buffer(name).numpy()
        raise AttributeError(name)

    @property
    def P(self) -> Tensor:
        return self._buffer("P")

    @property
    def C(self) -> Tensor:
        return self._buffer("C")

    @property
    def active(self) -> Tensor:
        return self._buffer("active")

    @property
    def dP(self) -> Tensor:
        return self._buffer("dP")

    @property
    def dE(self) -> Tensor:
        return self._buffer("dE")

    @property
    def dG(self) -> Tensor:
        return self._buffer("dG")

    @property
    def diis(self) -> _Ring:
        return _Ring(self)

    def _reset(self) -> None:
        self._run()
        self._lib.reset(self._state)

    def start(self, P: Tensor) -> None:
        """Start from the densities ``P`` ``(S, B, n, n)`` (no orbitals: the first iteration diagonalizes)."""
        self._run()
        self._lib.start(self._state, P.detach())

    def set_loose(self, loose: Tensor) -> None:
        """A density tolerance per structure that holds where larger than the run's (see
        :meth:`~.scf.SCFLoop.set_loose`)."""
        self._run()
        self._loose[...] = loose.detach().cpu().numpy()

    def settle(self, on: bool, tol_density: float, tol_energy: float) -> None:
        self._run()
        self._lib.settle(self._state, on, tol_density, tol_energy)
        # the kernel's tolerances, in the buffers' dtype
        dtype = self._views[0].dtype
        self._tol = [float(dtype.type(t)) for t in
                     (tol_density, tol_energy, gradient_tolerance(tol_density, dtype == np.float32))]

    def fock_step(self) -> None:
        if self.bond_order is None:
            self._defer(_FOCK)
            return
        # the bond-order term of the host loop between the Fock matrices and their extrapolation
        self._run()
        self._lib.fock(self._state)
        F_h, E_h = fock_host(self.bond_order, self._buffer("total") if self.unrestricted else self.P[0])
        dtype = self.P.dtype
        self._lib.extrapolate(self._state, E_h.double(),
                              torch.zeros(0, dtype=dtype) if F_h is None else F_h.to(dtype).contiguous())
        self._last = None

    def fock_energy(self) -> Tuple[Tensor, Tensor]:
        """The Fock matrices ``(S, B, n, n)`` and electronic energies ``(B,)`` of the current densities, those of
        :func:`~.scf._fock_energy` without a bond-order term."""
        self._run()
        self._lib.fock(self._state)
        F = self._buffer("F")
        return F.clone(), self._lib.energies(self._state).to(F.dtype)

    def rotate_step(self, rows: Optional[Tensor] = None) -> None:
        """The orbitals of the extrapolated Fock matrices by rotation of the previous ones (the PyTorch form of
        :class:`~.scf.SCFLoop` on the buffers: a few products in place of a diagonalization); every structure's
        (``rows`` is for the quasi-Newton loops)."""
        from .scf import _pseudo_diagonalize
        C, self.flag = _pseudo_diagonalize(self._buffer("Fx"), self.C, self._buffer("occ") > 0, self.blocks)
        self._lib.rotated(self._state, C)
        self._last = None

    def hold(self) -> List[Tensor]:
        """The rotated state before a diagonalization of the same iteration (see :meth:`~.scf.SCFLoop.hold`)."""
        return [self._buffer(name).clone() for name in _HELD]

    def merge(self, keep: Tensor, held: List[Tensor]) -> None:
        """The state of :meth:`hold` for the structures ``keep``, the diagonalized one for the others."""
        for name, x in zip(_HELD, held):
            buffer = self._buffer(name)
            buffer.copy_(torch.where(keep.reshape([1, -1] + [1] * (x.dim() - 2)) if x.dim() > 1 else keep, x,
                                     buffer))
        self._last = None

    def progress(self) -> Tuple[List[float], List[bool]]:
        """The density change of each structure in the last iteration and whether it still iterates (see
        :meth:`~.scf.SCFLoop.progress`)."""
        if self._queued == 1 and self._queue == _COMMIT:
            # the commit that waits for the next call: the structures it stops (the kernel's rule, on the values
            # and the tolerances in the buffers' dtype)
            dP, dE, dG, settling, active = (v.tolist() for v in self._views)
            t0, t1, t2 = self._tol
            loose = self._loose.tolist()
            return dP, [active[b] and not (dP[b] < max(t0, loose[b]) and dE[b] < t1 and settling[b] and dG[b] < t2)
                        for b in range(len(dP))]
        self._run()
        return self._views[0].tolist(), self._views[4].tolist()

    def diagonalize(self) -> None:
        self._defer(_DIAGONALIZE)

    def occupy(self, kt: float = 0.0) -> None:
        self._defer(_OCCUPY)
        self._kt = kt
        self._run()
        if kt > 0.0:
            # orbitals degenerate to round-off: the same smeared occupations (see scf.degenerate_mean), and the
            # densities of the iteration again
            mean = degenerate_mean(self._eps)
            if mean is not self._eps:
                self._eps[...] = mean
                self._defer(_OCCUPY)
                self._run()
        else:
            # degenerate orbitals across the aufbau boundary: the same occupied ones whatever the solver returned
            # (see scf.canonical_orbitals), and their occupations and densities again
            C = self._boundary.canonical(self._eps, self._C_new, self._views[4])
            if C is not None:
                self._C_new[...] = C
                self._defer(_OCCUPY)
                self._run()

    def commit(self) -> None:
        self._defer(_COMMIT)

    def changes(self) -> List[float]:
        """The largest density and energy changes and orbital gradient of the last iteration."""
        self._run()
        if self._last is None:
            self._last = self._lib.changes(self._state)
        return list(self._last)
