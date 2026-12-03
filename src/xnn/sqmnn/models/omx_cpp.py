"""The OMx matrix build of small molecules on the CPU in C++ (optional, off by default).

:func:`pair_matrices` evaluates :func:`~.omx.omx_pair_matrices` in one loop over the atom pairs, with the formulas
and index maps of the NumPy form :func:`~.omx_host.pair_matrices`, which it replaces where the kernels of
:mod:`xnn.common.models.cpu_extension` are turned on and build. The PyTorch form stays the reference.
"""
import functools
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from . import omx_host
from .gaussian_coulomb import TERMS, coulomb_constants

_SOURCE = r"""
#include <torch/extension.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

const double kPi = 3.141592653589793;

template <typename T>
struct Tables {
  const T* boys;
  int64_t cols;
  const int64_t* steps[3];
  int64_t n_steps[3];
  const int64_t* out[3];
  int64_t n_out[3];
  const int64_t* att;
  const int64_t* slot[4];
  const T* sign[4];
  const int64_t* term_pair;
  const int64_t* pair_index;
  const T* sp;
};

// F_0 .. F_m_max: the Taylor table in Horner's form below the limit, erf and upward recursion above
template <typename T>
inline void boys(T t, int m_max, const T* table, int64_t cols, T* f) {
  const int terms = 8;
  const T limit = T(12.0), step = T(0.05);
  if (t < limit) {
    const T n = std::nearbyint(t / step);
    const T md = n * step - t;
    const T* row = table + static_cast<int64_t>(n) * cols;
    for (int m = 0; m <= m_max; ++m) f[m] = row[terms - 1 + m];
    for (int k = terms - 2; k >= 0; --k) {
      const T w = md / T(k + 1);
      for (int m = 0; m <= m_max; ++m) f[m] = row[k + m] + w * f[m];
    }
  } else {
    const T el = std::exp(-t);
    f[0] = T(0.5) * std::sqrt(T(kPi) / t) * std::erf(std::sqrt(t));
    for (int m = 0; m < m_max; ++m) f[m + 1] = (T(2 * m + 1) * f[m] - el) / (T(2.0) * t);
  }
}

// Hermite integrals of n primitives that share the separation v, in slots of n values: the starting integrals
// (-2 alpha)^m F_m, then one slot per step of the recursion
template <typename T>
inline void hermite(const T* alpha, const T* pw, int n, const T* v, int order, const Tables<T>& c, T* r) {
  const T r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  T f[5];
  for (int i = 0; i < n; ++i) {
    boys(alpha[i] * r2, order, c.boys, c.cols, f);
    for (int m = 0; m <= order; ++m) r[m * n + i] = pw[m * n + i] * f[m];
  }
  const int o = order / 2;
  const int64_t* s = c.steps[o];
  T* dst = r + (order + 1) * n;
  for (int64_t k = 0; k < c.n_steps[o]; ++k, s += 4, dst += n) {
    const T x = v[s[0]];
    const T* a = r + s[1] * n;
    if (s[2] > 0) {
      const T w = T(s[2]);
      const T* b = r + s[3] * n;
      for (int i = 0; i < n; ++i) dst[i] = x * a[i] + w * b[i];
    } else {
      for (int i = 0; i < n; ++i) dst[i] = x * a[i];
    }
  }
}

// one element: the exponents of its products with 2 pi / p and (-2 p)^m, their coefficients by term, the table row
template <typename T>
struct Elem {
  T p[6], w[6], pw[18], ct[78];
  const T* row;
  const T* basis;
  bool h;
};

// an ordered pair of elements: everything of its integrals that does not depend on the distance
template <typename T>
struct Pair {
  T alpha[36], pref[36], pw[180];
  T c15[9], ab[9], fa[9], fb[9], half[9], wss[9], wsp[9], wps[9], wpp[9];
  T kc[2][9], kab[2][9], kfb[2][9], kss[2][9], kps[2][9];
  T hb[9], na[9];
  T rho2, g1, g2;
  int order;
  bool ready;
};

// the valence functions of one element (basis row v) with the 1s core of the other (basis row c)
template <typename T>
static void core_pairs(Pair<T>& e, int side, const T* v, const T* c) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      const int m = 3 * i + j;
      const T p = v[i] + c[9 + j];
      e.kfb[side][m] = c[9 + j] / p;
      e.kc[side][m] = std::pow(T(kPi) / p, T(1.5));
      e.kab[side][m] = v[i] * e.kfb[side][m];
      e.kss[side][m] = v[3 + i] * c[12 + j];
      e.kps[side][m] = v[6 + i] * c[12 + j];
    }
}

template <typename T>
static void fill(Pair<T>& e, const Elem<T>& A, const Elem<T>& B) {
  e.ready = true;
  e.order = (A.h ? 0 : 2) + (B.h ? 0 : 2);
  const T scale = T(2.0 * std::pow(kPi, 2.5));
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) {
      const int m = 6 * i + j;
      const T p = A.p[i], q = B.p[j];
      e.alpha[m] = p * q / (p + q);
      e.pref[m] = scale / (p * q * std::sqrt(p + q));
      const T x = T(-2.0) * e.alpha[m];
      e.pw[m] = T(1.0);
      if (e.order >= 2) {
        e.pw[36 + m] = x;
        e.pw[72 + m] = x * x;
      }
      if (e.order == 4) {
        e.pw[108 + m] = std::pow(x, T(3.0));
        e.pw[144 + m] = std::pow(x, T(4.0));
      }
    }
  const T* ba = A.basis;
  const T* bb = B.basis;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      const int m = 3 * i + j;
      const T p = ba[i] + bb[j];
      e.fa[m] = ba[i] / p;
      e.fb[m] = bb[j] / p;
      e.c15[m] = std::pow(T(kPi) / p, T(1.5));
      e.ab[m] = ba[i] * e.fb[m];
      e.half[m] = T(0.5) / p;
      e.wss[m] = ba[3 + i] * bb[3 + j];
      e.wsp[m] = ba[3 + i] * bb[6 + j];
      e.wps[m] = ba[6 + i] * bb[3 + j];
      e.wpp[m] = ba[6 + i] * bb[6 + j];
    }
  core_pairs(e, 0, ba, bb);
  core_pairs(e, 1, bb, ba);
  // a heavy atom bonded to hydrogen takes its X-H resonance parameters
  const T* ta = A.row;
  const T* tb = B.row;
  const T* sa = ta + ((B.h && !A.h) ? 4 : 0);
  const T* sb = tb + ((A.h && !B.h) ? 4 : 0);
  const T b1[9] = {sa[0], sa[1], sa[0], sa[1], ta[8], ta[0], ta[1], tb[0], tb[1]};
  const T b2[9] = {sb[0], sb[0], sb[1], sb[1], tb[8], tb[10], tb[10], ta[10], ta[10]};
  const T a1[9] = {sa[2], sa[3], sa[2], sa[3], ta[9], ta[2], ta[3], tb[2], tb[3]};
  const T a2[9] = {sb[2], sb[2], sb[3], sb[3], tb[9], tb[11], tb[11], ta[11], ta[11]};
  for (int j = 0; j < 9; ++j) {
    e.hb[j] = T(0.5) * (b1[j] + b2[j]);
    e.na[j] = -(a1[j] + a2[j]);
  }
  const T rho = ta[14] + tb[14];
  e.rho2 = rho * rho;
  e.g1 = T(0.5) * (ta[18] + tb[18]);
  e.g2 = T(0.5) * (ta[19] + tb[19]);
}

template <typename T>
inline void mm4(const T* a, const T* b, T* o) {
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      T s = T(0.0);
      for (int l = 0; l < 4; ++l) s += a[4 * i + l] * b[4 * l + j];
      o[4 * i + j] = s;
    }
}

// attraction of the products of one center by a unit charge at -v, (4, 4) with zeros beyond the orbitals
template <typename T>
inline void attraction(const Elem<T>& A, const T* v, const Tables<T>& c, T* r, T* V) {
  const int nt = A.h ? 1 : 13;
  hermite(A.p, A.pw, 6, v, A.h ? 0 : 2, c, r);
  T pairs[10] = {};
  for (int t = 0; t < nt; ++t) {
    const T* rs = r + c.att[t] * 6;
    const T* ct = A.ct + 6 * t;
    T s = T(0.0);
    for (int i = 0; i < 6; ++i) s += ct[i] * rs[i] * A.w[i];
    pairs[c.term_pair[t]] += s;
  }
  const int n = A.h ? 1 : 4;
  for (int i = 0; i < 16; ++i) V[i] = T(0.0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) V[4 * i + j] = pairs[c.pair_index[4 * i + j]];
}

template <typename T>
std::vector<torch::Tensor> run(const std::vector<torch::Tensor>& el, const std::vector<torch::Tensor>& tab,
                               const torch::Tensor& pos_t, const torch::Tensor& ea_t, const torch::Tensor& has_t,
                               const torch::Tensor& valid_t, const torch::Tensor& pa_t, const torch::Tensor& pb_t,
                               const torch::Tensor& dense_t, int64_t n_struct, int64_t nb, int64_t k, bool second) {
  const double hartree_d = 1.0 / 3.674932248e-2;
  const T hartree = T(hartree_d);
  std::vector<torch::Tensor> held;
  auto data = [&held](const torch::Tensor& t) {
    held.push_back(t.contiguous());
    return held.back().template data_ptr<T>();
  };
  auto ints = [&held](const torch::Tensor& t) {
    held.push_back(t.contiguous());
    return held.back().template data_ptr<int64_t>();
  };
  auto flags = [&held](const torch::Tensor& t) {
    held.push_back(t.contiguous());
    return held.back().template data_ptr<bool>();
  };
  held.reserve(64);

  Tables<T> c;
  c.boys = data(tab[0]);
  c.cols = tab[0].size(1);
  for (int o = 0; o < 3; ++o) {
    c.steps[o] = ints(tab[1 + 2 * o]);
    c.n_steps[o] = tab[1 + 2 * o].size(0);
    c.out[o] = ints(tab[2 + 2 * o]);
    c.n_out[o] = tab[2 + 2 * o].size(0);
  }
  c.att = ints(tab[7]);
  for (int g = 0; g < 4; ++g) {
    c.slot[g] = ints(tab[8 + 2 * g]);
    c.sign[g] = data(tab[9 + 2 * g]);
  }
  c.term_pair = ints(tab[16]);
  c.pair_index = ints(tab[17]);
  c.sp = data(tab[18]);

  const T* table = data(el[0]);
  const T* basis = data(el[1]);
  const T* prod = data(el[2]);
  const T* coef = data(el[3]);
  const T* diag = data(el[4]);
  const T* f1 = data(el[5]);
  const T* w1e = data(el[6]);
  const T* pos = data(pos_t);
  const int64_t* ea = ints(ea_t);
  const bool* has = flags(has_t);
  const bool* valid = flags(valid_t);
  const int64_t* pa = ints(pa_t);
  const int64_t* pb = ints(pb_t);
  const int64_t* dense = ints(dense_t);
  const int64_t n_el = el[0].size(0), n_atoms = ea_t.size(0), n_pairs = pa_t.size(0);
  const int64_t kk = k * k;

  std::vector<Elem<T>> elems(n_el);
  for (int64_t e = 0; e < n_el; ++e) {
    Elem<T>& A = elems[e];
    A.row = table + 21 * e;
    A.basis = basis + 15 * e;
    A.h = A.row[20] > T(0.5);
    for (int i = 0; i < 6; ++i) {
      const T p = prod[6 * e + i];
      const T x = T(-2.0) * p;
      A.p[i] = p;
      A.w[i] = T(2.0 * kPi) / p;
      A.pw[i] = T(1.0);
      A.pw[6 + i] = x;
      A.pw[12 + i] = x * x;
      for (int t = 0; t < 13; ++t) A.ct[6 * t + i] = coef[(6 * e + i) * 13 + t];
    }
  }
  std::vector<Pair<T>> pairs(n_el * n_el);
  for (auto& e : pairs) e.ready = false;

  std::vector<T> mask(4 * n_atoms, T(0.0));
  for (int64_t a = 0; a < n_atoms; ++a)
    for (int64_t i = 0; i < k; ++i) mask[4 * a + i] = has[a * k + i] ? T(1.0) : T(0.0);

  auto options = pos_t.options();
  torch::Tensor W2_t = torch::empty({n_pairs, k, k, k, k}, options);
  torch::Tensor ec_t = torch::empty({n_pairs}, options);
  T* W2 = W2_t.template data_ptr<T>();
  T* ec = ec_t.template data_ptr<T>();

  // the sources of the dense matrices: the atom blocks, the pair blocks and a zero
  const int64_t n_src = (n_atoms + n_pairs) * kk + 1, off = n_atoms * kk;
  std::vector<T> src((second ? 6 : 4) * n_src, T(0.0));
  T* src_s = src.data();
  T* src_b = src_s + n_src;
  T* src_h = src_b + n_src;
  T* src_1 = src_h + n_src;
  T* src_k = second ? src_1 + n_src : nullptr;
  T* src_2 = second ? src_k + n_src : nullptr;
  std::vector<T> add((second ? 64 : 32) * n_pairs);
  std::vector<T> r(70 * 36);

  for (int64_t q = 0; q < n_pairs; ++q) {
    const int64_t ia = pa[q], ib = pb[q];
    const Elem<T>& A = elems[ea[ia]];
    const Elem<T>& B = elems[ea[ib]];
    Pair<T>& e = pairs[ea[ia] * n_el + ea[ib]];
    if (!e.ready) fill(e, A, B);
    const T* ta = A.row;
    const T* tb = B.row;
    const T* mA = mask.data() + 4 * ia;
    const T* mB = mask.data() + 4 * ib;
    T vec[3], mvec[3], ev[3];
    for (int d = 0; d < 3; ++d) {
      vec[d] = pos[3 * ib + d] - pos[3 * ia + d];
      mvec[d] = pos[3 * ia + d] - pos[3 * ib + d];
    }
    const T r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
    const T R = std::sqrt(r2);
    for (int d = 0; d < 3; ++d) ev[d] = vec[d] / R;

    // repulsion integrals of the products at the size of the two atoms
    const int TA = A.h ? 1 : 13, TB = B.h ? 1 : 13, na = A.h ? 1 : 4, nbo = B.h ? 1 : 4;
    const int g = (A.h ? 0 : 2) + (B.h ? 0 : 1), o = e.order / 2;
    hermite(e.alpha, e.pw, 36, mvec, e.order, c, r.data());
    for (int64_t h = 0; h < c.n_out[o]; ++h) {
      T* rs = r.data() + c.out[o][h] * 36;
      for (int m = 0; m < 36; ++m) rs[m] *= e.pref[m];
    }
    T rows[10][13] = {}, pv[10][10] = {};
    for (int t = 0; t < TA; ++t) {
      const T* ca = A.ct + 6 * t;
      for (int u = 0; u < TB; ++u) {
        const T* rs = r.data() + c.slot[g][t * TB + u] * 36;
        const T* cb = B.ct + 6 * u;
        const T sg = c.sign[g][t * TB + u];
        T s = T(0.0);
        for (int i = 0; i < 6; ++i) {
          T x = T(0.0);
          for (int j = 0; j < 6; ++j) x += rs[6 * i + j] * cb[j];
          s += ca[i] * (x * sg);
        }
        rows[c.term_pair[t]][u] += s;
      }
    }
    for (int i = 0; i < 10; ++i)
      for (int u = 0; u < TB; ++u) pv[i][c.term_pair[u]] += rows[i][u];
    T W[256] = {};
    for (int i = 0; i < na; ++i)
      for (int j = 0; j < na; ++j) {
        const T* row = pv[c.pair_index[4 * i + j]];
        const T mm = mA[i] * mA[j];
        for (int l = 0; l < nbo; ++l)
          for (int m = 0; m < nbo; ++m)
            W[((4 * i + j) * 4 + l) * 4 + m] = row[c.pair_index[4 * l + m]] * (mm * (mB[l] * mB[m]));
      }

    // the Klopman-Ohno factor scales the Gaussian integrals to the MNDO form
    const T mndo = T(1.0) / std::sqrt(R * R + e.rho2);
    const T f = mndo / W[0];
    const T za = ta[13], zb = tb[13];
    const T zbf = zb * f, zaf = za * f;
    for (int64_t i = 0; i < k; ++i)
      for (int64_t j = 0; j < k; ++j)
        for (int64_t l = 0; l < k; ++l)
          for (int64_t m = 0; m < k; ++m)
            W2[((((q * k + i) * k + j) * k + l) * k) + m] = f * W[((4 * i + j) * 4 + l) * 4 + m] * hartree;
    ec[q] = f * za * zb / R * hartree;

    T VA[16], VB[16];
    attraction(A, mvec, c, r.data(), VA);
    attraction(B, vec, c, r.data(), VB);

    // overlaps of the valence functions, and of the valence functions with the 1s cores
    T S[16] = {}, beta[16] = {};
    {
      T ss = T(0.0), sp = T(0.0), ps = T(0.0), ppr = T(0.0), ppd = T(0.0);
      for (int m = 0; m < 9; ++m) {
        const T K = e.c15[m] * std::exp(-e.ab[m] * r2);
        ss += e.wss[m] * K;
        sp += e.wsp[m] * K * e.fa[m];
        ps += e.wps[m] * K * e.fb[m];
        const T wpp = e.wpp[m] * K;
        ppr += wpp * e.fa[m] * e.fb[m];
        ppd += wpp * e.half[m];
      }
      sp = -sp;
      ppr = -ppr;
      S[0] = ss;
      for (int i = 0; i < 3; ++i) {
        S[1 + i] = sp * vec[i];
        S[4 * (1 + i)] = ps * vec[i];
        for (int j = 0; j < 3; ++j) S[4 * (1 + i) + 1 + j] = ppr * vec[i] * vec[j] + (i == j ? ppd : T(0.0));
      }
    }
    // resonance integrals along the bond, then the factors of the core potentials
    T v[9] = {};
    const T sqrt_r = std::sqrt(R);
    const int n_res = (A.h && B.h) ? 1 : 5;
    for (int j = 0; j < 9; ++j) {
      const bool need = j < n_res || ((j == 5 || j == 6) && !B.h) || (j >= 7 && !A.h);
      if (need) v[j] = e.hb[j] * sqrt_r * std::exp(e.na[j] * R * R);
    }
    beta[0] = v[0];
    for (int i = 0; i < 3; ++i) {
      beta[1 + i] = -(v[2] * ev[i]);
      beta[4 * (1 + i)] = v[1] * ev[i];
      for (int j = 0; j < 3; ++j) {
        const T ee = ev[i] * ev[j];
        beta[4 * (1 + i) + 1 + j] = -v[3] * ee + v[4] * ((i == j ? T(1.0) : T(0.0)) - ee);
      }
    }
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
        const T m = mA[i] * mB[j];
        S[4 * i + j] *= m;
        beta[4 * i + j] *= m;
      }

    // effective core potentials: A in the field of the core of B (side 0), B in that of A (side 1)
    T* blocks = add.data() + (second ? 64 : 32) * q;
    for (int side = 0; side < 2; ++side) {
      const Elem<T>& other = side == 0 ? B : A;
      const T* m = side == 0 ? mA : mB;
      const T* V = side == 0 ? VA : VB;
      const T zf = side == 0 ? zbf : zaf;
      T* out = blocks + 16 * side;
      T sc[4] = {}, gc[4] = {};
      const T keep = T(1.0) - other.row[20];
      if (keep != T(0.0)) {
        T ss = T(0.0), ps = T(0.0);
        for (int n = 0; n < 9; ++n) {
          const T K = e.kc[side][n] * std::exp(-e.kab[side][n] * r2);
          ss += e.kss[side][n] * K;
          ps += e.kps[side][n] * K * e.kfb[side][n];
        }
        const T* d = side == 0 ? vec : mvec;
        const T sgn = side == 0 ? T(1.0) : T(-1.0);
        sc[0] = ss * m[0];
        gc[0] = v[5 + 2 * side] * m[0];
        for (int i = 0; i < 3; ++i) {
          sc[1 + i] = ps * d[i] * m[1 + i];
          gc[1 + i] = v[6 + 2 * side] * (sgn * ev[i]) * m[1 + i];
        }
      }
      const T fc = other.row[12];
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
          const T ve = (-(sc[i] * gc[j] + gc[i] * sc[j]) - fc * sc[i] * sc[j]) * keep;
          out[4 * i + j] = -zf * V[4 * i + j] * (m[i] * m[j]) + ve;
        }
    }

    // local one-center energies of each atom in the field of the other
    T LA[16], LB[16];
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
        const T da = i == j ? (i == 0 ? ta[15] : ta[16]) : T(0.0);
        const T db = i == j ? (i == 0 ? tb[15] : tb[16]) : T(0.0);
        LA[4 * i + j] = (da - zbf * W[(4 * i + j) * 16] * c.sp[4 * i + j]) * (mA[i] * mA[j]);
        LB[4 * i + j] = (db - zaf * W[4 * i + j] * c.sp[4 * i + j]) * (mB[i] * mB[j]);
      }

    const int64_t base = off + q * kk;
    for (int64_t i = 0; i < k; ++i)
      for (int64_t j = 0; j < k; ++j) {
        const T m = mA[i] * mB[j];
        src_s[base + i * k + j] = S[4 * i + j];
        src_b[base + i * k + j] = beta[4 * i + j];
        src_h[base + i * k + j] = beta[4 * i + j];
        src_1[base + i * k + j] = e.g1 * m;
      }
    if (second) {
      T St[16], MA[16], MB[16], x[16], y[16], z[16];
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) St[4 * i + j] = S[4 * j + i];
      mm4(S, St, MA);
      mm4(St, S, MB);
      const T fa = ta[17] / T(8.0), fb = tb[17] / T(8.0);
      mm4(LA, MA, x);
      mm4(MA, LA, y);
      mm4(S, LB, z);
      for (int i = 0; i < 16; ++i) {
        x[i] += y[i];
        z[i] *= T(2.0);
      }
      mm4(z, St, y);
      for (int i = 0; i < 16; ++i) blocks[32 + i] = fa * (x[i] - y[i]);
      mm4(LB, MB, x);
      mm4(MB, LB, y);
      mm4(St, LA, z);
      for (int i = 0; i < 16; ++i) {
        x[i] += y[i];
        z[i] *= T(2.0);
      }
      mm4(z, S, y);
      for (int i = 0; i < 16; ++i) blocks[48 + i] = fb * (x[i] - y[i]);
      // the s and the p-averaged local energies of the two-center second-order terms
      const T lpa = (LA[5] + LA[10] + LA[15]) / T(3.0), lpb = (LB[5] + LB[10] + LB[15]) / T(3.0);
      for (int64_t i = 0; i < k; ++i)
        for (int64_t j = 0; j < k; ++j) {
          src_k[base + i * k + j] = S[4 * i + j] * ((i == 0 ? LA[0] : lpa) - (j == 0 ? LB[0] : lpb));
          src_2[base + i * k + j] = e.g2 * (mA[i] * mB[j]);
        }
    }
  }

  // the diagonal blocks, summed in the order of the reference: every first atom, then every second atom
  std::vector<T> atom(16 * n_atoms, T(0.0));
  for (int64_t a = 0; a < n_atoms; ++a)
    for (int i = 0; i < 4; ++i) atom[16 * a + 5 * i] = diag[4 * ea[a] + i] * (mask[4 * a + i] * mask[4 * a + i]);
  const int64_t width = second ? 64 : 32;
  for (int part = 0; part < (second ? 4 : 2); ++part) {
    const int64_t* at = part % 2 == 0 ? pa : pb;
    for (int64_t q = 0; q < n_pairs; ++q) {
      const T* b = add.data() + width * q + 16 * part;
      T* a = atom.data() + 16 * at[q];
      for (int i = 0; i < 16; ++i) a[i] += b[i];
    }
  }
  for (int64_t a = 0; a < n_atoms; ++a)
    for (int64_t i = 0; i < k; ++i)
      for (int64_t j = 0; j < k; ++j) {
        src_h[a * kk + i * k + j] = atom[16 * a + 4 * i + j];
        src_1[a * kk + i * k + j] = f1[ea[a]] * (mask[4 * a + i] * mask[4 * a + j]);
      }

  const int64_t n_dense = n_struct * nb * nb;
  torch::Tensor S_t = torch::empty({n_struct, nb, nb}, options);
  torch::Tensor B_t = torch::empty({n_struct, nb, nb}, options);
  torch::Tensor H_t = torch::empty({n_struct, nb, nb}, options);
  T* Sf = S_t.template data_ptr<T>();
  T* Bf = B_t.template data_ptr<T>();
  T* H = H_t.template data_ptr<T>();
  for (int64_t d = 0; d < n_dense; ++d) {
    Sf[d] = src_s[dense[d]];
    Bf[d] = src_b[dense[d]];
    H[d] = src_h[dense[d]];
  }
  {
    torch::Tensor X_t = torch::matmul(S_t, B_t);
    const T* X = X_t.template data_ptr<T>();
    for (int64_t s = 0; s < n_struct; ++s)
      for (int64_t i = 0; i < nb; ++i)
        for (int64_t j = 0; j < nb; ++j) {
          const int64_t d = (s * nb + i) * nb + j, dt = (s * nb + j) * nb + i;
          H[d] -= T(0.5) * src_1[dense[d]] * (X[d] + X[dt]);
        }
  }
  if (second) {
    torch::Tensor K_t = torch::empty({n_struct, nb, nb}, options);
    T* K = K_t.template data_ptr<T>();
    for (int64_t s = 0; s < n_struct; ++s)
      for (int64_t i = 0; i < nb; ++i)
        for (int64_t j = 0; j < nb; ++j) {
          const int64_t d = (s * nb + i) * nb + j, dt = (s * nb + j) * nb + i;
          K[d] = i < j ? src_k[dense[d]] : (i > j ? -src_k[dense[dt]] : T(0.0));
        }
    torch::Tensor KS_t = torch::matmul(K_t, S_t), SK_t = torch::matmul(S_t, K_t);
    const T* KS = KS_t.template data_ptr<T>();
    const T* SK = SK_t.template data_ptr<T>();
    for (int64_t d = 0; d < n_dense; ++d) H[d] += src_2[dense[d]] / T(8.0) * (KS[d] - SK[d]);
  }
  // the padding of smaller structures sits far above every orbital
  const T shift = T(1.0e4 / hartree_d);
  for (int64_t s = 0; s < n_struct; ++s)
    for (int64_t i = 0; i < nb; ++i) {
      T* row = H + (s * nb + i) * nb;
      for (int64_t j = 0; j < nb; ++j) row[j] = (row[j] + ((i == j && !valid[s * nb + i]) ? shift : T(0.0))) * hartree;
    }

  torch::Tensor W1_t = torch::empty({n_atoms, k, k, k, k}, options);
  T* W1 = W1_t.template data_ptr<T>();
  for (int64_t a = 0; a < n_atoms; ++a) {
    const T* w = w1e + 256 * ea[a];
    const T* m = mask.data() + 4 * a;
    for (int64_t i = 0; i < k; ++i)
      for (int64_t j = 0; j < k; ++j)
        for (int64_t l = 0; l < k; ++l)
          for (int64_t n = 0; n < k; ++n)
            *W1++ = w[((4 * i + j) * 4 + l) * 4 + n] * (m[i] * m[j] * m[l] * m[n]);
  }
  return {H_t, W1_t, W2_t, ec_t};
}

template <typename T>
torch::Tensor boys_of(const torch::Tensor& t, int64_t m_max, const torch::Tensor& table) {
  auto tc = t.contiguous();
  auto tb = table.contiguous();
  torch::Tensor out = torch::empty({tc.numel(), m_max + 1}, tc.options());
  const T* x = tc.template data_ptr<T>();
  T* f = out.template data_ptr<T>();
  for (int64_t i = 0; i < tc.numel(); ++i)
    boys(x[i], static_cast<int>(m_max), tb.template data_ptr<T>(), tb.size(1), f + i * (m_max + 1));
  return out;
}

}  // namespace

std::vector<torch::Tensor> pair_matrices(std::vector<torch::Tensor> el, std::vector<torch::Tensor> tables,
                                         torch::Tensor pos, torch::Tensor ea, torch::Tensor has, torch::Tensor valid,
                                         torch::Tensor pair_a, torch::Tensor pair_b, torch::Tensor dense,
                                         int64_t n_struct, int64_t n_basis, int64_t k, bool second) {
  torch::NoGradGuard guard;
  TORCH_CHECK(el.size() == 7 && tables.size() == 19 && el[0].size(1) == 21 && el[1].size(1) == 15
              && el[2].size(1) == 6 && el[3].size(1) == 6 && el[3].size(2) == 13, "omx_cpp: unexpected tables");
  TORCH_CHECK(ea.scalar_type() == torch::kLong && pair_a.scalar_type() == torch::kLong
              && pair_b.scalar_type() == torch::kLong && dense.scalar_type() == torch::kLong
              && has.scalar_type() == torch::kBool && valid.scalar_type() == torch::kBool,
              "omx_cpp: unexpected index types");
  if (pos.scalar_type() == torch::kFloat64)
    return run<double>(el, tables, pos, ea, has, valid, pair_a, pair_b, dense, n_struct, n_basis, k, second);
  TORCH_CHECK(pos.scalar_type() == torch::kFloat32, "omx_cpp: float32 or float64");
  return run<float>(el, tables, pos, ea, has, valid, pair_a, pair_b, dense, n_struct, n_basis, k, second);
}

torch::Tensor boys_values(torch::Tensor t, int64_t m_max, torch::Tensor table) {
  if (t.scalar_type() == torch::kFloat64) return boys_of<double>(t, m_max, table);
  TORCH_CHECK(t.scalar_type() == torch::kFloat32, "omx_cpp: float32 or float64");
  return boys_of<float>(t, m_max, table);
}
"""

# the per-element terms in the order the kernel reads them
_TERMS = ("table", "basis", "p", "E", "diag", "f1", "W1")


def _module():
    from xnn.common.models.cpu_extension import load
    return load("xnn_omx_cpp", _SOURCE, ["pair_matrices", "boys_values"])


def available() -> bool:
    """Whether the C++ build is turned on and compiles here (checked once)."""
    return _module() is not None


@functools.lru_cache(maxsize=None)
def _tables(dtype: torch.dtype) -> List[Tensor]:
    """The fixed tables of the kernel: the Boys table, the Hermite recursion of the orders 0, 2 and 4 (the steps
    and the slots of the integrals, :func:`~.omx_host._hermite_plan`), the slots of the terms of the attraction
    and of every term pair of the four bra-ket sizes with their signs, and the orbital-pair maps."""
    from .omx import _SP_BLOCKS
    c = coulomb_constants(torch.device("cpu"), dtype)
    out = [c["boys_table"].contiguous()]
    slots: Dict[int, Tensor] = {}
    for order in (0, 2, 4):
        steps, places = omx_host._hermite_plan(order)
        slots[order] = torch.tensor(places, dtype=torch.long)
        out += [torch.tensor(steps, dtype=torch.long).reshape(-1, 4), slots[order]]
    out.append(slots[2][c["terms_" + str(len(TERMS))]])
    for ta in (1, len(TERMS)):
        for tb in (1, len(TERMS)):
            tag = str(ta) + "_" + str(tb)
            keys = c["keys_" + tag][torch.div(c["index_" + tag], tb, rounding_mode="floor")]
            out += [slots[(2 if ta > 1 else 0) + (2 if tb > 1 else 0)][keys], c["sign_" + tag]]
    out += [c["term_pairs_4"].argmax(1), c["pair_index"], torch.tensor(_SP_BLOCKS, dtype=dtype)]
    return out


def boys(t: Tensor, m_max: int) -> Optional[Tensor]:
    """The Boys functions of the kernel, ``F_0 .. F_m_max`` at ``t`` with shape ``(t.numel(), m_max + 1)``, or
    ``None`` without the kernel."""
    module = _module()
    return None if module is None else module.boys_values(t, m_max, _tables(t.dtype)[0])


def pair_matrices(el: Dict[str, Tensor], layout, pos: Tensor, ea: Tensor, has: Tensor, valid: Tensor, k: int,
                  second_order: bool, one_group: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """:func:`~.omx.omx_pair_matrices` in C++ for CPU tensors of one floating type without gradients, and
    :func:`~.omx_host.pair_matrices` for anything else or without the kernel.

    Parameters
    ----------
    el : dict
        The per-element terms of :func:`~.omx.omx_element_terms`.
    layout : Layout
        Index maps of the batch.
    pos : Tensor
        Positions ``(N, 3)``, bohr (float64 or float32).
    ea, has, valid : Tensor
        Element index of every atom, its orbitals ``(N, k)`` and the real basis functions ``(B, n)``.
    k : int
        Orbitals per atom block (1 or 4).
    second_order : bool
        Include the second-order orthogonalization terms.
    one_group : int
        The pair bound of the padded repulsion group of the other forms; every pair is evaluated at the size of
        its atoms here.

    Returns
    -------
    tuple of Tensor
        The core Hamiltonian, the one- and two-center two-electron integrals and the core-core energies.
    """
    module = _module()
    dtype = pos.dtype
    if (module is None or pos.device.type != "cpu" or dtype not in (torch.float64, torch.float32)
            or any(el[name].dtype != dtype for name in _TERMS)):
        return omx_host.pair_matrices(el, layout, pos, ea, has, valid, k, second_order, one_group)
    H, W1, W2, e_core = module.pair_matrices([el[name] for name in _TERMS], _tables(dtype), pos, ea, has, valid,
                                             layout.pair_a, layout.pair_b, layout._dense_map(False),
                                             layout.n_struct, layout.n_basis, k, second_order)
    return H, W1, W2, e_core
