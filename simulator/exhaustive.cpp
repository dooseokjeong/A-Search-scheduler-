// Minimum DRAM traffic over all integer tiles (B1, B2) of the six A-Search loop cases for a GBF capacity,
// with unit unrolling. Used for the latency lower bound.
// Usage: exhaustive N S M GBF_bytes     Output: traffic  array(0:Y 1:X 2:W)  B1  B2
#include <algorithm>
#include <cstdio>
#include <cstdlib>
typedef long long L;
static L cl(L a, L b) { return (a + b - 1) / b; }
int main(int c, char** v) {
  if (c != 5) return fprintf(stderr, "usage: exhaustive N S M GBF_bytes\n"), 1;
  L N = atoll(v[1]), S = atoll(v[2]), M = atoll(v[3]), G = atoll(v[4]);
  L best = 1LL << 62;
  L be[4] = {0};
  L D[3] = {N, S, M};
  // PA with dims (i,j), third dim k streamed. minimal footprint of non-PA = min over two orders with unit
  // unrolling
  int I[3][3] = {{0, 2, 1}, {0, 1, 2}, {1, 2, 0}};
  for (int p = 0; p < 3; p++) {
    int i = I[p][0], j = I[p][1], k = I[p][2];
    L wp = p == 0 ? 2 : 1;
    auto w = [&](int a, int b) { return (a + b == 2 && a != b && a != 1 && b != 1) ? 2LL : 1LL; };
    for (L a = 1; a <= D[i]; a++) {
      L bm = std::min(D[j], (G - 1) / a);
      for (int t = 0; t < 1; t++) {
        // for fixed a, T is nonincreasing in b -> but footprint grows: b max s.t. a*b+min(a,b)+1<=G
        L b = bm;
        while (b > 0 && a * b + std::min(a, b) + 1 > G) b--;
        if (b < 1) continue;
        L T = wp * D[i] * D[j] + w(j, k) * D[j] * D[k] * cl(D[i], a) + w(i, k) * D[i] * D[k] * cl(D[j], b);
        if (T < best) {
          best = T;
          be[0] = p;
          be[1] = a;
          be[2] = b;
        }
      }
    }
  }
  printf("%lld %lld %lld %lld\n", best, be[0], be[1], be[2]);
}
