// Tile-level execution simulator coupled to DRAMsim3 (cycle-level DRAM). 8-bit operands, 1 GHz clock.
//
// Jobs are read from stdin, one per line (dimensions are ordered N S M, sizes in bytes):
//   id cfg GBF LBF port  N S M  BN BS BM  UN US UM  o1 o2 o3  kmax
//     cfg         DRAMsim3 configuration file
//     port        GBF port width in bytes per cycle (0: ideal port)
//     o1 o2 o3    outer loops, innermost first (0: N, 1: S, 2: M)
//     kmax        jobs with more DRAM traffic than this are simulated for representative tiles and extrapolated
// Output, one line per job:
//   id  latency(ns)  compute(cycles)  DRAM energy(pJ)  DRAM(bytes)  GBF(bytes)  MACs  GBF stalls(cycles)
//
// GBF residency: an array tile is reloaded whenever one of its outer indices changes.
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "dramsim3.h"
using namespace std;
typedef long long L;
static L cl(L a, L b) { return (a + b - 1) / b; }
struct Res {
  double ns, comp, drE, dram, gbfB, macs, stallg;
};
static const int REL[3][2] = {{0, 2}, {0, 1}, {1, 2}}, IRR[3] = {1, 2, 0};  // Y X W
struct Job {
  string id, cfg;
  L G, Lb, bw;
  L D[3], B[3], U[3];
  int o[3];
  L kmax;
};
static double energy(const string& d) {
  ifstream f(d + "/dramsim3.txt");
  string s;
  double e = 0;
  while (getline(f, s)) {
    if (s.find("total_energy") != string::npos) {
      auto p = s.find('=');
      e += atof(s.c_str() + p + 1);
    }
  }
  return e;
}
// simulate outer iterations: tile index ranges [lo,hi) for every dim
static Res run(const Job& J, const L lo[3], const L hi[3]) {
  using namespace dramsim3;
  vector<L> n(3);
  for (int i = 0; i < 3; i++) n[i] = cl(J.D[i], J.B[i]);
  unordered_map<uint64_t, int> rd, wr;
  L pend = 0;
  deque<pair<int, L>> dummy;
  struct Xfer {
    int step;
    bool wr;
    L addr, end;
    int after;
  };  // after: compute step that must be finished first (-1 none)
  vector<L> nR;
  vector<double> compT;
  struct Step {
    double comp;
    L reads;
    bool flush;
  };
  vector<Step> st;
  deque<Xfer> q;
  vector<L> remain;
  L last[3] = {-1, -1, -1};
  L base[3] = {0, 1LL << 33, 2LL << 33};
  L lastLine[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
  auto sz = [&](int d, L t) { return min(J.B[d], J.D[d] - t * J.B[d]); };
  int k = J.o[0];
  Res R{};
  // footprints
  int PA = -1;
  for (int a = 0; a < 3; a++)
    if (IRR[a] == k) PA = a;
  L paF = J.B[REL[PA][0]] * J.B[REL[PA][1]], nonF = 0;
  for (int a = 0; a < 3; a++)
    if (a != PA) nonF += min(J.B[REL[a][0]], REL[a][0] == k ? J.B[k] : J.B[REL[a][0]]) * J.B[REL[a][1]];
  L freeB = J.G - paF - nonF;
  bool paDouble = freeB >= paF;
  L winB = max<L>(nonF, min<L>(max<L>(freeB, 0), 65536));
  int un[2], c = 0;
  for (int i = 0; i < 3; i++)
    if (i != k) un[c++] = i;
  L lbNon = 0;
  for (int a = 0; a < 3; a++)
    if (a != PA) lbNon += min(J.U[k], J.B[k]) * J.B[REL[a][0] == k ? REL[a][1] : REL[a][0]];
  bool paLBF = lbNon + paF <= J.Lb;
  struct Pend {
    int a;
    L addr, len;
    int step;
    bool v = false;
  };
  Pend wb[3];
  vector<Xfer> xs;
  vector<L> stepBytes;
  vector<int> paStart;  // step index at which PA changes
  auto add = [&](int step, bool w, int a, L addr, L len, int after) {
    xs.push_back({step, w, addr, addr + len, after});
    R.dram += len;
  };
  int step = 0;
  L t[3];
  L stor = 1LL << 62;
  (void)stor;
  for (t[J.o[2]] = lo[J.o[2]]; t[J.o[2]] < hi[J.o[2]]; t[J.o[2]]++)
    for (t[J.o[1]] = lo[J.o[1]]; t[J.o[1]] < hi[J.o[1]]; t[J.o[1]]++)
      for (t[k] = lo[k]; t[k] < hi[k]; t[k]++) {
        bool paNew = false;
        L gb = 0;
        for (int a : {2, 1, 0}) {
          int i = REL[a][0], j = REL[a][1];
          L id = t[i] * n[j] + t[j];
          bool nw = id != last[a];
          L f = sz(i, t[i]) * sz(j, t[j]);
          if (nw) {
            int in = (i == k) ? i : (j == k) ? j : ((J.o[1] == i) ? i : j), ot = i + j - in;
            L off = t[ot] * J.B[ot] * J.D[in] + sz(ot, t[ot]) * t[in] * J.B[in];
            if (a == 0 && wb[0].v) add(step, true, 0, wb[0].addr, wb[0].len, step - 1);
            add(step, false, a, base[a] + off, f, (a == PA && !paDouble) ? step - 1 : -1);
            if (a == 0) wb[0] = {0, base[0] + off, f, step, true};
            if (a == PA) paNew = true;
            last[a] = id;
            if (a != PA || paLBF) gb += f * (a == 0 ? 2 : 1);
          }
        }
        if (!paLBF)
          gb += sz(REL[PA][0], t[REL[PA][0]]) * sz(REL[PA][1], t[REL[PA][1]]) * (PA == 0 ? 2 : 1) *
                cl(sz(k, t[k]), J.U[k]);
        double cy = 1;
        for (int d = 0; d < 3; d++) cy *= cl(sz(d, t[d]), J.U[d]);
        double g = J.bw > 0 ? (double)gb / J.bw : 0;
        R.comp += cy;
        R.gbfB += gb;
        R.stallg += max(0., g - cy);
        R.macs += (double)sz(0, t[0]) * sz(1, t[1]) * sz(2, t[2]);
        double fill = (paNew && step) ? 16 + ceil(log2((double)max<L>(1, J.U[1]))) : 0;
        st.push_back({max(cy, g) + fill, 0, paNew});
        step++;
      }
  if (wb[0].v) add(step, true, 0, wb[0].addr, wb[0].len, step - 1);
  int NS = step;
  vector<L> need(NS + 1, 0), arr(NS + 1, 0);
  vector<char> issued(NS + 1, 0);
  static unordered_map<string, int> LS;
  int ls = LS.count(J.cfg) ? LS[J.cfg] : 0;
  if (!ls) {
    MemorySystem m0(J.cfg, "/dev/shm", [](uint64_t) {}, [](uint64_t) {});
    ls = LS[J.cfg] = m0.GetBusBits() * m0.GetBurstLength() / 8;
  }
  // line coalescing on contiguous streams
  vector<Xfer> ys, wq;
  ys.reserve(xs.size());
  vector<L> cumB(NS + 2, 0);
  {
    L ln[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
    for (auto& x : xs) {
      int a = x.addr >> 33;
      L s = x.addr / ls, e = (x.end - 1) / ls;
      if (s == ln[a][x.wr]) s++;
      if (e < s) continue;
      ln[a][x.wr] = e;
      (x.wr ? wq : ys).push_back({x.step, x.wr, s, e + 1, x.after});
      if (!x.wr) need[x.step] += e + 1 - s;
      if (!x.wr) cumB[x.step + 1] += (e + 1 - s) * ls;
    }
  }
  for (int i = 0; i <= NS; i++) cumB[i + 1] += cumB[i];
  char dir[64];
  snprintf(dir, 64, "/dev/shm/ds_%d", getpid());
  mkdir(dir, 0755);
  unordered_map<uint64_t, vector<int>> wait;
  L out = 0, wout = 0;
  {
    MemorySystem mem(
        J.cfg, dir,
        [&](uint64_t a) {
          auto it = wait.find(a);
          int s = it->second.back();
          it->second.pop_back();
          if (it->second.empty()) wait.erase(it);
          arr[s]++;
          out--;
        },
        [&](uint64_t) { wout--; });
    double tck = mem.GetTCK(), now = 0, busyUntil = 0;
    int cs = 0, done = -1;
    bool running = false;
    size_t xi = 0;
    L cur = ys.empty() ? 0 : ys[0].addr;
    size_t wi = 0;
    L wcur = wq.empty() ? 0 : wq[0].addr;
    int per = max(1, 8);
    while (cs < NS || xi < ys.size() || wi < wq.size() || wout > 0 || out > 0) {
      if (running && now >= busyUntil) {
        running = false;
        done = cs;
        cs++;
      }
      if (!running && cs < NS) {
        bool issuedAll = (xi >= ys.size()) || ys[xi].step > cs;  // everything of this step issued
        if (issuedAll && arr[cs] >= need[cs]) {
          running = true;
          double b = max(now - tck, busyUntil);
          busyUntil = b + st[cs].comp;
          if (busyUntil <= now) {
            running = false;
            done = cs;
            cs++;
          }
        }
      }
      // write queue: independent of reads, so that a write-back waiting for its compute step never blocks
      // prefetching
      for (int r = 0; r < per && wi < wq.size(); r++) {
        auto& x = wq[wi];
        if (x.after > done || !mem.WillAcceptTransaction(wcur * ls, true)) break;
        mem.AddTransaction(wcur * ls, true);
        wout++;
        if (++wcur >= x.end) {
          wi++;
          if (wi < wq.size()) wcur = wq[wi].addr;
        }
      }
      for (int r = 0; r < per && xi < ys.size(); r++) {
        auto& x = ys[xi];
        if (x.after > done) break;
        if (x.after >= 0 && wi < wq.size() && wq[wi].step <= x.step)
          break;  // single-buffered tile: old tile must have left the GBF
        if (x.step > cs + 1 && cumB[min(x.step + 1, NS)] - cumB[cs] > winB) break;
        if (!mem.WillAcceptTransaction(cur * ls, false)) break;
        mem.AddTransaction(cur * ls, false);
        wait[(uint64_t)cur * ls].push_back(x.step);
        out++;
        if (++cur >= x.end) {
          xi++;
          if (xi < ys.size()) cur = ys[xi].addr;
        }
      }
      mem.ClockTick();
      now += tck;
      if (xi >= ys.size() && wi >= wq.size() && out == 0 && wout == 0 && (running || cs < NS) &&
          running) {  // nothing left on DRAM: jump
        now = max(now, busyUntil);
        while (cs < NS) {
          if (running) {
            done = cs;
            cs++;
            running = false;
            if (cs < NS) {
              now += st[cs].comp;
              running = true;
            }
          }
        }
      }
    }
    R.ns = now;
    mem.PrintStats();
  }
  R.drE = energy(dir);
  for (auto f : {"/dramsim3.txt", "/dramsim3.json", "/dramsim3epoch.json"}) remove((string(dir) + f).c_str());
  rmdir(dir);
  return R;
}
int main() {
  Job J;
  while (cin >> J.id >> J.cfg >> J.G >> J.Lb >> J.bw) {
    for (L& x : J.D) cin >> x;
    for (L& x : J.B) cin >> x;
    for (L& x : J.U) cin >> x;
    for (int& x : J.o) cin >> x;
    cin >> J.kmax;
    L n[3];
    for (int i = 0; i < 3; i++) n[i] = cl(J.D[i], J.B[i]);
    int k = J.o[0];
    Res T{};
    auto acc = [&](const Res& r, double w) {
      T.ns += w * r.ns;
      T.comp += w * r.comp;
      T.drE += w * r.drE;
      T.dram += w * r.dram;
      T.gbfB += w * r.gbfB;
      T.macs += w * r.macs;
      T.stallg += w * r.stallg;
    };
    double tot = (double)n[0] * n[1] * n[2];
    double bytes = 0;
    for (int a = 0; a < 3; a++)
      bytes += (a == 0 ? 2. : 1.) * J.D[REL[a][0]] * J.D[REL[a][1]] * (IRR[a] == k ? 1 : n[IRR[a]]);
    if (bytes <= J.kmax) {
      L lo[3] = {0, 0, 0};
      acc(run(J, lo, n), 1);
    } else {  // classes of outer (non-k) tiles: full / partial ; k loop measured at two lengths and
              // extrapolated
      int d1 = J.o[1], d2 = J.o[2];
      auto cls = [&](int d) {
        vector<pair<L, L>> v;
        bool part = J.D[d] % J.B[d];
        if (n[d] - part > 0) v.push_back({0, n[d] - part});
        if (part) v.push_back({n[d] - 1, 1});
        return v;
      };
      for (auto a : cls(d1))
        for (auto b : cls(d2)) {
          double w = (double)a.second * b.second;
          L lo[3], hi[3];
          lo[d1] = a.first;
          hi[d1] = a.first + 1;
          lo[d2] = b.first;
          hi[d2] = b.first + 1;
          lo[k] = 0;
          L sb = 0;
          for (int q = 0; q < 3; q++)
            if (IRR[q] != k) sb += (q == 0 ? 2 : 1) * J.B[k] * J.B[REL[q][0] == k ? REL[q][1] : REL[q][0]];
          L nk = n[k];
          bool pk = J.D[k] % J.B[k];
          L K2 = min(nk, max<L>(8, J.kmax / 16 / sb)), K1 = max<L>(1, K2 / 2);
          if (K2 >= nk - pk) {
            hi[k] = nk;
            acc(run(J, lo, hi), w);
          } else {
            hi[k] = K1;
            Res r1 = run(J, lo, hi);
            hi[k] = K2;
            Res r2 = run(J, lo, hi);
            double f = ((double)J.D[k] / J.B[k] - K2) / (K2 - K1);
            acc(r2, w * (1 + f));
            acc(r1, -w * f);
          }
        }
    }
    printf("%s %.6g %.6g %.6g %.8g %.6g %.6g %.6g\n", J.id.c_str(), T.ns, T.comp, T.drE, T.dram, T.gbfB,
           T.macs, T.stallg);
    fflush(stdout);
  }
}
