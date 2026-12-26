// Draw a picture as a maze. Two parts, both independent of the page:
//   1. makeMaze: turns a drawing (a grid of inked cells) into a maze whose only way from S to G traces the drawing.
//   2. FastRun: runs the maze transformer (weights in maze_model.js) on a maze of any size, with the same
//      shortcuts as weights/run_grid.py, which leave the answer unchanged:
//      - each cell attends only to the cells within 2 rows and 2 columns of it. Every head scores a cell by
//        -100 x its squared distance to one neighbor of the query, so a cell outside that square gets an attention
//        weight below e^-400, which cannot change a 64-bit sum;
//      - a cell is recomputed only if something in its 5 x 5 square changed in the loop before. Otherwise its inputs
//        are the same as last time, so the block gives the same numbers;
//      - it stops once a loop changes nothing. The block is a fixed function, so later loops change nothing either.
(function (root) {
  "use strict";

  // ------------------------------------------------------------------ random numbers with a seed
  function rng(seed) {
    let a = (seed >>> 0) || 1;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function shuffle(a, rand) {
    for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); const t = a[i]; a[i] = a[j]; a[j] = t; }
    return a;
  }

  // ------------------------------------------------------------------ the maze
  // side: odd. Open cells sit at odd rows and columns ("nodes"); the cells between two nodes are walls
  // unless the maze opens them. Every 2 x 2 block of nodes forms one cell of the drawing grid, so the drawing grid
  // has C = floor((side - 1) / 4) cells per side.
  function drawingSide(side) { return Math.floor((side - 1) / 4); }

  // ink: Uint8Array(C * C), 1 where the drawing has ink. Returns null if there is no ink.
  function makeMaze(ink, side, seed) {
    const C = drawingSide(side), m = (side - 1) >> 1, rand = rng(seed);
    const cells = [];
    for (let i = 0; i < C * C; i++) if (ink[i]) cells.push(i);
    if (cells.length === 0) return null;
    const on = new Uint8Array(C * C);
    cells.forEach(i => { on[i] = 1; });

    // 1. one connected shape: join the pieces of the drawing with the shortest bridges
    const comp = new Int32Array(C * C).fill(-1);
    let ncomp = 0;
    const nbrs = (i) => { const r = (i / C) | 0, c = i % C, o = []; if (r > 0) o.push(i - C); if (r < C - 1) o.push(i + C); if (c > 0) o.push(i - 1); if (c < C - 1) o.push(i + 1); return o; };
    for (const s of cells) {
      if (comp[s] >= 0) continue;
      const st = [s]; comp[s] = ncomp;
      while (st.length) { const x = st.pop(); for (const y of nbrs(x)) if (on[y] && comp[y] < 0) { comp[y] = ncomp; st.push(y); } }
      ncomp++;
    }
    const joined = new Uint8Array(ncomp);
    const sizes = new Int32Array(ncomp);
    cells.forEach(i => sizes[comp[i]]++);
    let big = 0; for (let k = 1; k < ncomp; k++) if (sizes[k] > sizes[big]) big = k;
    joined[big] = 1;
    let bridges = 0;
    for (let left = ncomp - 1; left > 0; left--) {
      const from = new Int32Array(C * C).fill(-2), q = [];
      for (let i = 0; i < C * C; i++) if (on[i] && joined[comp[i]]) { from[i] = -1; q.push(i); }
      let hit = -1;
      for (let h = 0; h < q.length && hit < 0; h++) {
        for (const y of nbrs(q[h])) {
          if (from[y] !== -2) continue;
          from[y] = q[h];
          if (on[y] && !joined[comp[y]]) { hit = y; break; }
          q.push(y);
        }
      }
      const k = comp[hit];
      for (let x = from[hit]; x >= 0 && !(on[x] && joined[comp[x]]); x = from[x]) { on[x] = 1; comp[x] = k; bridges++; }
      joined[k] = 1;
    }
    const shape = [];
    for (let i = 0; i < C * C; i++) if (on[i]) shape.push(i);

    // 2. a random spanning tree of the shape's cells, depth first, so its branches are long.
    //    It mostly keeps going straight, so the path runs in long parallel lines and the picture reads clearly.
    const inTree = new Uint8Array(C * C), tree = [], dirOf = new Int32Array(C * C);
    const start = shape[Math.floor(rand() * shape.length)];
    const st = [start]; inTree[start] = 1; dirOf[start] = 0;
    while (st.length) {
      const x = st[st.length - 1];
      const free = nbrs(x).filter(y => on[y] && !inTree[y]);
      if (!free.length) { st.pop(); continue; }
      const ahead = free.find(y => y - x === dirOf[x]);
      const y = ahead !== undefined && rand() < 0.9 ? ahead : free[Math.floor(rand() * free.length)];
      inTree[y] = 1; dirOf[y] = y - x; tree.push([x, y]); st.push(y);
    }

    // 3. one loop through every node of the shape: each drawing cell is a ring of its 4 nodes, and each tree edge
    //    joins two rings into one. A ring that ends up with every node on it is a single closed path.
    const KB = 4194304;                      // node ids stay below 2^22 for mazes up to 4095 x 4095
    const key = (a, b) => (a < b ? a * KB + b : b * KB + a);
    const node = (r, c) => r * m + c;
    const edges = new Set();
    for (const i of shape) {
      const r = 2 * ((i / C) | 0), c = 2 * (i % C);
      edges.add(key(node(r, c), node(r, c + 1))); edges.add(key(node(r, c + 1), node(r + 1, c + 1)));
      edges.add(key(node(r + 1, c + 1), node(r + 1, c))); edges.add(key(node(r + 1, c), node(r, c)));
    }
    for (const [a0, b0] of tree) {
      const a = Math.min(a0, b0), b = Math.max(a0, b0);
      const r = 2 * ((a / C) | 0), c = 2 * (a % C);
      if (b === a + 1) {        // b is to the right of a
        edges.delete(key(node(r, c + 1), node(r + 1, c + 1))); edges.delete(key(node(r, c + 2), node(r + 1, c + 2)));
        edges.add(key(node(r, c + 1), node(r, c + 2))); edges.add(key(node(r + 1, c + 1), node(r + 1, c + 2)));
      } else {                  // b is below a
        edges.delete(key(node(r + 1, c), node(r + 1, c + 1))); edges.delete(key(node(r + 2, c), node(r + 2, c + 1)));
        edges.add(key(node(r + 1, c), node(r + 2, c))); edges.add(key(node(r + 1, c + 1), node(r + 2, c + 1)));
      }
    }
    const adj = new Map();
    for (const e of edges) {
      const a = Math.floor(e / KB), b = e % KB;
      if (!adj.has(a)) adj.set(a, []); if (!adj.has(b)) adj.set(b, []);
      adj.get(a).push(b); adj.get(b).push(a);
    }
    // S is the top-left node of the shape, G its neighbor on the loop; the path goes the long way round.
    let s = Infinity; for (const a of adj.keys()) if (a < s) s = a;
    const g = Math.max(...adj.get(s));
    const ring = [s];
    for (let prev = g, x = s; ;) {
      const nx = adj.get(x)[0] === prev ? adj.get(x)[1] : adj.get(x)[0];
      if (nx === s) break;
      ring.push(nx); prev = x; x = nx;
    }
    // ring runs s -> ... -> g, and g sits next to s; the maze cuts the wall between them shut.

    // 4. the maze: carve the path, then grow a maze from it into every other node without ever closing a loop,
    //    so the whole maze is a tree and the drawn path is the only way from S to G.
    const grid = new Uint8Array(side * side);   // 0 wall, 1 open
    const pix = (nd) => [2 * ((nd / m) | 0) + 1, 2 * (nd % m) + 1];
    const open = (r, c) => { grid[r * side + c] = 1; };
    const seen = new Uint8Array(m * m);
    const path = [];                            // pixel cells of the path, S to G
    for (let k = 0; k < ring.length; k++) {
      const [r, c] = pix(ring[k]); open(r, c); seen[ring[k]] = 1;
      if (k > 0) { const [r0, c0] = pix(ring[k - 1]); const mr = (r + r0) >> 1, mc = (c + c0) >> 1; open(mr, mc); path.push(mr * side + mc); }
      path.push(r * side + c);
    }
    const live = shuffle(ring.slice(), rand);
    while (live.length) {
      const pick = rand() < 0.8 ? live.length - 1 : Math.floor(rand() * live.length);
      const x = live[pick], r = (x / m) | 0, c = x % m;
      const free = [];
      if (r > 0 && !seen[x - m]) free.push(x - m); if (r < m - 1 && !seen[x + m]) free.push(x + m);
      if (c > 0 && !seen[x - 1]) free.push(x - 1); if (c < m - 1 && !seen[x + 1]) free.push(x + 1);
      if (!free.length) { live[pick] = live[live.length - 1]; live.pop(); continue; }
      const y = free[Math.floor(rand() * free.length)];
      seen[y] = 1;
      const [ry, cy] = pix(y), [rx, cx] = pix(x);
      open(ry, cy); open((ry + rx) >> 1, (cy + cx) >> 1);
      live.push(y);
    }
    const sPix = path[0], gPix = path[path.length - 1];
    let text = "";
    for (let i = 0; i < side * side; i++) text += i === sPix ? "S" : i === gPix ? "G" : grid[i] ? " " : "#";
    return { side, text, path, inkCells: cells.length, bridges, shapeCells: shape.length };
  }

  // The only way from S to G, found by search (a check on makeMaze, independent of the transformer).
  function solveBySearch(text, side) {
    const s = text.indexOf("S"), g = text.indexOf("G"), from = new Int32Array(side * side).fill(-2), q = [s];
    from[s] = -1;
    let paths = 0;
    for (let h = 0; h < q.length; h++) {
      const x = q[h], r = (x / side) | 0, c = x % side;
      for (const y of [r > 0 ? x - side : -1, r < side - 1 ? x + side : -1, c > 0 ? x - 1 : -1, c < side - 1 ? x + 1 : -1]) {
        if (y < 0 || text[y] === "#") continue;
        if (from[y] !== -2) { if (from[x] !== y) paths++; continue; }   // reaching a seen cell another way = a loop
        from[y] = x; q.push(y);
      }
    }
    const out = [];
    for (let x = g; x >= 0; x = from[x]) out.push(x);
    return { path: out.reverse(), loops: paths / 2 };
  }

  // ------------------------------------------------------------------ the transformer, fast
  function dense(t) { const a = new Float64Array(t.shape.reduce((x, y) => x * y, 1)); t.idx.forEach((i, j) => { a[i] = t.val[j]; }); return a; }
  function sparse(t) {
    const cols = t.shape[1];
    return { cols, r: Int32Array.from(t.idx, i => Math.floor(i / cols)), c: Int32Array.from(t.idx, i => i % cols), v: Float64Array.from(t.val) };
  }
  function rowTimes(x, xo, W, out, oo) { for (let j = 0; j < W.v.length; j++) out[oo + W.c[j]] += x[xo + W.r[j]] * W.v[j]; }

  // maxSide: the largest maze side to read. The position tables were written for sides up to 128. Above that, they are
  // extended by the formula that wrote them (the row table holds r and r^2, the column table c and c^2), as in the
  // paper's 100,000 x 100,000 run. The block itself is unchanged.
  function loadNet(net, maxSide) {
    const L = net.layers[0], d = net.config.d_model;
    const emb = net.embed.map(dense);
    maxSide = Math.max(maxSide || 128, 128);
    const ext = (t, a, b) => {
      const o = new Float64Array(maxSide * d);
      for (let r = 0; r < maxSide; r++) { o[r * d + a] = r; o[r * d + b] = r * r; }
      for (let i = 0; i < t.length; i++) if (t[i] !== o[i]) throw new Error("position table is not the expected formula");
      return o;
    };
    emb[0] = ext(emb[0], 1, 3); emb[1] = ext(emb[1], 2, 3);
    const heads = L.heads.map(h => {
      const Wq = sparse(h.Wq), Wk = sparse(h.Wk), Wv = sparse(h.Wv), Wo = sparse(h.Wo);
      const qk = [...new Set(Wq.c)].filter(c => Wk.c.includes(c)).sort((x, y) => x - y);   // q.k sums only these columns
      const vc = [...new Set(Wv.c)].sort((x, y) => x - y);
      const keep = (W, cols) => { const m = new Map(cols.map((c, k) => [c, k])), j = [...W.c.keys()].filter(t => m.has(W.c[t]));
        return { cols: cols.length, r: Int32Array.from(j, t => W.r[t]), c: Int32Array.from(j, t => m.get(W.c[t])), v: Float64Array.from(j, t => W.v[t]) }; };
      const om = new Map(vc.map((c, k) => [c, k])), oj = [...Wo.r.keys()].filter(t => om.has(Wo.r[t]));
      return { Wq: keep(Wq, qk), Wk: keep(Wk, qk), Wv: keep(Wv, vc), nq: qk.length, nv: vc.length, scale: Math.sqrt(h.Wq.shape[1]),
               Wo: { r: Int32Array.from(oj, t => om.get(Wo.r[t])), c: Int32Array.from(oj, t => Wo.c[t]), v: Float64Array.from(oj, t => Wo.v[t]) } };
    });
    const N = { cfg: net.config, d, emb, heads, maxSide, W1: sparse(L.W1), b1: dense(L.b1), W2: sparse(L.W2), b2: dense(L.b2), W_out: sparse(net.W_out), b_out: dense(net.b_out) };
    const all = [...net.embed, net.W_out, net.b_out, ...net.layers.flatMap(l => [...l.heads.flatMap(h => [h.Wq, h.Wk, h.Wv, h.Wo]), l.W1, l.b1, l.W2, l.b2])];
    N.total = all.reduce((s, t) => s + t.shape.reduce((x, y) => x * y, 1), 0);
    N.nonzero = all.reduce((s, t) => s + t.idx.length, 0);
    N.hidden = L.W1.shape[1];
    return N;
  }

  function FastRun(N, text, side) {
    if (side > N.maxSide) throw new Error("maze bigger than the position tables");
    const n = side * side, d = N.d, cs = N.cfg.charset, nh = N.heads.length;
    const H = new Float64Array(n * d);
    for (let i = 0; i < n; i++) {
      const r = (i / side) | 0, c = i % side, ch = cs.indexOf(text[i]);
      for (let k = 0; k < d; k++) H[i * d + k] = N.emb[0][r * d + k] + N.emb[1][c * d + k] + N.emb[2][ch * d + k];
    }
    const Q = N.heads.map(h => new Float64Array(n * h.nq)), K = N.heads.map(h => new Float64Array(n * h.nq)), V = N.heads.map(h => new Float64Array(n * h.nv));
    const qkv = (i) => {
      for (let t = 0; t < nh; t++) {
        const h = N.heads[t];
        Q[t].fill(0, i * h.nq, (i + 1) * h.nq); K[t].fill(0, i * h.nq, (i + 1) * h.nq); V[t].fill(0, i * h.nv, (i + 1) * h.nv);
        rowTimes(H, i * d, h.Wq, Q[t], i * h.nq); rowTimes(H, i * d, h.Wk, K[t], i * h.nq); rowTimes(H, i * d, h.Wv, V[t], i * h.nv);
      }
    };
    for (let i = 0; i < n; i++) qkv(i);
    const outW = N.W_out.cols, logits = new Float64Array(outW), out = new Int32Array(n);
    const readCell = (i) => {
      for (let c = 0; c < outW; c++) logits[c] = N.b_out[c];
      rowTimes(H, i * d, N.W_out, logits, 0);
      let k = 0; for (let c = 1; c < outW; c++) if (logits[c] > logits[k]) k = c;
      out[i] = k;
    };
    for (let i = 0; i < n; i++) readCell(i);

    let active = Int32Array.from({ length: n }, (_, i) => i), nActive = n, Hn = new Float64Array(1024 * d);
    const stamp = new Int32Array(n), changed = new Int32Array(n), cpos = new Int32Array(n);
    const h2 = new Float64Array(d), a = new Float64Array(N.hidden), sc = new Float64Array(25), nb = new Int32Array(25), o = new Float64Array(64);
    const self = { side, n, H, out, loops: 0, done: false, work: 0, lastChanged: null, nChanged: 0 };

    self.step = function () {
      if (self.done) return 0;
      if (Hn.length < nActive * d) Hn = new Float64Array(Math.max(nActive, 2 * Hn.length / d) * d);
      let nc = 0;
      for (let u = 0; u < nActive; u++) {
        const i = active[u], r = (i / side) | 0, c = i % side;
        let nn = 0;
        for (let dr = -2; dr <= 2; dr++) { const rr = r + dr; if (rr < 0 || rr >= side) continue;
          for (let dc = -2; dc <= 2; dc++) { const cc = c + dc; if (cc >= 0 && cc < side) nb[nn++] = rr * side + cc; } }
        for (let k = 0; k < d; k++) h2[k] = H[i * d + k];
        for (let t = 0; t < nh; t++) {
          const h = N.heads[t], nq = h.nq, nv = h.nv, Qt = Q[t], Kt = K[t], Vt = V[t];
          let mx = -Infinity;
          for (let k = 0; k < nn; k++) {
            const j = nb[k];
            let x = 0; for (let e = 0; e < nq; e++) x += Qt[i * nq + e] * Kt[j * nq + e];
            x /= h.scale; sc[k] = x; if (x > mx) mx = x;
          }
          let sum = 0;
          for (let k = 0; k < nn; k++) { const e = Math.exp(sc[k] - mx); sc[k] = e; sum += e; }
          o.fill(0, 0, nv);
          for (let k = 0; k < nn; k++) {
            if (sc[k] === 0) continue;
            const p = sc[k] / sum, j = nb[k];
            for (let e = 0; e < nv; e++) o[e] += p * Vt[j * nv + e];
          }
          const Wo = h.Wo; for (let q = 0; q < Wo.v.length; q++) h2[Wo.c[q]] += o[Wo.r[q]] * Wo.v[q];
        }
        a.fill(0); rowTimes(h2, 0, N.W1, a, 0);
        for (let x = 0; x < a.length; x++) a[x] = Math.max(a[x] + N.b1[x], 0);
        rowTimes(a, 0, N.W2, h2, 0);
        for (let k = 0; k < d; k++) h2[k] += N.b2[k];
        let diff = false;
        for (let k = 0; k < d; k++) { Hn[u * d + k] = h2[k]; if (h2[k] !== H[i * d + k]) diff = true; }
        if (diff) { cpos[nc] = u; changed[nc++] = i; }
      }
      self.work += nActive;
      for (let q = 0; q < nc; q++) { const i = changed[q], u = cpos[q]; for (let k = 0; k < d; k++) H[i * d + k] = Hn[u * d + k]; }
      for (let q = 0; q < nc; q++) { qkv(changed[q]); readCell(changed[q]); }
      self.loops++;
      self.lastChanged = changed.subarray(0, nc); self.nChanged = nc;
      if (nc === 0) { self.done = true; self.loops--; return 0; }   // this loop changed nothing: the state is fixed
      const mark = self.loops + 1; nActive = 0;
      for (let q = 0; q < nc; q++) {
        const i = changed[q], r = (i / side) | 0, c = i % side;
        for (let rr = Math.max(0, r - 2); rr <= Math.min(side - 1, r + 2); rr++)
          for (let cc = Math.max(0, c - 2); cc <= Math.min(side - 1, c + 2); cc++) { const j = rr * side + cc; if (stamp[j] !== mark) { stamp[j] = mark; active[nActive++] = j; } }
      }
      return nc;
    };
    return self;
  }

  const api = { rng, drawingSide, makeMaze, solveBySearch, loadNet, FastRun };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.DrawMaze = api;
})(typeof window !== "undefined" ? window : globalThis);
