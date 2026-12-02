// Nonogram solver — @maseiah990 — "Staged Restart Search"
// Exact line solver (automaton DP) + propagation + full probing settle
// (contradiction + intersection of both trials) + cell DFS with
// deterministic staged restarts: node and probe-trial budgets grow per
// stage and the branching heuristic rotates per stage. Small puzzles
// finish cheap, big ones climb the ladder. No wall clock, no randomness.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNK = 0;
const FIL = 1;
const EMP = 2;

// ---- variant A: stage budgets grow x8, probing settle at every stage ----
const STAGE_NODES = [300, 2400, 19200];
const STAGE_TRIALS = [4000, 32000, 256000];
const PROBE_ALL = true;
// Token budgets for big grids the scout cannot move (fail fast).
const TOKEN_NODES = [50, 200, 800, 3200];
const TOKEN_TRIALS = [500, 2000, 8000, 32000];

// placement-count cap (counts above this are "many")
const CAP = 1000000;

// ---------- automaton ----------
// States: B_j (j blocks placed, between blocks) indexed 0..k;
// I_{j,c} (inside block j, c cells placed, 1..b_j) indexed after.
const transF = new Int16Array(512);
const transE = new Int16Array(512);

// Builds transition tables for a clue. Returns { S, acceptB, acceptI }.
function buildAutomaton(clue: number[]): { S: number; acceptB: number; acceptI: number } {
  const k = clue.length === 1 && clue[0] === 0 ? 0 : clue.length;
  const blocks = clue;
  let s = k + 1;
  const iOff = new Int16Array(k);
  for (let j = 0; j < k; j++) {
    iOff[j] = s;
    s += blocks[j];
  }
  const S = s;
  for (let st = 0; st < S; st++) {
    transF[st] = -1;
    transE[st] = -1;
  }
  for (let j = 0; j <= k; j++) {
    transE[j] = j; // B_j --empty--> B_j
    if (j < k) transF[j] = iOff[j]; // B_j --fill--> I_{j,1}
  }
  for (let j = 0; j < k; j++) {
    for (let c = 1; c <= blocks[j]; c++) {
      const st = iOff[j] + c - 1;
      if (c < blocks[j]) transF[st] = st + 1;
      else transE[st] = j + 1; // block done --empty--> B_{j+1}
    }
  }
  return { S, acceptB: k, acceptI: k > 0 ? iOff[k - 1] + blocks[k - 1] - 1 : -1 };
}

// ---------- line solver ----------
const SCRATCH = 20000;
const fwdBuf = new Uint8Array(SCRATCH);
const bwdBuf = new Uint8Array(SCRATCH);

// Returns null on contradiction, else forced array (0 unknown, 1 FIL, 2 EMP).
function solveLine(line: Int8Array, clue: number[], out: Int8Array): Int8Array | null {
  const n = line.length;
  const k = clue.length === 1 && clue[0] === 0 ? 0 : clue.length;
  if (k === 0) {
    for (let i = 0; i < n; i++) {
      if (line[i] === FIL) return null;
      out[i] = EMP;
    }
    return out;
  }
  const { S, acceptB, acceptI } = buildAutomaton(clue);
  const stride = S;
  fwdBuf.fill(0, 0, (n + 1) * stride);
  fwdBuf[0] = 1; // B_0 at position 0
  for (let p = 0; p < n; p++) {
    const base = p * stride;
    const nbase = (p + 1) * stride;
    const v = line[p];
    const canF = v !== EMP;
    const canE = v !== FIL;
    for (let st = 0; st < S; st++) {
      if (!fwdBuf[base + st]) continue;
      if (canE) {
        const t = transE[st];
        if (t >= 0) fwdBuf[nbase + t] = 1;
      }
      if (canF) {
        const t = transF[st];
        if (t >= 0) fwdBuf[nbase + t] = 1;
      }
    }
  }
  let anyAccept = false;
  if (fwdBuf[n * stride + acceptB]) anyAccept = true;
  if (acceptI >= 0 && fwdBuf[n * stride + acceptI]) anyAccept = true;
  if (!anyAccept) return null;
  bwdBuf.fill(0, 0, (n + 1) * stride);
  bwdBuf[n * stride + acceptB] = 1;
  if (acceptI >= 0) bwdBuf[n * stride + acceptI] = 1;
  for (let p = n - 1; p >= 0; p--) {
    const base = p * stride;
    const nbase = (p + 1) * stride;
    const v = line[p];
    const canF = v !== EMP;
    const canE = v !== FIL;
    for (let st = 0; st < S; st++) {
      let ok = false;
      if (canE) {
        const t = transE[st];
        if (t >= 0 && bwdBuf[nbase + t]) ok = true;
      }
      if (!ok && canF) {
        const t = transF[st];
        if (t >= 0 && bwdBuf[nbase + t]) ok = true;
      }
      bwdBuf[base + st] = ok ? 1 : 0;
    }
  }
  for (let p = 0; p < n; p++) {
    const v = line[p];
    const canF = v !== EMP;
    const canE = v !== FIL;
    let fillOk = false;
    let empOk = false;
    const base = p * stride;
    const nbase = (p + 1) * stride;
    for (let st = 0; st < S; st++) {
      if (!fwdBuf[base + st]) continue;
      if (canE) {
        const t = transE[st];
        if (t >= 0 && bwdBuf[nbase + t]) empOk = true;
      }
      if (canF) {
        const t = transF[st];
        if (t >= 0 && bwdBuf[nbase + t]) fillOk = true;
      }
      if (fillOk && empOk) break;
    }
    if (!fillOk && !empOk) return null;
    if (fillOk && !empOk) out[p] = FIL;
    else if (empOk && !fillOk) out[p] = EMP;
    else out[p] = UNK;
  }
  return out;
}

// ---------- placement counting (branching heuristic, mode 3 only) ----------
const fwdC = new Float64Array(SCRATCH);
const bwdC = new Float64Array(SCRATCH);
const fillCnt = new Float64Array(128);
const empCnt = new Float64Array(128);

function countTotal(line: Int8Array, clue: number[]): number {
  const n = line.length;
  const k = clue.length === 1 && clue[0] === 0 ? 0 : clue.length;
  if (k === 0) {
    for (let i = 0; i < n; i++) if (line[i] === FIL) return 0;
    return 1;
  }
  const { S, acceptB, acceptI } = buildAutomaton(clue);
  const stride = S;
  fwdC.fill(0, 0, (n + 1) * stride);
  fwdC[0] = 1;
  for (let p = 0; p < n; p++) {
    const base = p * stride;
    const nbase = (p + 1) * stride;
    const v = line[p];
    const canF = v !== EMP;
    const canE = v !== FIL;
    for (let st = 0; st < S; st++) {
      const w = fwdC[base + st];
      if (w === 0) continue;
      if (canE) {
        const t = transE[st];
        if (t >= 0) fwdC[nbase + t] = Math.min(CAP, fwdC[nbase + t] + w);
      }
      if (canF) {
        const t = transF[st];
        if (t >= 0) fwdC[nbase + t] = Math.min(CAP, fwdC[nbase + t] + w);
      }
    }
  }
  let total = fwdC[n * stride + acceptB];
  if (acceptI >= 0) total = Math.min(CAP, total + fwdC[n * stride + acceptI]);
  return total;
}

function cellSplits(line: Int8Array, clue: number[]): { fill: Float64Array; emp: Float64Array } {
  const n = line.length;
  const k = clue.length === 1 && clue[0] === 0 ? 0 : clue.length;
  fillCnt.fill(0, 0, n);
  empCnt.fill(0, 0, n);
  if (k === 0) return { fill: fillCnt, emp: empCnt };
  const { S, acceptB, acceptI } = buildAutomaton(clue);
  const stride = S;
  fwdC.fill(0, 0, (n + 1) * stride);
  fwdC[0] = 1;
  for (let p = 0; p < n; p++) {
    const base = p * stride;
    const nbase = (p + 1) * stride;
    const v = line[p];
    const canF = v !== EMP;
    const canE = v !== FIL;
    for (let st = 0; st < S; st++) {
      const w = fwdC[base + st];
      if (w === 0) continue;
      if (canE) {
        const t = transE[st];
        if (t >= 0) fwdC[nbase + t] = Math.min(CAP, fwdC[nbase + t] + w);
      }
      if (canF) {
        const t = transF[st];
        if (t >= 0) fwdC[nbase + t] = Math.min(CAP, fwdC[nbase + t] + w);
      }
    }
  }
  bwdC.fill(0, 0, (n + 1) * stride);
  bwdC[n * stride + acceptB] = 1;
  if (acceptI >= 0) bwdC[n * stride + acceptI] = 1;
  for (let p = n - 1; p >= 0; p--) {
    const base = p * stride;
    const nbase = (p + 1) * stride;
    const v = line[p];
    const canF = v !== EMP;
    const canE = v !== FIL;
    for (let st = 0; st < S; st++) {
      let w = 0;
      if (canE) {
        const t = transE[st];
        if (t >= 0) w += bwdC[nbase + t];
      }
      if (canF) {
        const t = transF[st];
        if (t >= 0) w += bwdC[nbase + t];
      }
      bwdC[base + st] = Math.min(CAP, w);
    }
  }
  for (let p = 0; p < n; p++) {
    const v = line[p];
    const canF = v !== EMP;
    const canE = v !== FIL;
    const base = p * stride;
    const nbase = (p + 1) * stride;
    let f = 0;
    let e = 0;
    for (let st = 0; st < S; st++) {
      const w = fwdC[base + st];
      if (w === 0) continue;
      if (canE) {
        const t = transE[st];
        if (t >= 0) e = Math.min(CAP, e + w * bwdC[nbase + t]);
      }
      if (canF) {
        const t = transF[st];
        if (t >= 0) f = Math.min(CAP, f + w * bwdC[nbase + t]);
      }
    }
    fillCnt[p] = f;
    empCnt[p] = e;
  }
  return { fill: fillCnt, emp: empCnt };
}

// ---------- puzzle ----------
const rowBuf = new Int8Array(128);
const colBuf = new Int8Array(128);
const forcedBuf = new Int8Array(128);

function propagate(
  grid: Int8Array,
  W: number,
  H: number,
  rowClues: number[][],
  colClues: number[][],
  startR = -1,
  startC = -1,
  changedList: number[] | null = null,
  initDirtyR: Uint8Array | null = null,
  initDirtyC: Uint8Array | null = null,
): boolean {
  const dirtyR = new Uint8Array(H);
  const dirtyC = new Uint8Array(W);
  if (initDirtyR !== null) {
    dirtyR.set(initDirtyR);
    if (initDirtyC !== null) dirtyC.set(initDirtyC);
  } else if (startR >= 0) {
    dirtyR[startR] = 1;
    dirtyC[startC] = 1;
  } else {
    for (let r = 0; r < H; r++) dirtyR[r] = 1;
    for (let c = 0; c < W; c++) dirtyC[c] = 1;
  }
  for (;;) {
    let anyChange = false;
    for (let r = 0; r < H; r++) {
      if (!dirtyR[r]) continue;
      dirtyR[r] = 0;
      for (let c = 0; c < W; c++) rowBuf[c] = grid[r * W + c];
      const forced = solveLine(rowBuf.subarray(0, W), rowClues[r], forcedBuf);
      if (forced === null) return false;
      for (let c = 0; c < W; c++) {
        if (forced[c] !== UNK && grid[r * W + c] === UNK) {
          grid[r * W + c] = forced[c];
          if (changedList !== null) changedList.push(r * W + c);
          dirtyC[c] = 1;
          anyChange = true;
        }
      }
    }
    for (let c = 0; c < W; c++) {
      if (!dirtyC[c]) continue;
      dirtyC[c] = 0;
      for (let r = 0; r < H; r++) colBuf[r] = grid[r * W + c];
      const forced = solveLine(colBuf.subarray(0, H), colClues[c], forcedBuf);
      if (forced === null) return false;
      for (let r = 0; r < H; r++) {
        if (forced[r] !== UNK && grid[r * W + c] === UNK) {
          grid[r * W + c] = forced[r];
          if (changedList !== null) changedList.push(r * W + c);
          dirtyR[r] = 1;
          anyChange = true;
        }
      }
    }
    if (!anyChange) return true;
  }
}

function isSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) return false;
  return true;
}

function countKnown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] !== UNK) n++;
  return n;
}

// Full probing settle: grid must already be line-propagated on entry.
// For each unknown cell, try both values (propagated trials): a
// contradiction fixes the other value; otherwise cells that agree in
// both trials are fixed. Repeats to a fixed point, bounded by the
// trial budget in ctx. Returns false on contradiction.
const probeSeen = new Int32Array(10000);
let probeStamp = 0;
type Ctx = {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  nodes: number;
  nodeBudget: number;
  trials: number;
  trialBudget: number;
  aborted: boolean;
  stage: number;
  probe: boolean;
};

function probeFull(grid: Int8Array, ctx: Ctx): boolean {
  const { W, H, rowClues, colClues } = ctx;
  const changedA: number[] = [];
  const changedB: number[] = [];
  for (;;) {
    let progressed = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNK) continue;
      if (ctx.trials >= ctx.trialBudget) return true;
      const pr = Math.floor(i / W);
      const pc = i % W;
      const a = grid.slice();
      a[i] = FIL;
      ctx.trials++;
      changedA.length = 0;
      if (!propagate(a, W, H, rowClues, colClues, pr, pc, changedA)) {
        grid[i] = EMP;
        if (!propagate(grid, W, H, rowClues, colClues, pr, pc)) return false;
        progressed = true;
        continue;
      }
      const b = grid.slice();
      b[i] = EMP;
      ctx.trials++;
      changedB.length = 0;
      if (!propagate(b, W, H, rowClues, colClues, pr, pc, changedB)) {
        grid[i] = FIL;
        if (!propagate(grid, W, H, rowClues, colClues, pr, pc)) return false;
        progressed = true;
        continue;
      }
      // intersection, only over cells either trial changed (dedup by stamp)
      let any = false;
      probeStamp++;
      for (const j of changedA) probeSeen[j] = probeStamp;
      for (const j of changedB) probeSeen[j] = probeStamp;
      const fixedR = new Uint8Array(H);
      const fixedC = new Uint8Array(W);
      for (const j of changedA) {
        if (probeSeen[j] !== probeStamp) continue;
        probeSeen[j] = 0;
        if (grid[j] === UNK && a[j] !== UNK && a[j] === b[j]) {
          grid[j] = a[j];
          fixedR[Math.floor(j / W)] = 1;
          fixedC[j % W] = 1;
          any = true;
        }
      }
      for (const j of changedB) {
        if (probeSeen[j] !== probeStamp) continue;
        probeSeen[j] = 0;
        if (grid[j] === UNK && a[j] !== UNK && a[j] === b[j]) {
          grid[j] = a[j];
          fixedR[Math.floor(j / W)] = 1;
          fixedC[j % W] = 1;
          any = true;
        }
      }
      if (any) {
        if (!propagate(grid, W, H, rowClues, colClues, -1, -1, null, fixedR, fixedC)) return false;
        progressed = true;
      }
    }
    if (isSolved(grid)) return true;
    if (!progressed) return true;
  }
}

// Branching cell, rotated per stage (deterministic).
// Modes 0-2: first/last unknown cell of the line with fewest unknowns.
// Mode 3: placement-guided (min-count line, most balanced split cell).
function pickCell(grid: Int8Array, ctx: Ctx): { cell: number; first: number } {
  const { W, H, rowClues, colClues, stage } = ctx;
  const mode = stage % 4;
  if (mode === 3) {
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIdx = -1;
    for (let r = 0; r < H; r++) {
      let hasUnk = false;
      for (let c = 0; c < W; c++) {
        rowBuf[c] = grid[r * W + c];
        if (grid[r * W + c] === UNK) hasUnk = true;
      }
      if (!hasUnk) continue;
      const tot = countTotal(rowBuf.subarray(0, W), rowClues[r]);
      if (tot >= 2 && tot < bestCount) {
        bestCount = tot;
        bestIsRow = true;
        bestIdx = r;
        if (tot === 2) break;
      }
    }
    if (bestCount !== 2) {
      for (let c = 0; c < W; c++) {
        let hasUnk = false;
        for (let r = 0; r < H; r++) {
          colBuf[r] = grid[r * W + c];
          if (grid[r * W + c] === UNK) hasUnk = true;
        }
        if (!hasUnk) continue;
        const tot = countTotal(colBuf.subarray(0, H), colClues[c]);
        if (tot >= 2 && tot < bestCount) {
          bestCount = tot;
          bestIsRow = false;
          bestIdx = c;
          if (tot === 2) break;
        }
      }
    }
    if (bestIdx >= 0) {
      const n = bestIsRow ? W : H;
      const line = new Int8Array(n);
      for (let i = 0; i < n; i++) line[i] = bestIsRow ? grid[bestIdx * W + i] : grid[i * W + bestIdx];
      const { fill, emp } = cellSplits(line, bestIsRow ? rowClues[bestIdx] : colClues[bestIdx]);
      let cell = -1;
      let first = FIL;
      let bestDiff = Infinity;
      for (let i = 0; i < n; i++) {
        if (line[i] !== UNK) continue;
        const f = fill[i];
        const e = emp[i];
        if (f === 0 || e === 0) continue;
        const diff = Math.abs(f - e);
        if (diff < bestDiff) {
          bestDiff = diff;
          cell = bestIsRow ? bestIdx * W + i : i * W + bestIdx;
          first = f >= e ? FIL : EMP;
        }
      }
      if (cell >= 0) return { cell, first };
    }
  }
  // fewest-unknowns line, rows then cols (mode 1: cols then rows)
  const scanRowsFirst = mode !== 1;
  let best = -1;
  let bestCount = Infinity;
  const scanLines = (rowsFirst: boolean): void => {
    const scan = (isRow: boolean): void => {
      const outer = isRow ? H : W;
      const inner = isRow ? W : H;
      for (let o = 0; o < outer; o++) {
        let n = 0;
        let first = -1;
        let last = -1;
        for (let q = 0; q < inner; q++) {
          const v = isRow ? grid[o * W + q] : grid[q * W + o];
          if (v === UNK) {
            n++;
            if (first < 0) first = isRow ? o * W + q : q * W + o;
            last = isRow ? o * W + q : q * W + o;
          }
        }
        if (n > 0 && n < bestCount) {
          bestCount = n;
          best = mode === 2 ? last : first;
        }
      }
    };
    if (rowsFirst) {
      scan(true);
      scan(false);
    } else {
      scan(false);
      scan(true);
    }
  };
  scanLines(scanRowsFirst);
  if (best < 0) return { cell: -1, first: FIL };
  return { cell: best, first: mode === 1 ? EMP : FIL };
}

function dfs(grid: Int8Array, ctx: Ctx, sr: number, sc: number): Int8Array | null {
  if (ctx.aborted) return null;
  ctx.nodes++;
  if (ctx.nodes > ctx.nodeBudget) {
    ctx.aborted = true;
    return null;
  }
  if (!propagate(grid, ctx.W, ctx.H, ctx.rowClues, ctx.colClues, sr, sc)) return null;
  if (ctx.probe && !probeFull(grid, ctx)) return null;
  if (isSolved(grid)) return grid;
  const { cell, first } = pickCell(grid, ctx);
  if (cell < 0) return grid;
  const second = first === FIL ? EMP : FIL;
  for (const v of [first, second]) {
    const next = grid.slice();
    next[cell] = v;
    const res = dfs(next, ctx, Math.floor(cell / ctx.W), cell % ctx.W);
    if (res !== null) return res;
    if (ctx.aborted) return null;
  }
  return null;
}

function solvePuzzle(
  W: number,
  H: number,
  rowClues: number[][],
  colClues: number[][],
): { grid: Int8Array; solved: boolean; nodes: number; trials: number } {
  const root = new Int8Array(W * H);
  let totalNodes = 0;
  let totalTrials = 0;
  if (!propagate(root, W, H, rowClues, colClues)) {
    return { grid: root, solved: false, nodes: 0, trials: 0 };
  }
  if (isSolved(root)) return { grid: root, solved: true, nodes: 0, trials: 0 };
  // Scout probe at the root (cheap, capped): how much does probing fix?
  // Practice set: solvable grids fix >=2% here, the 60-70 tier <=0.3%.
  // A big grid the scout cannot move gets token budgets only, so the
  // 60s wall is spent on puzzles that can actually solve.
  const cells = W * H;
  const scoutCtx: Ctx = {
    W,
    H,
    rowClues,
    colClues,
    nodes: 0,
    nodeBudget: 0,
    trials: 0,
    trialBudget: 3000,
    aborted: false,
    stage: 0,
    probe: true,
  };
  probeFull(root, scoutCtx);
  totalTrials += scoutCtx.trials;
  if (isSolved(root)) return { grid: root, solved: true, nodes: 0, trials: totalTrials };
  const knownFrac = countKnown(root) / cells;
  const token = cells > 2600 && knownFrac < 0.01;
  // Size-scaled trial budgets: the 60-70 tier is a lottery ticket (the
  // reference search fails it at 2M work), so big grids fail fast and
  // protect the 60s wall for the puzzles that do solve. Medium grids
  // keep enough trials (i005 needs ~15k in its solving stage).
  const trialMul = cells <= 900 ? 1 : cells <= 2600 ? 0.5 : 0.05;
  const nodeMul = cells <= 2600 ? 1 : 0.5;
  const stageNodes = token
    ? TOKEN_NODES.slice(0, STAGE_NODES.length)
    : STAGE_NODES.map((n) => Math.floor(n * nodeMul));
  const stageTrials = token
    ? TOKEN_TRIALS.slice(0, STAGE_NODES.length)
    : STAGE_TRIALS.map((t) => Math.floor(t * trialMul));
  for (let stage = 0; stage < stageNodes.length; stage++) {
    const ctx: Ctx = {
      W,
      H,
      rowClues,
      colClues,
      nodes: 0,
      nodeBudget: stageNodes[stage],
      trials: 0,
      trialBudget: stageTrials[stage],
      aborted: false,
      stage,
      probe: PROBE_ALL || stage === stageNodes.length - 1,
    };
    const start = root.slice();
    const res = dfs(start, ctx, -1, -1);
    totalNodes += ctx.nodes;
    totalTrials += ctx.trials;
    if (res !== null) return { grid: res, solved: true, nodes: totalNodes, trials: totalTrials };
    if (!ctx.aborted && ctx.trials < ctx.trialBudget) break; // search exhausted (should not happen)
  }
  return { grid: root, solved: false, nodes: totalNodes, trials: totalTrials };
}

// ---------- main ----------
function parsePuzzle(text: string): { W: number; H: number; rowClues: number[][]; colClues: number[][] } {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  let idx = 1;
  for (let r = 0; r < H; r++) {
    const t = (lines[idx++] ?? '0').trim();
    rowClues.push(t === '0' || t === '' ? [0] : t.split(/\s+/).map(Number));
  }
  for (let c = 0; c < W; c++) {
    const t = (lines[idx++] ?? '0').trim();
    colClues.push(t === '0' || t === '' ? [0] : t.split(/\s+/).map(Number));
  }
  return { W, H, rowClues, colClues };
}

for (const id of readdirSync(IN_DIR).sort()) {
  const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
  const { W, H, rowClues, colClues } = parsePuzzle(text);
  const { grid } = solvePuzzle(W, H, rowClues, colClues);
  const rows: string[] = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += grid[r * W + c] === FIL ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
}
