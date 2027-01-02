#!/usr/bin/env python3
"""
same_game_server_3.py (Version 3 — Member 3 Backtracking + Clear Benchmark)

Member 3 Contribution (Algorithm + Graph):
  - Canonical Color-Symmetry & Duplicate-State Key (canonical_key)
  - Pruned Backtracking for Max-Score Optimization (backtracking)
  - Pruned Backtracking for Clear-Board Decision (clear_search with singleton & dead-state cuts)
  - Seed-linked Backtracking State-Space Tree generator (/api/tree: bf-clear, bt-clear, bf-score, bt-score)
  - Brute Force vs Backtracking Decision Benchmark endpoint (/api/clear-bench)

Usage:
  python same_game_server_3.py
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sys
import time
from collections import deque
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

MASK32 = 0xFFFFFFFF
TILE_NAMES = ["R", "T", "M", "C", "P"]
MAX_BODY_BYTES = 1_048_576
MAX_ROWS = 20
MAX_COLS = 25

DEFAULT_NODE_CAP_SMALL = 150_000
DEFAULT_NODE_CAP_LARGE = 30_000
DEFAULT_BENCH_REPEATS = 3
MAX_BENCH_REPEATS = 10

LOCAL_ORIGIN_RE = re.compile(r"^http://(127\.0\.0\.1|localhost|\[::1\])(:\d{1,5})?$")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENTRY_HTML_CANDIDATES = ("same_game_daa_studio.html", "index.html")
ONLINE_HTML_NAME = "online_1.html"
ALLOWED_STATIC_FILES = frozenset(ENTRY_HTML_CANDIDATES + ("online.html", "online_1.html"))

Board = List[List[int]]
CanonicalKey = Tuple[Tuple[int, ...], ...]


def mulberry32(seed: int) -> Callable[[], float]:
    """Deterministic 32-bit PRNG matching the Offline JS engine bit-for-bit."""
    state = [int(seed) & MASK32]

    def next_rand() -> float:
        a = (state[0] + 0x6D2B79F5) & MASK32
        state[0] = a
        t = (((a ^ (a >> 15)) & MASK32) * ((1 | a) & MASK32)) & MASK32
        t2 = (((t ^ (t >> 7)) & MASK32) * ((61 | t) & MASK32)) & MASK32
        t = ((t + t2) ^ t) & MASK32
        return ((t ^ (t >> 14)) & MASK32) / 4294967296.0

    return next_rand


class SameGameEngine:
    """Core Same Game board operations: BFS, 2-phase collapse & canonical symmetry key."""

    @staticmethod
    def generate(rows: int, cols: int, colors: int, seed: int = 42) -> Board:
        rng = mulberry32(seed)
        return [[int(rng() * colors) for _ in range(cols)] for _ in range(rows)]

    @staticmethod
    def clone(board: Board) -> Board:
        return [row[:] for row in board]

    @staticmethod
    def score(size: int, penalty: int = 2) -> int:
        return (size - penalty) * (size - penalty) if size > penalty else 0

    @staticmethod
    def count_tiles(board: Board) -> int:
        return sum(1 for row in board for val in row if val != -1)

    @staticmethod
    def canonical_key(board: Board) -> CanonicalKey:
        """
        Compact canonical state key for exact symmetry breaking & duplicate-state pruning:
          1. Skips trailing empty columns and empty cells above gravity-packed columns.
          2. Relabels colors in first-appearance order (0, 1, 2, ...) so color-swapped
             isomorphic boards map to the exact same key.
        """
        rows = len(board)
        cols = len(board[0]) if rows else 0
        mapping: Dict[int, int] = {}
        next_id = 0
        active_cols: List[Tuple[int, ...]] = []
        for c in range(cols):
            if rows and board[rows - 1][c] == -1:
                break
            col_vals: List[int] = []
            for r in range(rows - 1, -1, -1):
                v = board[r][c]
                if v == -1:
                    break
                cid = mapping.get(v)
                if cid is None:
                    cid = next_id
                    mapping[v] = cid
                    next_id += 1
                col_vals.append(cid)
            active_cols.append(tuple(col_vals))
        return tuple(active_cols)

    @staticmethod
    def analyze_state(board: Board, penalty: int = 2) -> Tuple[List[Dict[str, Any]], Dict[int, int]]:
        rows = len(board)
        cols = len(board[0]) if rows else 0
        visited = bytearray(rows * cols)
        groups: List[Dict[str, Any]] = []
        counts: Dict[int, int] = {}
        for c in range(cols):
            if rows and board[rows - 1][c] == -1:
                break
            for r in range(rows - 1, -1, -1):
                color = board[r][c]
                if color == -1:
                    break
                counts[color] = counts.get(color, 0) + 1
                idx = r * cols + c
                if visited[idx]:
                    continue
                visited[idx] = 1
                q: deque[Tuple[int, int]] = deque([(r, c)])
                cells: List[List[int]] = []
                while q:
                    cr, cc = q.popleft()
                    cells.append([cr, cc])
                    for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                        if 0 <= nr < rows and 0 <= nc < cols:
                            nidx = nr * cols + nc
                            if not visited[nidx] and board[nr][nc] == color:
                                visited[nidx] = 1
                                q.append((nr, nc))
                if len(cells) >= 2:
                    groups.append({
                        "color": color, "cells": cells, "size": len(cells),
                        "gain": SameGameEngine.score(len(cells), penalty), "anchor": cells[0],
                    })
        return groups, counts

    @staticmethod
    def get_group_at(board: Board, start_r: int, start_c: int) -> List[List[int]]:
        rows = len(board)
        cols = len(board[0]) if rows else 0
        if not (0 <= start_r < rows and 0 <= start_c < cols):
            return []
        color = board[start_r][start_c]
        if color == -1:
            return []
        visited = bytearray(rows * cols)
        visited[start_r * cols + start_c] = 1
        q: deque[Tuple[int, int]] = deque([(start_r, start_c)])
        cells: List[List[int]] = []
        while q:
            r, c = q.popleft()
            cells.append([r, c])
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < rows and 0 <= nc < cols:
                    idx = nr * cols + nc
                    if not visited[idx] and board[nr][nc] == color:
                        visited[idx] = 1
                        q.append((nr, nc))
        return cells

    @staticmethod
    def collapse(board: Board, cells: List[List[int]]) -> Board:
        next_b = SameGameEngine.clone(board)
        rows = len(next_b)
        cols = len(next_b[0]) if rows else 0
        if not cells or rows == 0 or cols == 0:
            return next_b
        for r, c in cells:
            next_b[r][c] = -1
        for c in range(cols):
            write = rows - 1
            for r in range(rows - 1, -1, -1):
                if next_b[r][c] != -1:
                    next_b[write][c] = next_b[r][c]
                    if write != r:
                        next_b[r][c] = -1
                    write -= 1
        non_empty_cols = [c for c in range(cols) if next_b[rows - 1][c] != -1]
        if len(non_empty_cols) < cols:
            out = [[-1] * cols for _ in range(rows)]
            for dst_c, src_c in enumerate(non_empty_cols):
                for r in range(rows):
                    out[r][dst_c] = next_b[r][src_c]
            return out
        return next_b

    @staticmethod
    def board_summary(board: Board, penalty: int = 2) -> Dict[str, Any]:
        groups, counts = SameGameEngine.analyze_state(board, penalty)
        valid_keys = [f"{r},{c}" for g in groups for r, c in g["cells"]]
        return {
            "board": board, "rows": len(board), "cols": len(board[0]) if board else 0,
            "groups": groups, "valid_keys": valid_keys,
            "remaining_tiles": sum(counts.values()),
            "has_singleton": 1 in counts.values(),
            "game_over": len(groups) == 0,
        }


class Solvers:
    """Member 3: Brute Force (baseline) + Pruned Backtracking (Levitin §12.1)."""

    @staticmethod
    def brute_force(board: Board, penalty: int = 2, cap: int = DEFAULT_NODE_CAP_SMALL) -> Dict[str, Any]:
        t0 = time.perf_counter()
        nodes = 0
        capped = False
        best = -1
        best_moves: List[Dict[str, Any]] = []

        def dfs(b: Board, sc: int, mv: List[Dict[str, Any]]) -> None:
            nonlocal nodes, capped, best, best_moves
            if nodes >= cap:
                capped = True
                return
            nodes += 1
            groups, _ = SameGameEngine.analyze_state(b, penalty)
            if not groups:
                if sc > best:
                    best = sc
                    best_moves = mv.copy()
                return
            for g in groups:
                if capped:
                    return
                mv.append(g)
                dfs(SameGameEngine.collapse(b, g["cells"]), sc + g["gain"], mv)
                mv.pop()

        dfs(SameGameEngine.clone(board), 0, [])
        return {
            "id": "bf", "name": "Brute Force (Exhaustive)", "score": max(0, best), "moves": best_moves,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "nodes": nodes, "pruned": 0, "cap": cap, "status": "CAPPED" if capped else "EXACT",
        }

    @staticmethod
    def backtracking(board: Board, penalty: int = 2, cap: int = DEFAULT_NODE_CAP_SMALL) -> Dict[str, Any]:
        """Pure Backtracking with Canonical Color-Symmetry & Duplicate-State Pruning (zero upper bounds)."""
        t0 = time.perf_counter()
        nodes = pruned = 0
        capped = False
        best = -1
        best_moves: List[Dict[str, Any]] = []
        seen: Dict[CanonicalKey, int] = {}

        def dfs(b: Board, sc: int, mv: List[Dict[str, Any]]) -> None:
            nonlocal nodes, pruned, capped, best, best_moves
            if nodes >= cap:
                capped = True
                return
            nodes += 1
            key = SameGameEngine.canonical_key(b)
            prev = seen.get(key)
            if prev is not None and prev >= sc:
                pruned += 1
                return
            seen[key] = sc
            groups, _ = SameGameEngine.analyze_state(b, penalty)
            if not groups:
                if sc > best:
                    best = sc
                    best_moves = mv.copy()
                return
            for g in groups:
                if capped:
                    return
                mv.append(g)
                dfs(SameGameEngine.collapse(b, g["cells"]), sc + g["gain"], mv)
                mv.pop()

        dfs(SameGameEngine.clone(board), 0, [])
        return {
            "id": "bt", "name": "Backtracking (Pruned DFS)", "score": max(0, best), "moves": best_moves,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "nodes": nodes, "pruned": pruned, "cap": cap, "status": "CAPPED" if capped else "EXACT",
        }

    @staticmethod
    def clear_search(board: Board, prune: bool, cap: int = DEFAULT_NODE_CAP_SMALL) -> Dict[str, Any]:
        """Decision problem: can the board be cleared? prune=False is Brute Force, prune=True is Backtracking."""
        t0 = time.perf_counter()
        nodes = pruned = 0
        capped = False
        dead: Set[CanonicalKey] = set()

        def dfs(b: Board) -> bool:
            nonlocal nodes, pruned, capped
            if nodes >= cap:
                capped = True
                return False
            nodes += 1
            groups, counts = SameGameEngine.analyze_state(b, 2)
            if not counts:
                return True
            if prune and 1 in counts.values():
                pruned += 1
                return False
            key = SameGameEngine.canonical_key(b) if prune else ()
            if prune and key in dead:
                pruned += 1
                return False
            for g in groups:
                if capped:
                    return False
                if dfs(SameGameEngine.collapse(b, g["cells"])):
                    return True
            if prune:
                dead.add(key)
            return False

        found = dfs(SameGameEngine.clone(board))
        return {
            "found": found, "nodes": nodes, "pruned": pruned, "capped": capped,
            "ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    @staticmethod
    def build_snapshots(start_board: Board, moves: List[Dict[str, Any]], base_score: int = 0, base_moves: int = 0) -> List[Dict[str, Any]]:
        snaps = [{"board": SameGameEngine.clone(start_board), "score": base_score, "moves": base_moves}]
        cur_b, cur_s, cur_m = SameGameEngine.clone(start_board), base_score, base_moves
        for m in moves:
            cur_b = SameGameEngine.collapse(cur_b, m["cells"])
            cur_s += m["gain"]
            cur_m += 1
            snaps.append({"board": SameGameEngine.clone(cur_b), "score": cur_s, "moves": cur_m})
        return snaps


CLEAR_BENCHMARK_CONFIGS = [(3, 3), (3, 4), (3, 5), (4, 4), (4, 5), (5, 5)]


def run_clear_benchmark(repeats: int = DEFAULT_BENCH_REPEATS, node_cap: int = DEFAULT_NODE_CAP_SMALL, seed: int = 42, colors: int = 3) -> Dict[str, Any]:
    t_suite = time.perf_counter()
    rows_out: List[Dict[str, Any]] = []
    for r, c in CLEAR_BENCHMARK_CONFIGS:
        board = SameGameEngine.generate(r, c, colors, seed)
        bf_times, bt_times = [], []
        bf: Dict[str, Any] = {}
        bt: Dict[str, Any] = {}
        for _ in range(repeats):
            bf = Solvers.clear_search(board, prune=False, cap=node_cap)
            bt = Solvers.clear_search(board, prune=True, cap=node_cap)
            bf_times.append(bf["ms"])
            bt_times.append(bt["ms"])
        both_exact = (not bf["capped"]) and (not bt["capped"]) and (bf["found"] == bt["found"])
        red = round((bf["nodes"] - bt["nodes"]) / bf["nodes"] * 100.0, 1) if (both_exact and bf["nodes"] > 0) else None
        rows_out.append({
            "board": f"{r}×{c}", "n": r * c, "seed": seed,
            "clearable": "Yes" if bt["found"] else ("Unknown" if bt["capped"] else "No"),
            "bfNodes": bf["nodes"], "btNodes": bt["nodes"], "btPruned": bt["pruned"],
            "bfMs": round(sum(bf_times) / repeats, 3), "btMs": round(sum(bt_times) / repeats, 3),
            "reduction": f"{red:.1f}%" if red is not None else "N/A",
            "match": "✓ EXACT" if both_exact else "CAPPED",
        })
    return {
        "rows": rows_out, "seed": seed, "repeats": repeats, "node_cap": node_cap,
        "total_ms": round((time.perf_counter() - t_suite) * 1000.0, 2),
    }


def build_state_space_tree(mode: str, seed: int = 42, penalty: int = 2, limit: int = 64) -> Dict[str, Any]:
    """Seed-linked 3x4 state-space tree builder for Brute Force & Backtracking."""
    board = SameGameEngine.generate(3, 4, 3, seed)
    nodes: List[Dict[str, Any]] = []
    seen: Dict[CanonicalKey, int] = {}
    dead_states: Set[CanonicalKey] = set()
    best = -1
    solved = False

    def visit(b: Board, sc: int, parent: Optional[int], edge: str) -> bool:
        nonlocal best, solved
        if len(nodes) >= limit:
            return False
        groups, counts = SameGameEngine.analyze_state(b, penalty)
        remaining = sum(counts.values())
        node = {"id": len(nodes), "parent": parent, "edge": edge, "board": SameGameEngine.clone(b), "sc": sc, "state": "expand", "note": ""}
        nodes.append(node)

        if mode in ("bf-clear", "bt-clear"):
            if remaining == 0:
                solved = True
                node.update(state="best", note="Board cleared: solution found")
                return True
            if mode == "bt-clear":
                if 1 in counts.values():
                    node.update(state="pruned", note="Singleton color (count = 1): cannot be removed")
                    return False
                if SameGameEngine.canonical_key(b) in dead_states:
                    node.update(state="pruned", note="Canonical state already proven unsolvable")
                    return False
        elif mode == "bt-score":
            key = SameGameEngine.canonical_key(b)
            if seen.get(key, -1) >= sc:
                node.update(state="pruned", note="Same canonical state already reached with equal/higher score")
                return False
            seen[key] = sc

        if not groups:
            node["state"] = "dead"
            if mode.endswith("clear"):
                node["note"] = "Dead-end: tiles remain and no legal moves exist"
                if mode == "bt-clear":
                    dead_states.add(SameGameEngine.canonical_key(b))
            else:
                if sc > best:
                    best = sc
                    node["state"] = "best"
                node["note"] = f"Terminal leaf with score {sc}; best = {best}"
            return False

        for g in groups:
            if solved or len(nodes) >= limit:
                break
            r, c = g["cells"][0]
            if visit(SameGameEngine.collapse(b, g["cells"]), sc + g["gain"], node["id"], f"({r},{c})×{g['size']}"):
                return True
        if mode == "bt-clear" and not solved:
            dead_states.add(SameGameEngine.canonical_key(b))
        return False

    visit(board, 0, None, "")
    return {"nodes": nodes, "best": max(0, best), "solved": solved, "truncated": len(nodes) >= limit, "seed": seed}


def build_grid_graph_steps(board: Board, penalty: int = 2, include_rejected: bool = False) -> List[Dict[str, Any]]:
    rows = len(board)
    cols = len(board[0]) if rows else 0
    is_detailed = (rows * cols) <= 36
    steps: List[Dict[str, Any]] = []
    verts: List[str] = []
    edges: List[Dict[str, Any]] = []
    adj: Dict[str, List[Dict[str, Any]]] = {}
    visited: Set[str] = set()
    queue: deque[str] = deque()
    bfs_order: Dict[str, int] = {}
    comp_map: Dict[str, int] = {}
    components: List[Dict[str, Any]] = []

    def push_step(phase: int, phase_label: str, action: str, detail: str, active_verts: Optional[List[str]] = None,
                  active_edge: Optional[Dict[str, Any]] = None, probe_edge: Optional[Dict[str, Any]] = None,
                  active_adj_key: Optional[str] = None, active_adj_to: Optional[str] = None) -> None:
        steps.append({
            "phase": phase, "phaseLabel": phase_label, "action": action, "detail": detail,
            "verts": verts.copy(), "edges": [e.copy() for e in edges],
            "adj": {k: [n.copy() for n in nbrs] for k, nbrs in adj.items()},
            "activeVerts": active_verts or [], "activeEdge": active_edge, "probeEdge": probe_edge,
            "queue": list(queue), "visited": list(visited), "bfsOrder": bfs_order.copy(),
            "compMap": comp_map.copy(), "components": [{**c, "cells": c["cells"].copy()} for c in components],
            "activeAdjKey": active_adj_key, "activeAdjTo": active_adj_to,
        })

    push_step(0, "0. INIT", "EMPTY GRAPH", f"Starting with G = (∅, ∅) on the {rows}×{cols} board in Python.")
    for r in range(rows):
        for c in range(cols):
            color = board[r][c]
            if color == -1:
                continue
            k = f"{r},{c}"
            verts.append(k)
            adj[k] = []
            if is_detailed:
                push_step(1, "1. VERTICES (V)", "ADD VERTEX", f"Created ({r},{c}) [{TILE_NAMES[color]}]", active_verts=[k], active_adj_key=k)

    for r in range(rows):
        for c in range(cols):
            c1 = board[r][c]
            if c1 == -1:
                continue
            u = f"{r},{c}"
            for nr, nc in ((r, c + 1), (r + 1, c)):
                if nr >= rows or nc >= cols:
                    continue
                c2 = board[nr][nc]
                if c2 == -1:
                    continue
                v = f"{nr},{nc}"
                if c1 == c2:
                    edges.append({"u": u, "v": v, "color": c1, "r1": r, "c1": c, "r2": nr, "c2": nc})
                    adj[u].append({"to": v, "color": c1})
                    adj[v].append({"to": u, "color": c1})
                    if is_detailed:
                        push_step(2, "2. EDGES (E)", "ADD EDGE", f"Matched ({r},{c}) and ({nr},{nc}).", active_verts=[u, v], active_edge={"r1": r, "c1": c, "r2": nr, "c2": nc}, active_adj_key=u, active_adj_to=v)
                elif is_detailed and include_rejected:
                    push_step(2, "2. EDGES (E)", "SKIP PAIR", f"Skipped ({r},{c}) vs ({nr},{nc}).", active_verts=[u, v], probe_edge={"r1": r, "c1": c, "r2": nr, "c2": nc, "match": False})

    order_num = 0
    for r in range(rows):
        for c in range(cols):
            color = board[r][c]
            start = f"{r},{c}"
            if color == -1 or start in visited:
                continue
            comp_id = len(components) + 1
            comp_cells: List[str] = []
            visited.add(start)
            order_num += 1
            bfs_order[start] = order_num
            queue.append(start)
            while queue:
                cur = queue.popleft()
                comp_cells.append(cur)
                for entry in adj.get(cur, []):
                    to = entry["to"]
                    if to not in visited:
                        visited.add(to)
                        order_num += 1
                        bfs_order[to] = order_num
                        queue.append(to)
            gain = SameGameEngine.score(len(comp_cells), penalty)
            is_valid = len(comp_cells) >= 2
            for k in comp_cells:
                comp_map[k] = comp_id
            components.append({"id": comp_id, "color": color, "cells": comp_cells, "size": len(comp_cells), "gain": gain, "isValid": is_valid})
            push_step(3, "3. BFS GROUPS", f"C{comp_id} {'VALID' if is_valid else 'SINGLE'}", f"C{comp_id}: |g|={len(comp_cells)}.", active_verts=comp_cells)
    return steps


def _reject_non_finite(constant: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {constant}")


def _require_int(value: Any, name: str, minimum: Optional[int] = None, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'{name}' must be an integer.")
    if minimum is not None and value < minimum:
        raise ValueError(f"'{name}' must be >= {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"'{name}' must be <= {maximum}.")
    return value


def _validate_board(board: Any) -> Board:
    if not isinstance(board, list) or not board or len(board) > MAX_ROWS:
        raise ValueError("Invalid board height.")
    cleaned: Board = []
    width = len(board[0]) if isinstance(board[0], list) else 0
    for row in board:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("Board rows must have equal length.")
        cleaned.append([_require_int(v, "cell", -1, 4) for v in row])
    return cleaned


def dispatch_action(action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    py_ver = f"Python {sys.version.split()[0]}"
    if action == "health":
        return {"ok": True, "python_version": py_ver}
    if action == "generate":
        rows = _require_int(payload.get("rows", 5), "rows", 1, MAX_ROWS)
        cols = _require_int(payload.get("cols", 5), "cols", 1, MAX_COLS)
        colors = _require_int(payload.get("colors", 3), "colors", 2, 5)
        penalty = _require_int(payload.get("penalty", 2), "penalty", 1, 2)
        seed = _require_int(payload.get("seed", 42), "seed", -2**53, 2**53)
        board = SameGameEngine.generate(rows, cols, colors, seed)
        out = SameGameEngine.board_summary(board, penalty)
        out.update({"seed": seed, "colors": colors, "penalty": penalty, "score": 0, "moves": 0})
        return out
    if action == "state":
        return SameGameEngine.board_summary(_validate_board(payload.get("board")), _require_int(payload.get("penalty", 2), "penalty", 1, 2))
    if action == "move":
        board = _validate_board(payload.get("board"))
        r = _require_int(payload.get("r"), "r", 0, len(board) - 1)
        c = _require_int(payload.get("c"), "c", 0, len(board[0]) - 1)
        score = _require_int(payload.get("score", 0), "score", 0)
        moves = _require_int(payload.get("moves", 0), "moves", 0)
        penalty = _require_int(payload.get("penalty", 2), "penalty", 1, 2)
        group = SameGameEngine.get_group_at(board, r, c)
        if len(group) < 2:
            out = SameGameEngine.board_summary(board, penalty)
            out.update({"moved": False, "gain": 0, "group_size": len(group), "score": score, "moves": moves})
            return out
        gain = SameGameEngine.score(len(group), penalty)
        out = SameGameEngine.board_summary(SameGameEngine.collapse(board, group), penalty)
        out.update({"moved": True, "gain": gain, "group_size": len(group), "score": score + gain, "moves": moves + 1})
        return out
    if action == "solve":
        board = _validate_board(payload.get("board"))
        penalty = _require_int(payload.get("penalty", 2), "penalty", 1, 2)
        algo = payload.get("algo", "bt")
        base_score = _require_int(payload.get("score", 0), "score", 0)
        base_moves = _require_int(payload.get("moves", 0), "moves", 0)
        cap = DEFAULT_NODE_CAP_LARGE if SameGameEngine.count_tiles(board) > 36 else DEFAULT_NODE_CAP_SMALL
        res = Solvers.brute_force(board, penalty, cap) if algo == "bf" else Solvers.backtracking(board, penalty, cap)
        res["snapshots"] = Solvers.build_snapshots(board, res["moves"], base_score, base_moves)
        return res
    if action == "clear-bench":
        repeats = _require_int(payload.get("repeats", DEFAULT_BENCH_REPEATS), "repeats", 1, MAX_BENCH_REPEATS)
        seed = _require_int(payload.get("seed", 42), "seed", -2**53, 2**53)
        return run_clear_benchmark(repeats=repeats, seed=seed)
    if action == "tree":
        mode = str(payload.get("mode", "bt-clear"))
        if mode not in ("bf-clear", "bt-clear", "bf-score", "bt-score"):
            mode = "bt-clear"
        return build_state_space_tree(mode, int(payload.get("seed", 42)), _require_int(payload.get("penalty", 2), "penalty", 1, 2))
    if action == "graph-steps":
        board = _validate_board(payload.get("board"))
        penalty = _require_int(payload.get("penalty", 2), "penalty", 1, 2)
        inc = bool(payload.get("include_rejected", False))
        steps = build_grid_graph_steps(board, penalty, inc)
        return {"steps": steps, "total_steps": len(steps)}
    raise ValueError(f"Unknown action: {action}")


class SameGameHTTPHandler(SimpleHTTPRequestHandler):
    def _send_json(self, status: int, data: Dict[str, Any]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(HTTPStatus.OK, dispatch_action("health", {}))
            return
        if parsed.path == "/":
            self.path = f"/{ONLINE_HTML_NAME}"
        super().do_GET()

    def do_POST(self) -> None:
        action = urlparse(self.path).path[len("/api/"):].strip("/")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"), parse_constant=_reject_non_finite)
            self._send_json(HTTPStatus.OK, dispatch_action(action, payload))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main() -> None:
    p = argparse.ArgumentParser(description="Same Game — Python 3 Backtracking Server (v3)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), functools.partial(SameGameHTTPHandler, directory=BASE_DIR))
    print(f"SAME GAME // BACKTRACKING SERVER (v3) at http://{args.host}:{args.port}/online_1.html", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()