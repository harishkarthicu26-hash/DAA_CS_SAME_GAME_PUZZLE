#!/usr/bin/env python3
"""
same_game_server.py (Version 2 — Member 2 Brute Force + Brute Force Tree)

Member 2 Contribution (Algorithm + Graph):
  - Exhaustive Brute Force Search (Max Score optimization, 0 pruning)
  - Exhaustive Brute Force Clear-Board Search (Decision problem, 0 pruning)
  - Seed-linked Brute Force State-Space Tree generator (/api/tree: bf-clear, bf-score)
  - Step-by-step replay snapshot builder (/api/solve)

Usage:
  python same_game_server.py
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

DEFAULT_NODE_CAP_SMALL = 120_000
DEFAULT_NODE_CAP_LARGE = 30_000

LOCAL_ORIGIN_RE = re.compile(r"^http://(127\.0\.0\.1|localhost|\[::1\])(:\d{1,5})?$")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENTRY_HTML_CANDIDATES = ("same_game_daa_studio.html", "index.html")
ONLINE_HTML_NAME = "online.html"
ALLOWED_STATIC_FILES = frozenset(ENTRY_HTML_CANDIDATES + (ONLINE_HTML_NAME,))

Board = List[List[int]]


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
    """Core Same Game board operations: BFS connected-component detection & 2-phase collapse."""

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
                        "color": color,
                        "cells": cells,
                        "size": len(cells),
                        "gain": SameGameEngine.score(len(cells), penalty),
                        "anchor": cells[0],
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
    def get_valid_groups(board: Board, penalty: int = 2) -> List[Dict[str, Any]]:
        groups, _ = SameGameEngine.analyze_state(board, penalty)
        return groups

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
            "board": board,
            "rows": len(board),
            "cols": len(board[0]) if board else 0,
            "groups": groups,
            "valid_keys": valid_keys,
            "remaining_tiles": sum(counts.values()),
            "has_singleton": 1 in counts.values(),
            "game_over": len(groups) == 0,
        }


class Solvers:
    """Member 2: Exhaustive Brute Force Search (zero pruning baseline)."""

    @staticmethod
    def brute_force(board: Board, penalty: int = 2, cap: int = DEFAULT_NODE_CAP_SMALL) -> Dict[str, Any]:
        """Exhaustive DFS over every legal move sequence with zero pruning."""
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
            "id": "bf",
            "name": "Brute Force (no pruning)",
            "score": max(0, best),
            "moves": best_moves,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "nodes": nodes,
            "pruned": 0,
            "cap": cap,
            "status": "CAPPED" if capped else "EXACT",
        }

    @staticmethod
    def clear_brute_force(board: Board, cap: int = 200_000) -> Dict[str, Any]:
        """Decision problem (Clear the Board) via exhaustive Brute Force (zero pruning)."""
        t0 = time.perf_counter()
        nodes = 0
        capped = False

        def dfs(b: Board) -> bool:
            nonlocal nodes, capped
            if nodes >= cap:
                capped = True
                return False
            nodes += 1
            groups, counts = SameGameEngine.analyze_state(b, 2)
            if not counts:
                return True
            for g in groups:
                if dfs(SameGameEngine.collapse(b, g["cells"])):
                    return True
            return False

        found = dfs(SameGameEngine.clone(board))
        return {
            "found": found,
            "nodes": nodes,
            "pruned": 0,
            "capped": capped,
            "ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    @staticmethod
    def build_snapshots(
        start_board: Board,
        moves: List[Dict[str, Any]],
        base_score: int = 0,
        base_moves: int = 0,
    ) -> List[Dict[str, Any]]:
        snaps = [{"board": SameGameEngine.clone(start_board), "score": base_score, "moves": base_moves}]
        cur_b, cur_s, cur_m = SameGameEngine.clone(start_board), base_score, base_moves
        for m in moves:
            cur_b = SameGameEngine.collapse(cur_b, m["cells"])
            cur_s += m["gain"]
            cur_m += 1
            snaps.append({"board": SameGameEngine.clone(cur_b), "score": cur_s, "moves": cur_m})
        return snaps


def build_tree(mode: str, seed: int, penalty: int = 2, limit: int = 80) -> Dict[str, Any]:
    """Member 2: Seed-linked 3x4 Brute Force state-space tree builder (bf-clear, bf-score)."""
    board = SameGameEngine.generate(3, 4, 3, seed)
    nodes: List[Dict[str, Any]] = []
    best = -1
    solved = False

    def visit(b: Board, sc: int, parent: Optional[int], edge: str) -> None:
        nonlocal best, solved
        if len(nodes) >= limit:
            return
        groups, _ = SameGameEngine.analyze_state(b, penalty)
        node: Dict[str, Any] = {
            "id": len(nodes), "parent": parent, "edge": edge,
            "board": b, "sc": sc, "state": "expand", "note": "",
        }
        nodes.append(node)
        empty = all(v == -1 for row in b for v in row)

        if mode == "bf-clear" and empty:
            solved = True
            node.update(state="best", note="Board cleared: solution")
            return

        if not groups:
            node["state"] = "dead"
            if mode == "bf-clear":
                node["note"] = "Dead end: tiles remain and there is no move"
            else:
                if sc > best:
                    best = sc
                    node["state"] = "best"
                node["note"] = f"Leaf with score {sc}; best = {best}"
            return

        for g in groups:
            if solved:
                return
            r, c = g["cells"][0]
            visit(SameGameEngine.collapse(b, g["cells"]), sc + g["gain"], node["id"], f"({r},{c})×{len(g['cells'])}")

    visit(board, 0, None, "")
    return {"nodes": nodes, "best": best, "solved": solved, "truncated": len(nodes) >= limit, "seed": seed}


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
        row_added: List[str] = []
        for c in range(cols):
            color = board[r][c]
            if color == -1:
                continue
            k = f"{r},{c}"
            verts.append(k)
            adj[k] = []
            row_added.append(k)
            if is_detailed:
                push_step(1, "1. VERTICES (V)", "ADD VERTEX", f"Created ({r},{c}) [{TILE_NAMES[color]}]", active_verts=[k], active_adj_key=k)
        if not is_detailed and row_added:
            push_step(1, "1. VERTICES (V)", f"ROW {r}", f"Added {len(row_added)} vertices from row {r}.", active_verts=row_added)

    for r in range(rows):
        row_matches = row_skips = 0
        row_active: List[str] = []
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
                    row_matches += 1
                    row_active.extend([u, v])
                    if is_detailed:
                        push_step(2, "2. EDGES (E)", "ADD EDGE", f"Matched ({r},{c}) and ({nr},{nc}).", active_verts=[u, v], active_edge={"r1": r, "c1": c, "r2": nr, "c2": nc}, probe_edge={"r1": r, "c1": c, "r2": nr, "c2": nc, "match": True}, active_adj_key=u, active_adj_to=v)
                else:
                    row_skips += 1
                    if is_detailed and include_rejected:
                        push_step(2, "2. EDGES (E)", "SKIP PAIR", f"Tested ({r},{c}) vs ({nr},{nc}).", active_verts=[u, v], probe_edge={"r1": r, "c1": c, "r2": nr, "c2": nc, "match": False})
        if not is_detailed and (row_matches > 0 or (include_rejected and row_skips > 0)):
            push_step(2, "2. EDGES (E)", f"ROW {r}", f"Row {r}: +{row_matches} edge(s).", active_verts=row_active)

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
            if is_detailed:
                push_step(3, "3. BFS GROUPS", f"SEED C{comp_id}", f"Seeded C{comp_id} at ({r},{c}).", active_verts=[start], active_adj_key=start)
            while queue:
                cur = queue.popleft()
                comp_cells.append(cur)
                newly: List[str] = []
                for entry in adj.get(cur, []):
                    to = entry["to"]
                    if to not in visited:
                        visited.add(to)
                        order_num += 1
                        bfs_order[to] = order_num
                        queue.append(to)
                        newly.append(to)
                if is_detailed:
                    push_step(3, "3. BFS GROUPS", "BFS DEQUEUE", f"Popped {cur}, queued {len(newly)}.", active_verts=[cur] + newly, active_adj_key=cur)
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


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"'{name}' must be a boolean.")
    return value


def _validate_dims(rows: int, cols: int, colors: int, penalty: int) -> None:
    _require_int(rows, "rows", 1, MAX_ROWS)
    _require_int(cols, "cols", 1, MAX_COLS)
    _require_int(colors, "colors", 2, 5)
    _require_int(penalty, "penalty", 1, 2)


def _validate_board(board: Any) -> Board:
    if not isinstance(board, list) or not board or len(board) > MAX_ROWS:
        raise ValueError("Invalid board height.")
    width: Optional[int] = None
    cleaned: Board = []
    for row in board:
        if not isinstance(row, list) or not row or len(row) > MAX_COLS:
            raise ValueError("Invalid board width.")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("Board rows must have equal length.")
        int_row = []
        for val in row:
            if isinstance(val, bool) or not isinstance(val, int) or val < -1 or val > 4:
                raise ValueError("Invalid cell value.")
            int_row.append(val)
        cleaned.append(int_row)
    return cleaned


def _shared_cap_for_board(board: Board) -> int:
    return DEFAULT_NODE_CAP_LARGE if SameGameEngine.count_tiles(board) > 36 else DEFAULT_NODE_CAP_SMALL


def dispatch_action(action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    py_ver = f"Python {sys.version.split()[0]}"
    if action == "health":
        return {"ok": True, "python_version": py_ver}
    if action == "generate":
        rows, cols, colors, penalty = payload.get("rows", 5), payload.get("cols", 5), payload.get("colors", 3), payload.get("penalty", 2)
        _validate_dims(rows, cols, colors, penalty)
        seed = _require_int(payload.get("seed", 42), "seed", -2**53, 2**53)
        board = SameGameEngine.generate(rows, cols, colors, seed)
        out = SameGameEngine.board_summary(board, penalty)
        out.update({"seed": seed, "colors": colors, "penalty": penalty, "score": 0, "moves": 0})
        return out
    if action == "state":
        board = _validate_board(payload.get("board"))
        penalty = _require_int(payload.get("penalty", 2), "penalty", 1, 2)
        return SameGameEngine.board_summary(board, penalty)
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
        base_score = _require_int(payload.get("score", 0), "score", 0)
        base_moves = _require_int(payload.get("moves", 0), "moves", 0)
        res = Solvers.brute_force(board, penalty, cap=_shared_cap_for_board(board))
        res["snapshots"] = Solvers.build_snapshots(board, res["moves"], base_score, base_moves)
        return res
    if action == "tree":
        mode = payload.get("mode", "bf-clear")
        if mode not in ("bf-clear", "bf-score"):
            mode = "bf-clear"
        return build_tree(mode, int(payload.get("seed", 42)), _require_int(payload.get("penalty", 2), "penalty", 1, 2))
    if action == "graph-steps":
        board = _validate_board(payload.get("board"))
        penalty = _require_int(payload.get("penalty", 2), "penalty", 1, 2)
        inc = _require_bool(payload.get("include_rejected", False), "include_rejected")
        steps = build_grid_graph_steps(board, penalty, inc)
        return {"steps": steps, "total_steps": len(steps)}
    raise ValueError(f"Unknown action: {action}")


def find_entry_html(directory: str) -> Optional[str]:
    for name in ENTRY_HTML_CANDIDATES:
        if os.path.isfile(os.path.join(directory, name)):
            return name
    return None


class SameGameHTTPHandler(SimpleHTTPRequestHandler):
    allow_null_origin: bool = True

    def _allowed_origin(self) -> Tuple[bool, Optional[str]]:
        origin = self.headers.get("Origin")
        if origin is None:
            return True, None
        if LOCAL_ORIGIN_RE.match(origin):
            return True, origin
        if origin == "null" and self.allow_null_origin:
            return True, "null"
        return False, None

    def _send_cors_headers(self, allowed_origin: Optional[str]) -> None:
        if allowed_origin is not None:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, status: int, data: Dict[str, Any], allowed_origin: Optional[str] = None) -> None:
        body = json.dumps(data).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._send_cors_headers(allowed_origin)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def list_directory(self, path: str) -> None:
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def do_OPTIONS(self) -> None:
        ok, origin = self._allowed_origin()
        if not ok:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin request blocked."})
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers(origin)
        self.end_headers()

    def _serve_allowlisted_static(self) -> bool:
        parsed = urlparse(self.path)
        if parsed.path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return True
        if parsed.path in ("/online", "/online/"):
            target = f"/{ONLINE_HTML_NAME}" + (f"?{parsed.query}" if parsed.query else "")
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", target)
            self.end_headers()
            return True
        if parsed.path == "/":
            entry = find_entry_html(self.directory)
            if entry is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Offline HTML UI not found."})
                return True
            self.path = f"/{entry}"
            return False
        rel_name = parsed.path.lstrip("/")
        if rel_name not in ALLOWED_STATIC_FILES or not os.path.isfile(os.path.join(self.directory, rel_name)):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return True
        self.path = f"/{rel_name}"
        return False

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            ok, origin = self._allowed_origin()
            if not ok:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin request blocked."})
                return
            self._send_json(HTTPStatus.OK, dispatch_action("health", {}), allowed_origin=origin)
            return
        if parsed.path.startswith("/api/"):
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Use POST."})
            return
        if self._serve_allowlisted_static():
            return
        super().do_GET()

    def do_POST(self) -> None:
        ok, origin = self._allowed_origin()
        if not ok:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin request blocked."})
            return
        parsed = urlparse(self.path)
        if not parsed.path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."}, allowed_origin=origin)
            return
        action = parsed.path[len("/api/"):].strip("/")
        t0 = time.perf_counter()
        try:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ValueError("Missing Content-Length.")
            content_len = int(raw_len)
            if content_len < 0 or content_len > MAX_BODY_BYTES:
                raise ValueError("Body too large.")
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_non_finite)
            if not isinstance(payload, dict):
                raise ValueError("Payload must be an object.")
            result = dispatch_action(action, payload)
            print(f"[PY-API] {action:<12} -> 200 OK ({(time.perf_counter() - t0)*1000:6.2f} ms)", flush=True)
            self._send_json(HTTPStatus.OK, result, allowed_origin=origin)
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, allowed_origin=origin)


def main() -> None:
    p = argparse.ArgumentParser(description="Same Game — Python 3 Brute Force Solver Server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    entry = find_entry_html(BASE_DIR)
    server = ThreadingHTTPServer((args.host, args.port), functools.partial(SameGameHTTPHandler, directory=BASE_DIR))
    url = f"http://{args.host}:{args.port}"
    print("=" * 64)
    print("  SAME GAME // BRUTE FORCE SOLVER & TREE SERVER (v2)")
    print(f"  Offline UI : {url}/ ({entry or 'MISSING'})")
    print("  Press Ctrl+C to stop.")
    print("=" * 64, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()