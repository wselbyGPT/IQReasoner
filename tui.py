
from __future__ import annotations

import curses
import time

from .colors import init_colors
from .panel import GRID, PANEL_W
from .render import draw_box, draw_panel, progress_bar, safe_addstr
from .trace import AppState


class UI:
    def __init__(self, stdscr: curses.window, state: AppState) -> None:
        self.stdscr = stdscr
        self.state = state

    def init_curses(self) -> None:
        curses.curs_set(0)
        self.stdscr.nodelay(True)
        self.stdscr.timeout(0)
        init_colors()

    def c(self, idx: int, bold: bool = False) -> int:
        attr = curses.color_pair(idx) if curses.has_colors() else 0
        return attr | (curses.A_BOLD if bold else 0)

    def draw_matrix(self, y: int, x: int, w: int, h: int) -> None:
        draw_box(self.stdscr, y, x, h, w, 'RAVEN MATRIX CORE', self.c(1))
        if self.state.puzzle is None:
            return
        g = self.state.puzzle.grid
        cell_gap_x = PANEL_W + 5
        cell_gap_y = GRID + 3
        start_x = x + 4
        start_y = y + 3
        idx = 0
        leader_panel = self.state.candidate_results[0].candidate if self.state.candidate_results and self.state.phase >= 3 else None
        for row in range(3):
            for col in range(3):
                top = start_y + row * cell_gap_y
                left = start_x + col * cell_gap_x
                hidden = (row == 2 and col == 2)
                panel = None if (hidden and not self.state.reveal_truth) else (leader_panel if hidden and self.state.reveal_truth and leader_panel is not None else g[idx])
                if hidden and self.state.reveal_truth:
                    panel = self.state.puzzle.truth_panel
                draw_panel(self.stdscr, top, left, panel, title=f'R{row+1}C{col+1}', attr=self.c(1 if not hidden else 2, bold=hidden), masked=(hidden and not self.state.reveal_truth))
                idx += 1

    def draw_leaderboards(self, y: int, x: int, w: int, h: int) -> None:
        draw_box(self.stdscr, y, x, h, w, 'ROW / COLUMN HYPOTHESES', self.c(3))
        safe_addstr(self.stdscr, y + 2, x + 2, 'ROW', self.c(2, True))
        for i, hyp in enumerate(self.state.row_hyps[:8]):
            safe_addstr(self.stdscr, y + 3 + i, x + 2, f'{i+1:02d} {hyp.name[:22]:22} {hyp.prior_score:0.2f}', self.c(6))
        split = x + w // 2
        safe_addstr(self.stdscr, y + 2, split, 'COL', self.c(2, True))
        for i, hyp in enumerate(self.state.col_hyps[:8]):
            safe_addstr(self.stdscr, y + 3 + i, split, f'{i+1:02d} {hyp.name[:22]:22} {hyp.prior_score:0.2f}', self.c(6))

    def draw_candidates(self, y: int, x: int, w: int, h: int) -> None:
        draw_box(self.stdscr, y, x, h, w, 'CANDIDATES', self.c(4))
        if self.state.puzzle is None:
            return
        for i, cand in enumerate(sorted(self.state.candidate_results, key=lambda c: c.fused_score, reverse=True)[:4]):
            top = y + 3 + i * (GRID + 2)
            draw_panel(self.stdscr, top, x + 2, self.state.puzzle.choices[cand.candidate_index], title=f'#{cand.candidate_index + 1}', attr=self.c(4 if i == 0 else 6, bold=(i == 0)))
            tx = x + 2 + PANEL_W + 3
            safe_addstr(self.stdscr, top, tx, f'row {cand.row_name[:24]}', self.c(2))
            safe_addstr(self.stdscr, top + 1, tx, f'col {cand.col_name[:24]}', self.c(2))
            safe_addstr(self.stdscr, top + 2, tx, f'S {cand.symbolic_score:0.2f} {progress_bar(cand.symbolic_score, 16)}', self.c(1))
            safe_addstr(self.stdscr, top + 3, tx, f'N {cand.neural_score:0.2f} {progress_bar(cand.neural_score, 16)}', self.c(3))
            safe_addstr(self.stdscr, top + 4, tx, f'F {cand.fused_score:0.2f} {progress_bar(cand.fused_score, 16)}', self.c(4 if i == 0 else 6))

    def draw_trace(self, y: int, x: int, w: int, h: int) -> None:
        draw_box(self.stdscr, y, x, h, w, 'TRACE + TELEMETRY', self.c(5))
        stats = self.state.reranker.stats
        safe_addstr(self.stdscr, y + 2, x + 2, f'warm={stats.warm_samples} online={stats.online_updates} loss={stats.last_loss:0.3f}', self.c(6))
        if self.state.puzzle is not None:
            safe_addstr(self.stdscr, y + 3, x + 2, f'row_rule={self.state.puzzle.row_rule}', self.c(2))
            safe_addstr(self.stdscr, y + 4, x + 2, f'col_rule={self.state.puzzle.col_rule}', self.c(2))
        for i, line in enumerate(self.state.trace.lines[-max(0, h - 7):]):
            safe_addstr(self.stdscr, y + 6 + i, x + 2, line, self.c(6))

    def draw_header(self) -> None:
        h, w = self.stdscr.getmaxyx()
        safe_addstr(self.stdscr, 0, 2, 'IQ REASONER :: Raven Matrix Console', self.c(1, True))
        safe_addstr(self.stdscr, 0, w - 42, '[q] quit  [space] pause  [n] next  [r] reseed', self.c(6))

    def draw(self) -> None:
        self.stdscr.erase()
        h, w = self.stdscr.getmaxyx()
        self.draw_header()
        left_w = min(80, w - 42)
        self.draw_matrix(2, 1, left_w, min(h - 3, 35))
        self.draw_leaderboards(min(h - 18, 37), 1, left_w, min(18, h - 37))
        self.draw_candidates(2, left_w + 2, w - left_w - 3, max(20, h // 2))
        self.draw_trace(max(22, h // 2 + 1), left_w + 2, w - left_w - 3, h - max(22, h // 2 + 1) - 1)
        self.stdscr.refresh()
