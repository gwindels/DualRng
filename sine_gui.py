import math
import os
import time

import numpy as np
import pygame

from color_theme import ColorTheme
from dualrng.instructions import instructions

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def load_font(size):
    if os.path.exists(FONT_PATH):
        return pygame.font.Font(FONT_PATH, size)
    return pygame.font.Font(None, int(size * 1.35))  # pygame's default font runs small


class SineGUI:
    """Fullscreen display for sessions.

    The GUI only draws and collects taps. A controller (see app.py) owns the
    session and sets the fields below each frame through tick():

        mode         "idle" | "instructions" | "waiting" | "starting" | "session" | "finishing" | "summary"
        cue          large text top-left (e.g. "AIM HIGH"), "" for none
        cue_center   "" (cue top-left over the feedback), "countdown" (cue alone in the
                     middle) or "rest" (cue alone in the middle, larger)
        display      "wave" or "trace"
        trace        cumulative deviation of the current block (trace display), or None
        aim          +1 (AIM HIGH), -1 (AIM LOW), 0 (no target)
        block_frac   how far through the current block we are, 0..1
        cue_dim      draw the cue in gray (between blocks / REST / sham)
        progress     text top-right (e.g. "Block 3/24")
        feedback_text  text bottom-right (e.g. "z +1.20")
        coherence    -1..1, drives the wave: it flattens with strength in either direction,
                     warm colours when positive (together), cool when negative (apart)
        summary      text on the idle screen
    """

    def __init__(self, width=800, height=480, fps=30, fullscreen=True, vsync=False):
        pygame.init()
        self.width = int(width)
        self.height = int(height)
        self.fullscreen = fullscreen
        self.vsync = vsync            # ask for frames in step with the panel's refresh
        self.set_display_mode()
        pygame.display.set_caption("DualRng")
        self.font = load_font(24)
        self.big_font = load_font(44)
        self.small_font = load_font(18)
        self.rest_font = load_font(84)
        self.clock = pygame.time.Clock()
        self.fps = fps
        self.double_tap_ms = 300      # max gap between taps
        self._last_tap_ts = 0
        self._closed = False          # set once the display has been shut down
        self.theme = ColorTheme()

        # Controller hooks
        self.controller = None

        # Idle-screen selections
        self.session_type = "intention"
        self.sham = False
        self.play = False             # for fun: saved separately, never counted
        self.buttons = {}
        self.plan_text = ""
        self.minutes = 0              # session length, set by the controller
        self.delay_minutes = (0, 0)   # wait before a control session starts, set by the controller
        self.summary = ""
        self.summary_info = None      # the finished session in plain words (see dualrng/summary.py)

        # Session display state (set by the controller)
        self.frames, self.frames_late, self.frame_ms_total, self.frame_ms_max = 0, 0, 0, 0
        self.mode = "idle"
        self.cue = ""
        self.cue_dim = False
        self.cue_center = ""
        self.progress = ""
        self.feedback_text = ""
        self.status = ""
        self.coherence = 0.0
        self.smoothed_coherence = 0.0
        self.display = "wave"
        self.trace = None
        self.aim = 0
        self.block_frac = 0.0
        self.tally = []
        self._stop_armed_until = 0.0

        self.running = False
        self.start_time = time.time()
        self._last_draw = time.time()
        self._alpha = 0.05            # this frame's smoothing step, set in draw_session
        self.smoothed_aim = 0.0       # the trace's colour value, smoothed like the wave's

        # Precomputed interfering sine waves
        base_freq = 0.02
        self.extra_waves = []
        for i in range(5):
            freq = base_freq + (i - 2) * 0.002
            phase_scale = 0.8 + i * 0.1
            amp_scale = 0.2 + 0.05 * i
            self.extra_waves.append((freq, phase_scale, amp_scale))

    # ------------------------------------------------------------------
    def _close_display(self):
        if self._closed:
            return
        try:
            # Let any pending Wayland frame callbacks settle
            pygame.event.pump()
            # Quit the display first (destroys wl_surface)
            pygame.display.quit()
        finally:
            # Then shut down the rest of pygame
            pygame.quit()
            self._closed = True

    def set_display_mode(self):
        if self.fullscreen and self.vsync:
            # Synced frames need a scaled surface, which needs an explicit size.
            try:
                size = pygame.display.get_desktop_sizes()[0]
                self.screen = pygame.display.set_mode(size, pygame.FULLSCREEN | pygame.SCALED, vsync=1)
            except Exception as e:
                print(f"vsync not available ({e}); drawing without it", flush=True)
                self.vsync = False
        if self.fullscreen and not self.vsync:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        if self.fullscreen:
            pygame.mouse.set_visible(False)
            self.width, self.height = self.screen.get_size()
        else:
            self.screen = pygame.display.set_mode((800, 600))
            pygame.mouse.set_visible(True)
            self.width, self.height = 800, 600

    def add_tally(self, color):
        self.tally.append(color)

    def reset(self):
        self.start_time = time.time()
        self.coherence = 0.0
        self.smoothed_coherence = 0.0
        self.cue = ""
        self.cue_center = ""
        self.progress = ""
        self.feedback_text = ""
        self.status = ""
        self.trace = None
        self.aim = 0
        self.block_frac = 0.0
        self.tally = []
        self.smoothed_aim = 0.0
        # Frame timing of the session display, reported when the session ends.
        self.frames, self.frames_late, self.frame_ms_total, self.frame_ms_max = 0, 0, 0, 0

    def frame_report(self):
        """One line on how smoothly the session was drawn ("" before any frame)."""
        if not self.frames or not self.frame_ms_total:
            return ""
        return (f"display: {1000 * self.frames / self.frame_ms_total:.1f} frames/s (target {self.fps}), "
                f"{self.frames_late} of {self.frames} frames late, slowest {self.frame_ms_max} ms")

    # ------------------------------------------------------------------
    # Drawing. Shape and colour both change continuously with coherence, never in steps.
    def calculate_y(self, x, t, coherence):
        coherence = abs(coherence)   # the wave flattens with strength; colour shows the direction
        base_amp = (1.0 - coherence) * (self.height // 4)
        base_freq = 0.02
        y = math.sin(base_freq * x + t)

        # Each extra wave fades in over its own fifth of the coherence range.
        total = 1.0
        level = coherence * len(self.extra_waves)
        for i, (freq, phase_scale, amp_scale) in enumerate(self.extra_waves):
            weight = min(1.0, level - i)
            if weight <= 0:
                break
            y += weight * math.sin(freq * x + t * phase_scale) * amp_scale
            total += weight

        y /= total
        return self.height / 2 - y * base_amp

    # Colour stops along the feedback scale (-1..1); colours in between are blended.
    # Gray at rest; warm as the session goes the intended way, cool as it goes the other way.
    WARM_STOPS = ((0.08, "gray"), (0.30, "orange"), (0.55, "brightyellow"), (0.85, "white"))
    COOL_STOPS = ((0.08, "gray"), (0.30, "blue"), (0.55, "lightblue"), (0.85, "lightviolet"))

    def coherence_color(self, coherence):
        stops = self.WARM_STOPS if coherence >= 0 else self.COOL_STOPS
        level = abs(coherence)
        if level <= stops[0][0]:
            return self.theme.color(stops[0][1])
        for (x0, name0), (x1, name1) in zip(stops, stops[1:]):
            if level <= x1:
                f = (level - x0) / (x1 - x0)
                c0, c1 = self.theme.color(name0), self.theme.color(name1)
                return tuple(round(a + (b - a) * f) for a, b in zip(c0, c1))
        return self.theme.color(stops[-1][1])

    def draw_wave(self, t, coherence):
        col = self.coherence_color(coherence)
        if self.cue_dim:
            col = self.theme.color("darkgray")
        self.screen.fill(self.theme.color("background"))
        step = 4
        prev_x = 0
        prev_y = self.calculate_y(0, t, coherence)
        for x in range(step, self.width, step):
            y = self.calculate_y(x, t, coherence)
            pygame.draw.line(self.screen, col, (prev_x, prev_y), (x, y), 4)
            prev_x, prev_y = x, y

    def draw_trace(self):
        """Cumulative deviation of the current block.

        The line starts at the left edge when the block starts and reaches the
        right edge when it ends. Up means more 1s than the generators' usual
        lean (estimated from REST blocks). The gray curves are the range chance
        alone keeps the line inside 95% of the time (+/-1.96 sqrt(reads)).
        """
        left, right = 50, self.width - 70
        mid = self.height // 2
        half = self.height // 2 - 80
        trace = self.trace
        aim_z = 0.0
        if trace is not None and len(trace) > 1:
            aim_z = self.aim * trace[-1] / math.sqrt(len(trace))
        target = max(-1.0, min(1.0, aim_z / 2.5))
        self.smoothed_aim += self._alpha * (target - self.smoothed_aim)
        col = self.coherence_color(self.smoothed_aim)
        self.screen.fill(self.theme.color("background"))
        dim = self.theme.color("darkgray")
        pygame.draw.line(self.screen, dim, (left, mid), (right, mid), 2)
        if trace is None or len(trace) < 2:
            return
        frac = min(max(self.block_frac, 1e-3), 1.0)
        K = max(len(trace) / frac, len(trace))   # reads expected in the whole block
        scale = half / (2.6 * math.sqrt(K))     # the envelope ends at ~75% of the height
        t = np.linspace(0.0, 1.0, 120)[1:]
        xs = left + t * (right - left)
        env = 1.96 * np.sqrt(t * K) * scale
        for sign in (1, -1):
            pts = list(zip(xs.astype(int), (mid - sign * env).astype(int)))
            pygame.draw.lines(self.screen, dim, False, [(left, mid)] + pts, 2)
        n = len(trace)
        idx = np.unique(np.linspace(0, n - 1, min(n, right - left)).astype(int))
        px = left + (idx + 1) / K * (right - left)
        py = np.clip(mid - trace[idx] * scale, 40, self.height - 40)
        pts = [(left, mid)] + list(zip(px.astype(int), py.astype(int)))
        pygame.draw.lines(self.screen, col, False, pts, 4)
        pygame.draw.circle(self.screen, col, pts[-1], 7)
        if self.aim:
            ax = right + 40
            tip = mid - self.aim * (half - 10)
            base = mid - self.aim * (half - 50)
            acol = self.theme.color("gray")
            pygame.draw.line(self.screen, acol, (ax, mid - self.aim * 20), (ax, base), 4)
            pygame.draw.polygon(self.screen, acol, [(ax, tip), (ax - 14, base), (ax + 14, base)])

    def draw_text(self, text, text_color=(255, 255, 255), x=0, y=0, align="topleft", font=None):
        surface = (font or self.font).render(str(text), True, text_color)
        rect = surface.get_rect()
        if align == "topleft":
            rect.topleft = (x, y)
        elif align == "topright":
            rect.topright = (x, y)
        elif align == "bottomleft":
            rect.bottomleft = (x, y)
        elif align == "bottomright":
            rect.bottomright = (x, y)
        elif align == "center":
            rect.center = (x, y)
        else:
            raise ValueError(f"Unsupported alignment: {align}")
        self.screen.blit(surface, rect)
        return rect

    def draw_tally_circles(self, colors, radius=5, spacing=8, y=20):
        total = len(colors)
        if total == 0:
            return
        total_width = total * (radius * 2) + (total - 1) * spacing
        start_x = (self.width - total_width) // 2 + radius
        for i, color in enumerate(colors):
            x = start_x + i * (2 * radius + spacing)
            pygame.draw.circle(self.screen, color, (x, y), radius)

    def draw_button(self, label, center, selected=False, font=None, pad=(60, 36)):
        text = (font or self.font).render(label, True, self.theme.color("white"))
        rect = text.get_rect(center=center)
        box = rect.inflate(*pad)
        pygame.draw.rect(self.screen, self.theme.color("darkgray"), box)
        if selected:
            pygame.draw.rect(self.screen, self.theme.color("white"), box, 3)
        self.screen.blit(text, rect)
        return box

    def draw_segments(self, options, y, font=None, pad=(44, 34), radius=5):
        """One centered row of joined choices, like tabs: exactly one is selected.

        options: [(name, label, selected)]. Only the row's outside corners are rounded.
        """
        font = font or self.font
        widths = [font.size(label)[0] + pad[0] for _, label, _ in options]
        height = font.get_height() + pad[1]
        x = (self.width - sum(widths)) // 2
        boxes, chosen = {}, None
        for k, ((name, label, selected), w) in enumerate(zip(options, widths)):
            box = pygame.Rect(x, y - height // 2, w, height)
            lr = radius if k == 0 else 0
            rr = radius if k == len(options) - 1 else 0
            corners = dict(border_top_left_radius=lr, border_bottom_left_radius=lr,
                           border_top_right_radius=rr, border_bottom_right_radius=rr)
            pygame.draw.rect(self.screen, self.theme.color("darkgray"), box, **corners)
            if k:
                pygame.draw.line(self.screen, self.theme.color("background"), box.topleft, box.bottomleft)
            text = font.render(label, True, self.theme.color("white" if selected else "gray"))
            self.screen.blit(text, text.get_rect(center=box.center))
            if selected:
                chosen = (box, corners)
            boxes[name] = box
            x += w
        if chosen:
            pygame.draw.rect(self.screen, self.theme.color("white"), chosen[0], 3, **chosen[1])
        return boxes

    def draw_idle_screen(self):
        cx, cy = self.width // 2, self.height // 2
        gray = self.theme.color("gray")
        if self.summary:
            for i, line in enumerate(self.summary.split("\n")[:2]):
                self.draw_text(line, gray, cx, cy - 195 + 28 * i, align="center", font=self.small_font)
        buttons = self.draw_segments([("intention", "Intention", self.session_type == "intention"),
                                      ("connection", "Connection", self.session_type == "connection")], cy - 115)
        buttons.update(self.draw_segments([("real", "Real session", not (self.sham or self.play)),
                                           ("sham", "Control (no one present)", self.sham),
                                           ("play", "Play (not counted)", self.play)],
                                          cy - 45, self.small_font, pad=(36, 30)))
        self.draw_text(self.plan_text, gray, cx, cy + 4, align="center", font=self.small_font)
        if self.play:
            note, color = "PLAY: results are saved, but not counted", self.theme.color("white")
        elif self.sham:
            lo, hi = self.delay_minutes
            wait = f"starts by itself {lo:g}-{hi:g} min after Okay" if hi > 0 else "leave the room once it starts"
            note, color = f"CONTROL: {wait}", gray
        else:
            note, color = "This session counts toward your results", gray
        self.draw_text(note, color, cx, cy + 28, align="center", font=self.small_font)
        buttons["start"] = self.draw_button("Start Session", (cx, cy + 85))
        buttons["quit"] = self.draw_button("Quit", (cx, cy + 170))
        self.buttons = buttons
        return buttons

    def wrap(self, text, font, max_width):
        lines, line = [], ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if line and font.size(trial)[0] > max_width:
                lines.append(line)
                line = word
            else:
                line = trial
        return lines + [line]

    def draw_instructions(self):
        """What to do in this session. Nothing is recorded until Okay is tapped."""
        self.screen.fill(self.theme.color("background"))
        info = instructions(self.session_type, self.sham, self.minutes, self.delay_minutes)
        cx, cy = self.width // 2, self.height // 2
        gray, white = self.theme.color("gray"), self.theme.color("white")
        self.draw_text(info["title"], white, cx, cy - 185, align="center", font=self.big_font)
        y = cy - 105
        for sentence in info["lines"]:
            for line in self.wrap(sentence, self.font, self.width - 100):
                self.draw_text(line, white, cx, y, align="center")
                y += 32
            y += 18
        for small in (info["note"], info["duration"]):
            if small:
                self.draw_text(small, gray, cx, y + 4, align="center", font=self.small_font)
                y += 26
        self.buttons = {"back": self.draw_button("Back", (cx - 110, cy + 165)),
                        "okay": self.draw_button("Okay", (cx + 110, cy + 165), selected=True)}
        return self.buttons

    def draw_summary(self):
        """What the finished session showed, in plain words. Okay returns to the start screen."""
        self.screen.fill(self.theme.color("background"))
        info = self.summary_info or {}
        cx, cy = self.width // 2, self.height // 2
        gray, white = self.theme.color("gray"), self.theme.color("white")
        self.draw_text(info.get("title", ""), white, cx, cy - 185, align="center", font=self.big_font)
        y = cy - 105
        for sentence in info.get("lines", []):
            for line in self.wrap(sentence, self.font, self.width - 100):
                self.draw_text(line, white, cx, y, align="center")
                y += 32
            y += 14
        if info.get("tally"):
            self.draw_text(info["tally"], gray, cx, y + 4, align="center", font=self.small_font)
            y += 30
            if self.tally:
                self.draw_tally_circles(self.tally, y=y + 4)
                y += 26
        if info.get("note"):
            self.draw_text(info["note"], gray, cx, y + 8, align="center", font=self.small_font)
        self.buttons = {"okay": self.draw_button("Okay", (cx, cy + 180), selected=True)}
        return self.buttons

    def draw_waiting(self):
        """A control session is waiting to start. No countdown: the start time is not shown."""
        self.screen.fill(self.theme.color("background"))
        cx, cy = self.width // 2, self.height // 2
        self.draw_text("Control session will start by itself.", self.theme.color("gray"), cx, cy - 50,
                       align="center")
        self.draw_text("You can leave now.", self.theme.color("gray"), cx, cy - 14, align="center")
        self.buttons = {"cancel": self.draw_button("Cancel", (cx, cy + 165))}
        return self.buttons

    def draw_message(self, text):
        self.screen.fill(self.theme.color("background"))
        self.draw_text(text, self.theme.color("gray"), self.width // 2, self.height // 2, align="center")

    def draw_session(self):
        t = time.time() - self.start_time
        # Smoothing by elapsed time, so it looks the same at any frame rate (0.05 a frame at 30 fps).
        now = time.time()
        self._alpha = alpha = 1.0 - math.exp(-min(now - self._last_draw, 0.5) / 0.65)
        self._last_draw = now
        self.smoothed_coherence = (1 - alpha) * self.smoothed_coherence + alpha * self.coherence
        cue_color = self.theme.color("gray") if self.cue_dim else self.theme.color("white")
        if self.cue_center:
            # Rest and the countdowns have the screen to themselves: no line, no wave.
            self.screen.fill(self.theme.color("background"))
            self.smoothed_aim = 0.0   # the next block's line starts from the base colour
            font = self.rest_font if self.cue_center == "rest" else self.big_font
            self.draw_text(self.cue, cue_color, self.width // 2, self.height // 2, "center", font=font)
        else:
            if self.display == "trace":
                self.draw_trace()
            else:
                self.draw_wave(t * 2 * math.pi, self.smoothed_coherence)
            if self.cue:
                self.draw_text(self.cue, cue_color, 14, 10, "topleft", font=self.big_font)
        self.draw_text(self.progress, self.theme.color("dimgray"), self.width - 10, 10, "topright")
        if self.feedback_text:
            self.draw_text(self.feedback_text, self.theme.color("gray"), self.width - 10, self.height - 10,
                           "bottomright")
        if self.status:
            self.draw_text(self.status, self.theme.color("white"), self.width // 2, self.height - 10,
                           "center")
        armed = time.time() < self._stop_armed_until
        stop_label = "Tap again to stop" if armed else "Stop"
        stop_rect = self.draw_text(stop_label, self.theme.color("white" if armed else "gray"),
                                   10, self.height - 10, "bottomleft")
        self.draw_tally_circles(self.tally, y=self.height - 30)
        self.buttons = {"stop": stop_rect.inflate(30, 30)}
        return self.buttons["stop"]

    # ------------------------------------------------------------------
    def _handle_common(self, event):
        if event.type == pygame.QUIT:
            self.running = False
            return True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            if self.fullscreen:
                self.fullscreen = False
                self.set_display_mode()
            else:
                self.running = False
            return True
        return False

    def _double_tap(self):
        if not self.fullscreen:
            return False
        now = pygame.time.get_ticks()
        if now - self._last_tap_ts <= self.double_tap_ms:
            self.fullscreen = False
            self.set_display_mode()
            self._last_tap_ts = 0
            return True
        self._last_tap_ts = now
        return False

    def run(self):
        self.running = True
        try:
            while self.running:
                if self.controller is not None:
                    self.controller.tick()
                if self.mode == "idle":
                    self.screen.fill(self.theme.color("background"))
                    buttons = self.draw_idle_screen()
                    for event in pygame.event.get():
                        if self._handle_common(event):
                            continue
                        if event.type == pygame.MOUSEBUTTONDOWN:
                            if buttons["intention"].collidepoint(event.pos):
                                self.session_type = "intention"
                            elif buttons["connection"].collidepoint(event.pos):
                                self.session_type = "connection"
                            elif buttons["real"].collidepoint(event.pos):
                                self.sham, self.play = False, False
                            elif buttons["sham"].collidepoint(event.pos):
                                self.sham, self.play = True, False
                            elif buttons["play"].collidepoint(event.pos):
                                self.sham, self.play = False, True
                            elif buttons["start"].collidepoint(event.pos) and self.controller:
                                self.mode = "instructions"
                                break
                            elif buttons["quit"].collidepoint(event.pos):
                                self.running = False
                            if self.controller:
                                self.controller.selection_changed(self.session_type, self.sham,
                                                                  self.chosen_feedback())
                elif self.mode == "instructions":
                    buttons = self.draw_instructions()
                    for event in pygame.event.get():
                        if self._handle_common(event):
                            continue
                        if event.type == pygame.MOUSEBUTTONDOWN:
                            if buttons["okay"].collidepoint(event.pos):
                                self.reset()
                                self.controller.start(self.session_type, self.sham, self.chosen_feedback(), self.play)
                                break
                            if buttons["back"].collidepoint(event.pos):
                                self.mode = "idle"
                                break
                elif self.mode == "summary":
                    buttons = self.draw_summary()
                    for event in pygame.event.get():
                        if self._handle_common(event):
                            continue
                        if event.type == pygame.MOUSEBUTTONDOWN and buttons["okay"].collidepoint(event.pos):
                            self.mode = "idle"
                            break
                elif self.mode == "waiting":
                    buttons = self.draw_waiting()
                    for event in pygame.event.get():
                        if self._handle_common(event):
                            continue
                        if event.type == pygame.MOUSEBUTTONDOWN and buttons["cancel"].collidepoint(event.pos):
                            self.controller.cancel()
                            break
                elif self.mode == "session":
                    stop_rect = self.draw_session()
                    for event in pygame.event.get():
                        if self._handle_common(event):
                            continue
                        if event.type == pygame.MOUSEBUTTONDOWN:
                            if stop_rect.collidepoint(event.pos):
                                if time.time() < self._stop_armed_until:
                                    self._stop_armed_until = 0
                                    if self.controller:
                                        self.controller.stop()
                                else:
                                    self._stop_armed_until = time.time() + 3
                            else:
                                self._double_tap()
                else:
                    self.draw_message("Starting recorder..." if self.mode == "starting" else "Saving and analyzing...")
                    for event in pygame.event.get():
                        self._handle_common(event)
                pygame.display.flip()
                frame_ms = self.clock.tick(self.fps)
                if self.mode == "session":
                    self.frames += 1
                    self.frame_ms_total += frame_ms
                    self.frame_ms_max = max(self.frame_ms_max, frame_ms)
                    self.frames_late += frame_ms > 1500 / self.fps
        finally:
            if self.controller is not None:
                self.controller.shutdown()
            self._close_display()

    def chosen_feedback(self):
        """Intention always uses the trace: a wave has no up or down to aim at."""
        return "trace" if self.session_type == "intention" else "wave"

    def stop(self):
        self.running = False
