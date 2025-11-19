from __future__ import annotations

import math
import time
import tkinter as tk
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from .config import PagePanels, Panel


class MobileReader:
    def __init__(
        self,
        page_image_map: Dict[int, np.ndarray],
        pages: List[PagePanels],
        width: int = 400,
        height: int = 600,
        animation_duration: float = 0.5,  # seconds
        fps: int = 60,
    ):
        self.page_image_map = page_image_map
        self.pages = pages
        self.sequence = self._collect_panel_sequence(pages)
        
        self.current_idx = 0
        self.window_width = width
        self.window_height = height
        self.animation_duration = animation_duration
        self.target_fps = fps
        self.frame_time = 1.0 / fps

        self.root = tk.Tk()
        self.root.title("Mobile Comic Reader Simulator")
        self.root.geometry(f"{width}x{height + 50}")  # Extra space for buttons
        self.root.resizable(True, True)

        # Main display area
        self.canvas = tk.Canvas(self.root, width=width, height=height, bg="black")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Controls
        self.controls_frame = tk.Frame(self.root)
        self.controls_frame.pack(fill=tk.X, side=tk.BOTTOM)

        self.btn_prev = tk.Button(
            self.controls_frame, text="< Back", command=self.prev_panel
        )
        self.btn_prev.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.btn_next = tk.Button(
            self.controls_frame, text="Next >", command=self.next_panel
        )
        self.btn_next.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # State
        self.current_image_tk: Optional[ImageTk.PhotoImage] = None
        self.is_animating = False
        
        # Initial render
        if self.sequence:
            self.show_panel(self.current_idx, animate=False)

        # Bind keys
        self.root.bind("<Left>", lambda e: self.prev_panel())
        self.root.bind("<Right>", lambda e: self.next_panel())

    def _collect_panel_sequence(
        self, pages: List[PagePanels]
    ) -> List[Tuple[int, Panel]]:
        sequence: List[Tuple[int, Panel]] = []
        for page in sorted(pages, key=lambda p: p.page_index):
            sorted_panels = sorted(
                page.panels,
                key=lambda pan: pan.order_index if pan.order_index is not None else 0,
            )
            # Optional: Add a "full page" view at the start of each page?
            # For now, just panels as requested.
            for pan in sorted_panels:
                sequence.append((page.page_index, pan))
        return sequence

    def start(self):
        self.root.mainloop()

    def next_panel(self):
        if self.is_animating or not self.sequence:
            return
        if self.current_idx < len(self.sequence) - 1:
            self.current_idx += 1
            self.show_panel(self.current_idx, animate=True)

    def prev_panel(self):
        if self.is_animating or not self.sequence:
            return
        if self.current_idx > 0:
            self.current_idx -= 1
            self.show_panel(self.current_idx, animate=True)

    def show_panel(self, index: int, animate: bool = True):
        target_page_idx, target_panel = self.sequence[index]
        target_img = self.page_image_map.get(target_page_idx)
        
        if target_img is None:
            return

        # Target viewport (x, y, w, h)
        tx, ty, tw, th = target_panel.x, target_panel.y, target_panel.width, target_panel.height

        # If we are just starting or jumping pages, no animation
        prev_page_idx, prev_panel = self.sequence[self.current_idx - 1 if self.current_idx > 0 else 0]
        
        # Check if we just switched pages. If so, maybe don't animate or animate from full page?
        # For simplicity: if page changed, snap to new page.
        # If same page, animate from previous panel position.
        
        # Determine start viewport
        if not animate:
            self._render_viewport(target_img, tx, ty, tw, th)
            return

        if self.current_idx > 0:
             old_page_idx, old_panel = self.sequence[self.current_idx - 1 if index > self.current_idx -1 else self.current_idx + 1]
             # wait, logic for direction
             # We need to know where we came FROM.
             # But show_panel is called after updating current_idx.
             # So we need to store "previous state" before updating current_idx, or deduce it.
             pass

        # Actually, let's pass 'from_index' to show_panel or handle it in prev/next
        # But simpler: We can just detect if page is same.
        
        # We need the "current displayed viewport" to animate FROM.
        # But since we might have jumped pages, let's just look at the previous logical panel.
        
        # Actually, let's simple look at "previous step" in history.
        # If we moved forward: from idx-1 to idx.
        # If we moved backward: from idx+1 to idx.
        
        # However, if we are at idx, and we came from idx-1:
        from_idx = index - 1 if index > 0 else 0
        # If we came from next (clicked back), we want to animate FROM idx+1 TO idx? 
        # No, the UI call next_panel updates index then calls show_panel.
        # So we need to know previous index.
        
        # Let's just assume linear navigation for checking page.
        # Ideally we'd track 'last_viewed_page_idx'.
        
        # Let's just check if the previous panel in the sequence is on the same page.
        # If we are moving forward:
        #   From (index-1) to (index).
        #   If page(index-1) == page(index), animate.
        #   Else, just show.
        
        # Wait, what if we move BACK? 
        #   From (index+1) to (index).
        #   If page(index+1) == page(index), animate.
        
        # To solve this cleanly: next_panel/prev_panel should calculate 'start_viewport' and 'end_viewport'.
        
        pass # Logic moved to _animate_to

    def _animate_transition(self, page_img: np.ndarray, start_rect: Tuple[float, ...], end_rect: Tuple[float, ...]):
        self.is_animating = True
        
        sx, sy, sw, sh = start_rect
        ex, ey, ew, eh = end_rect
        
        steps = int(self.animation_duration * self.target_fps)
        
        def step(i):
            if i > steps:
                self.is_animating = False
                self._render_viewport(page_img, ex, ey, ew, eh)
                return
            
            t = i / steps
            # Easing (easeInOutCubic)
            t = t * t * (3 - 2 * t)
            
            cx = sx + (ex - sx) * t
            cy = sy + (ey - sy) * t
            cw = sw + (ew - sw) * t
            ch = sh + (eh - sh) * t
            
            self._render_viewport(page_img, cx, cy, cw, ch)
            self.root.after(int(self.frame_time * 1000), lambda: step(i + 1))

        step(0)

    def _render_viewport(self, img: np.ndarray, x: float, y: float, w: float, h: float):
        # Crop
        ih, iw = img.shape[:2]
        
        # Ensure coords are within bounds
        x = max(0, min(x, iw))
        y = max(0, min(y, ih))
        w = max(1, min(w, iw - x))
        h = max(1, min(h, ih - y))
        
        # Crop
        crop = img[int(y):int(y+h), int(x):int(x+w)]
        
        if crop.size == 0:
            return

        # Convert BGR to RGB
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        
        # Resize to fit canvas while maintaining aspect ratio
        pil_img = Image.fromarray(crop)
        
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        # If canvas isn't ready, use initial size
        if canvas_w <= 1: canvas_w = self.window_width
        if canvas_h <= 1: canvas_h = self.window_height

        # Calculate scale
        img_w, img_h = pil_img.size
        scale = min(canvas_w / img_w, canvas_h / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)
        
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        self.current_image_tk = ImageTk.PhotoImage(pil_img)
        
        self.canvas.delete("all")
        # Center image
        cx = canvas_w // 2
        cy = canvas_h // 2
        self.canvas.create_image(cx, cy, image=self.current_image_tk, anchor=tk.CENTER)


    # Override next/prev to handle logic properly
    def next_panel(self):
        if self.is_animating or not self.sequence:
            return
        
        if self.current_idx >= len(self.sequence) - 1:
            return # End of book

        from_idx = self.current_idx
        to_idx = self.current_idx + 1
        
        self._handle_move(from_idx, to_idx)
        self.current_idx = to_idx

    def prev_panel(self):
        if self.is_animating or not self.sequence:
            return
            
        if self.current_idx <= 0:
            return # Start of book

        from_idx = self.current_idx
        to_idx = self.current_idx - 1
        
        self._handle_move(from_idx, to_idx)
        self.current_idx = to_idx

    def _handle_move(self, from_idx: int, to_idx: int):
        from_page_idx, from_panel = self.sequence[from_idx]
        to_page_idx, to_panel = self.sequence[to_idx]
        
        to_img = self.page_image_map.get(to_page_idx)
        if to_img is None: return

        # Rects
        start_rect = (from_panel.x, from_panel.y, from_panel.width, from_panel.height)
        end_rect = (to_panel.x, to_panel.y, to_panel.width, to_panel.height)

        if from_page_idx == to_page_idx:
            # Same page: animate
            self._animate_transition(to_img, start_rect, end_rect)
        else:
            # Different page: jump
            # Maybe animate from full page to panel?
            # For now, just jump.
            self._render_viewport(to_img, *end_rect)


def run_mobile_viewer(
    page_image_map: Dict[int, np.ndarray],
    pages: List[PagePanels],
):
    app = MobileReader(page_image_map, pages)
    app.start()
