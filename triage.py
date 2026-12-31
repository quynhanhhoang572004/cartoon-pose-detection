"""Sort frames into folders by hand, one keypress each.

CLIP gets Mickey and Minnie wrong often enough that its split is a starting
order, not an answer, and dragging files in a file manager is both slow and
silently lossy. This shows one frame at a time and files it on a keypress.

    python triage.py --dir data/mm_split/mickey_mouse \
        --to 1:mickey_mouse 2:minnie_mouse --out data/mm_final

    python triage.py --dir data/mm_pool --to m:mickey_mouse n:minnie_mouse b:both

With --grid it shows a page of thumbnails instead of one frame. Click the bad
ones, press the bucket key once, and the whole page is filed in one go. This is
the mode for culling a pseudo-label pool, where most frames are fine and only a
few need throwing out:

    python triage.py --dir data/platypus_frames --grid 24 \
        --boxes data/frame_boxes.json --out data/_culled/platypus

With no --to at all, in either mode, the only verdict is [x]: a frame is
rejected or it is left where it is. That is the shape of culling a pool, where
most frames are fine and the default is to keep. One frame at a time is the
default; --grid is the option.

--boxes draws the detector's box over the thumbnail, so "is the character even
in this frame, and is it big enough" is visible without opening the file. One
box per character - the biggest - with this pool's character in green and every
other in red, because the frame to throw out is the one where a red box is
bigger than the green one. It is a hint from mining, not ground truth, it never
reaches generate_pseudo.py (which finds the character itself from a rough
keypoint pass), and frames mined later have none.

Keys
    the keys you defined   file it there
    x                      reject  -> <out>/_rejected/
    space / right          skip, decide later
    left / u               UNDO the last move
    q / Esc                quit (nothing is lost; rerun to carry on)

Keys in --grid mode
    click                  select / deselect a frame (red border)
    a                      select every frame on the page
    the keys you defined   file the SELECTED frames there, then turn the page
    x                      reject the selected frames   -> <out>/_rejected/
    space / right          turn the page, moving nothing
    left / u               UNDO the last page of moves

Every action is a move, never a copy or a delete, and the undo log makes the
last one reversible. Rerunning skips whatever has already left the source
folder, so a session can be stopped at any point.

The destinations are arguments, so this is not a Mickey tool: any character,
any number of buckets, is one command.
"""
import argparse
import json
import shutil
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageDraw, ImageTk


def parse_to(specs):
    out = []
    for s in specs:
        if ':' not in s:
            raise SystemExit('--to wants KEY:FOLDER, got %r' % s)
        key, name = s.split(':', 1)
        if len(key) != 1:
            raise SystemExit('--to key must be one character, got %r' % key)
        out.append((key.lower(), name))
    return out


class Triage:
    def __init__(self, root, imgs, buckets, out_root, max_side):
        self.root, self.imgs, self.buckets = root, imgs, buckets
        self.out_root, self.max_side = out_root, max_side
        self.i = 0
        self.undo = []            # (destination path, original path)
        self.counts = {n: 0 for _, n in buckets}
        self.counts['_rejected'] = 0

        self.canvas = tk.Label(root, bg='#111')
        self.canvas.pack(fill='both', expand=True)
        self.status = tk.Label(root, anchor='w', font=('Consolas', 11),
                               bg='#111', fg='#ddd', justify='left')
        self.status.pack(fill='x')
        keys = '   '.join('[%s] %s' % (k, n) for k, n in buckets)
        self.help = tk.Label(root, anchor='w', font=('Consolas', 10),
                             bg='#111', fg='#888',
                             text=keys + '   [x] reject   [space] skip   '
                                         '[left/u] undo   [q] quit')
        self.help.pack(fill='x')

        root.bind('<Key>', self.on_key)
        self.show()

    # ---- display -------------------------------------------------------
    def show(self):
        if self.i >= len(self.imgs):
            self.status.config(text='done - %s' % self.tally())
            self.canvas.config(image='', text='nothing left', fg='#ddd')
            return
        p = self.imgs[self.i]
        if not p.exists():               # moved by an earlier session
            self.i += 1
            return self.show()
        im = Image.open(p)
        w, h = im.size
        sc = min(self.max_side / max(w, h), 1.0)
        if sc < 1.0:
            im = im.resize((int(w * sc), int(h * sc)), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(im)      # keep a reference or it blanks
        self.canvas.config(image=self.tk_img, text='')
        self.status.config(text='%d/%d  %s   |   %s'
                                % (self.i + 1, len(self.imgs), p.name, self.tally()))

    def tally(self):
        return '  '.join('%s %d' % (n, c) for n, c in self.counts.items() if c)

    # ---- actions -------------------------------------------------------
    def move_to(self, folder):
        p = self.imgs[self.i]
        d = self.out_root / folder
        d.mkdir(parents=True, exist_ok=True)
        dst = d / p.name
        shutil.move(str(p), str(dst))
        self.undo.append((dst, p))
        self.counts[folder] = self.counts.get(folder, 0) + 1
        self.i += 1
        self.show()

    def do_undo(self):
        if not self.undo:
            return
        dst, src = self.undo.pop()
        if dst.exists():
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(src))
        # step back to the frame that move belonged to
        self.i = max(0, self.imgs.index(src))
        for n in self.counts:
            if dst.parent.name == n:
                self.counts[n] -= 1
        self.show()

    def on_key(self, ev):
        k = (ev.keysym or '').lower()
        ch = (ev.char or '').lower()
        if k in ('q', 'escape'):
            print(self.tally())
            self.root.destroy()
            return
        if k in ('left', 'u'):
            return self.do_undo()
        if k in ('space', 'right'):
            self.i += 1
            return self.show()
        if self.i >= len(self.imgs):
            return
        if ch == 'x':
            return self.move_to('_rejected')
        for key, name in self.buckets:
            if ch == key:
                return self.move_to(name)


class Grid:
    """A page of thumbnails: click the bad ones, one keypress files them all.

    Same moves, same undo log and same buckets as the single-frame mode - only
    the number of frames on screen differs. Culling a 130-frame pool one image
    at a time is 130 decisions; here it is five or six.
    """

    def __init__(self, root, imgs, buckets, out_root, per_page, cols, thumb,
                 boxes, char=None):
        self.root, self.imgs, self.buckets = root, imgs, buckets
        self.out_root, self.thumb, self.boxes = out_root, thumb, boxes
        self.char = char
        self.per_page, self.cols = per_page, cols
        self.page = 0
        self.sel = set()
        self.undo = []            # list of batches: [(dst, src), ...]
        self.counts = {n: 0 for _, n in buckets}
        self.counts['_rejected'] = 0

        self.wrap = tk.Frame(root, bg='#111')
        self.wrap.pack(fill='both', expand=True)
        self.status = tk.Label(root, anchor='w', font=('Consolas', 11),
                               bg='#111', fg='#ddd')
        self.status.pack(fill='x')
        keys = '   '.join('[%s] %s' % (k, n) for k, n in buckets)
        tk.Label(root, anchor='w', font=('Consolas', 10), bg='#111', fg='#888',
                 text='click select   [a] all   ' + keys +
                      '   [x] reject   [space] next page   [u] undo   [q] quit'
                 ).pack(fill='x')

        root.bind('<Key>', self.on_key)
        self.show()

    # ---- display -------------------------------------------------------
    def page_imgs(self):
        lo = self.page * self.per_page
        return self.imgs[lo:lo + self.per_page]

    def frame_boxes(self, name):
        """The biggest box per character, not every box.

        The mining pass ran YOLO-World at conf 0.01 over seven noun classes
        with no cross-class NMS, so one frame carries up to twenty boxes that
        are mostly the same animal counted again. Drawing them all hides the
        one thing this overlay is for: is the character here, and is anything
        else bigger than it.
        """
        best = {}
        for b in self.boxes.get(name, []):
            c = b['char']
            if c not in best or b.get('rel_h', 0) > best[c].get('rel_h', 0):
                best[c] = b
        # the focus character last, so it is drawn on top of the others
        return sorted(best.values(), key=lambda b: b['char'] == self.char)

    def thumbnail(self, p):
        im = Image.open(p).convert('RGB')
        d = ImageDraw.Draw(im)
        for b in self.frame_boxes(p.name):
            x1, y1, x2, y2 = b['bbox']
            mine = b['char'] == self.char
            colour = (80, 230, 120) if mine else (255, 110, 90)
            d.rectangle([x1, y1, x2, y2], outline=colour,
                        width=max(2, im.size[0] // (150 if mine else 300)))
            d.text((x1 + 4, y1 + 2), '%s %.2f' % (b['char'], b.get('rel_h', 0)),
                   fill=colour)
        w, h = im.size
        sc = min(self.thumb / max(w, h), 1.0)
        return im.resize((max(1, int(w * sc)), max(1, int(h * sc))),
                         Image.LANCZOS)

    def show(self):
        for w in self.wrap.winfo_children():
            w.destroy()
        self.cells = {}
        self.refs = []
        page = self.page_imgs()
        if not page:
            self.status.config(text='done - %s' % self.tally())
            tk.Label(self.wrap, text='nothing left', bg='#111', fg='#ddd',
                     font=('Consolas', 14)).pack(expand=True)
            return
        for n, p in enumerate(page):
            r, c = divmod(n, self.cols)
            cell = tk.Frame(self.wrap, bg='#111', highlightthickness=3,
                            highlightbackground='#111')
            cell.grid(row=r, column=c, padx=2, pady=2)
            if p.exists():
                img = ImageTk.PhotoImage(self.thumbnail(p))
                self.refs.append(img)
                lab = tk.Label(cell, image=img, bg='#111')
            else:
                lab = tk.Label(cell, text='(moved)', width=18, height=6,
                               bg='#222', fg='#666')
            lab.pack()
            tk.Label(cell, text=p.name[-22:], bg='#111', fg='#999',
                     font=('Consolas', 8)).pack()
            self.cells[p] = cell
            lab.bind('<Button-1>', lambda _e, q=p: self.toggle(q))
            self.paint(p)
        self.update_status()

    def paint(self, p):
        on = p in self.sel
        self.cells[p].config(highlightbackground='#ff4040' if on else '#111',
                             bg='#3a1111' if on else '#111')

    def toggle(self, p):
        self.sel.symmetric_difference_update({p})
        self.paint(p)
        self.update_status()

    def update_status(self):
        pages = (len(self.imgs) + self.per_page - 1) // self.per_page
        self.status.config(text='page %d/%d   %d selected   |   %s'
                           % (self.page + 1, pages, len(self.sel),
                              self.tally() or 'nothing filed yet'))

    def tally(self):
        return '  '.join('%s %d' % (n, c) for n, c in self.counts.items() if c)

    # ---- actions -------------------------------------------------------
    def file_selected(self, folder):
        if not self.sel:
            return
        d = self.out_root / folder
        d.mkdir(parents=True, exist_ok=True)
        batch = []
        for p in sorted(self.sel):
            if not p.exists():
                continue
            dst = d / p.name
            shutil.move(str(p), str(dst))
            batch.append((dst, p))
        self.counts[folder] = self.counts.get(folder, 0) + len(batch)
        self.undo.append(batch)
        self.sel.clear()
        self.page += 1
        self.show()

    def do_undo(self):
        if not self.undo:
            return
        batch = self.undo.pop()
        for dst, src in batch:
            if dst.exists():
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dst), str(src))
            self.counts[dst.parent.name] -= 1
        if batch:
            self.page = self.imgs.index(batch[0][1]) // self.per_page
        self.sel.clear()
        self.show()

    def on_key(self, ev):
        k = (ev.keysym or '').lower()
        ch = (ev.char or '').lower()
        if k in ('q', 'escape'):
            print(self.tally())
            self.root.destroy()
            return
        if k in ('left', 'u'):
            return self.do_undo()
        if k in ('space', 'right'):
            self.sel.clear()
            self.page += 1
            return self.show()
        if ch == 'a':
            self.sel = {p for p in self.page_imgs() if p.exists()}
            for p in self.page_imgs():
                self.paint(p)
            return self.update_status()
        if ch == 'x':
            return self.file_selected('_rejected')
        for key, name in self.buckets:
            if ch == key:
                return self.file_selected(name)


def raise_window(root):
    """Maximised and raised once, in both modes.

    A window opening small behind the editor looks exactly like a tool that
    failed to start, and the process exits 0 either way, so there is nothing
    to diagnose afterwards. -topmost is dropped straight away so it does not
    sit over everything else for the rest of the session.
    """
    root.state('zoomed')
    root.attributes('-topmost', True)
    root.after(400, lambda: root.attributes('-topmost', False))
    root.focus_force()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', nargs='+', required=True, help='folders to sort')
    ap.add_argument('--to', nargs='+', default=[], metavar='KEY:FOLDER',
                    help='e.g. 1:mickey_mouse 2:minnie_mouse. Omit it to only '
                         'cull: [x] rejects, everything else stays put')
    ap.add_argument('--out', default=None,
                    help='where the folders go (default: beside the first --dir)')
    ap.add_argument('--max-side', type=int, default=900)
    ap.add_argument('--grid', type=int, default=0, metavar='N',
                    help='show N thumbnails a page instead of one frame; '
                         'click the bad ones, then press a bucket key')
    ap.add_argument('--cols', type=int, default=0,
                    help='columns in --grid mode (default: fit the screen)')
    ap.add_argument('--thumb', type=int, default=300,
                    help='thumbnail size in --grid mode')
    ap.add_argument('--char', default=None,
                    help='which character this pool is, for --boxes: its box '
                         'is drawn green and the others red. Default: the '
                         '--dir name without _frames / _eval')
    ap.add_argument('--boxes', default=None, metavar='JSON',
                    help='draw the mined detector box over each thumbnail, '
                         'e.g. data/frame_boxes.json. A hint from mining, not '
                         'ground truth; frames it does not cover draw plain')
    a = ap.parse_args()

    buckets = parse_to(a.to)
    imgs = sorted(p for d in a.dir for p in Path(d).glob('*.jpg'))
    if not imgs:
        raise SystemExit('no .jpg in %s' % ', '.join(a.dir))
    out_root = Path(a.out) if a.out else Path(a.dir[0]).parent

    print('%d frames -> %s' % (len(imgs), out_root))
    for k, n in buckets:
        print('  [%s] %s' % (k, n))

    root = tk.Tk()
    root.title('triage - %d frames' % len(imgs))
    root.configure(bg='#111')
    if a.grid:
        boxes = {}
        if a.boxes:
            boxes = json.loads(Path(a.boxes).read_text(encoding='utf-8'))
            have = sum(1 for p in imgs if p.name in boxes)
            print('  boxes for %d/%d frames' % (have, len(imgs)))
        char = a.char
        if char is None:
            stem = Path(a.dir[0]).name
            for suffix in ('_frames', '_eval', '_pool'):
                if stem.endswith(suffix):
                    char = stem[:-len(suffix)]
                    break
        if boxes and char:
            print('  focus character: %s (green)' % char)
        cols = a.cols or max(1, (root.winfo_screenwidth() - 40) //
                             (a.thumb + 12))
        Grid(root, imgs, buckets, out_root, a.grid, cols, a.thumb, boxes, char)
    else:
        Triage(root, imgs, buckets, out_root, a.max_side)
    raise_window(root)
    root.mainloop()


if __name__ == '__main__':
    main()
