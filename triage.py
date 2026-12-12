"""Sort frames into folders by hand, one keypress each.

CLIP gets Mickey and Minnie wrong often enough that its split is a starting
order, not an answer, and dragging files in a file manager is both slow and
silently lossy. This shows one frame at a time and files it on a keypress.

    python triage.py --dir data/mm_split/mickey_mouse \
        --to 1:mickey_mouse 2:minnie_mouse --out data/mm_final

    python triage.py --dir data/mm_pool --to m:mickey_mouse n:minnie_mouse b:both

Keys
    the keys you defined   file it there
    x                      reject  -> <out>/_rejected/
    space / right          skip, decide later
    left / u               UNDO the last move
    q / Esc                quit (nothing is lost; rerun to carry on)

Every action is a move, never a copy or a delete, and the undo log makes the
last one reversible. Rerunning skips whatever has already left the source
folder, so a session can be stopped at any point.

The destinations are arguments, so this is not a Mickey tool: any character,
any number of buckets, is one command.
"""
import argparse
import shutil
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', nargs='+', required=True, help='folders to sort')
    ap.add_argument('--to', nargs='+', required=True, metavar='KEY:FOLDER',
                    help='e.g. 1:mickey_mouse 2:minnie_mouse')
    ap.add_argument('--out', default=None,
                    help='where the folders go (default: beside the first --dir)')
    ap.add_argument('--max-side', type=int, default=900)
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
    Triage(root, imgs, buckets, out_root, a.max_side)
    root.mainloop()


if __name__ == '__main__':
    main()
