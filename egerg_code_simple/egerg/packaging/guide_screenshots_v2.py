"""Screenshots of ERG Cleaner for the user guide (egerg/packaging/guide/img/).

Opens a recording, then captures the window, the step cards, the period list, every tab, the two
"Check ..." views of the Recording tab (the second rhythm's with the muscle bursts ticked), the
second rhythm's and the fast train's average beat on the Average tab, and the settings dialog.

Run from the repository root, with the screen unlocked (the window pops up for ~45 s); needs
Pillow (pip install pillow) and a real recording:
    python egerg/packaging/guide_screenshots_v2.py <recording.csv>
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath("egerg"))
import tkinter as tk
from PIL import ImageGrab

import app_simple as S

OUT = os.path.join("egerg", "packaging", "guide", "img")
os.makedirs(OUT, exist_ok=True)
RECORDING = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    "..", "data", "egerg", "mdx5Cv_710", "saw4Hzlow_s1_c1_5cv710.csv")

root = tk.Tk()
app = S.SimpleApp(root)
root.geometry("1500x900+10+10")
root.attributes("-topmost", True)


def pump(seconds=0.6):
    end = time.time() + seconds
    while time.time() < end:
        root.update()


def grab(widget, name, pad=0):
    pump(0.4)
    x, y = widget.winfo_rootx() - pad, widget.winfo_rooty() - pad
    image = ImageGrab.grab(bbox=(x, y, x + widget.winfo_width() + 2 * pad,
                                 y + widget.winfo_height() + 2 * pad), all_screens=True)
    image.save(os.path.join(OUT, name + ".png"))
    print("saved", name, image.size)


def show_tab(tab):
    app._dirty.add(tab)
    app.tabs.select(S.TABS.index(tab))
    pump(0.5)
    app.redraw(tab)          # also when the tab was already selected (no tab-change event then)
    pump(1.0)


pump(1.0)
grab(root, "00_start")
app.load(os.path.abspath(RECORDING))
pump(1.5)
app.view_start = 20.0
app.redraw("Recording")
grab(root, "01_main")

grab(app.table.master.master.master, "03_periods")
# the three step cards in full: the window made tall and the divider moved down for the shot
root.geometry("1500x1060+10+0")
pump(0.8)
app.left_panes.sashpos(0, app.controls_area.inner.winfo_reqheight() + 4)
pump(0.8)
grab(app.controls_area.inner, "02_steps")
root.geometry("1500x900+10+10")
pump(0.8)
app.left_panes.sashpos(0, max(app.left_panes.winfo_height() - 260, 200))

for tab, name, setup in (("Average", "04_average", None),
                         ("Cycles", "05_cycles", None),
                         ("Heatmap", "06_heatmap",
                          lambda: (app.heat_band.set(S.HEAT_BANDS[1]),
                                   app.heat_source.set(S.HEAT_SOURCES[1]))),
                         ("Rhythms", "07_rhythms", None),
                         ("Frequency", "08_frequency", None),
                         ("Artifacts", "09_artifacts", None)):
    if setup:
        setup()
    show_tab(tab)
    grab(app.tabs, name)

# the Average tab: the second rhythm's and the fast train's average beat
for shown, name in ((S.AVERAGES[1], "13_average_rhythm"), (S.AVERAGES[2], "14_average_fast")):
    app.avg_show.set(shown)
    show_tab("Average")
    grab(app.tabs, name)
app.avg_show.set(S.AVERAGES[0])

# the Recording tab's two checking views; the second rhythm's with the muscle bursts ticked
app.burst_var.set(True)
app.on_burst_toggle()
pump(1.0)
for show, name in ((S.SHOW[2], "11_check_rhythm"), (S.SHOW[3], "12_check_fast")):
    app.show_var.set(show)
    app.view_start = 20.0
    show_tab("Recording")
    grab(app.tabs, name)
print("burst hint:", app.burst_text.get())
print("fast hint:", app.fast_text.get())
print("rhythm hint:", app.rhythm_text.get())
app.burst_var.set(False)
app.on_burst_toggle()
app.show_var.set(S.SHOW[0])


# the settings dialog: opened, captured, closed
def capture_dialog():
    dialogs = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)]
    if dialogs:
        dialogs[0].update()
        time.sleep(0.4)
        dialogs[0].update()
        grab(dialogs[0], "10_settings")
        dialogs[0].destroy()


root.after(900, capture_dialog)
S.ask_settings(root, app.acquisition, app.recording.name,
               'One light period is (sampling frequency / light frequency) samples. Change either '
               'if the file is wrong.')
root.destroy()
