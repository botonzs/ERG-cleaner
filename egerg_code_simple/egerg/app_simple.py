"""ERG Cleaner: cleans a mouse ERG recording, checks its periods and saves the average.

The workflow:
  1. the recording, cut at the stimulus clock (one light period per cycle),
  2. the second rhythm and the fast train taken out (chosen automatically, can be overridden),
  3. outlier periods flagged on the signal model (residual + shape by default), optional
     masking of short artifacts,
  4. the periods reviewed (click to reject / keep) and the average saved.

Run it with:  python egerg/app_simple.py
"""

import os
import sys
import tkinter as tk
from contextlib import contextmanager
from tkinter import filedialog, messagebox, ttk

import numpy as np
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import frequency_plot
from acquisition import Acquisition, from_metadata, suggestion_from_name
from artifact_plot import draw_artifacts
from epoching import average_cycle, extract_cycles
from emg_bursts import rhythm_bursts
from fast_train import choose_fast_train
from recording_io import read_metadata, read_recording, save_average, save_cycles
from residual_artifacts import cycle_view, detect_artifacts, masked_average
from residual_outliers import residual_period_outliers
from rhythm import (SPLIT_EDGES, choose_rhythm_pipeline, clock_component, clock_strength,
                    decompose, phase_beats, split_by_frequency)
from shape_outliers import combined_outliers, model_shape_outliers
from tracking import cut_at

APP_NAME = 'ERG Cleaner'

# ---------------------------------------------------------------------- look

BG = '#f3f5f9'          # window
CARD = '#ffffff'        # cards and plots
BORDER = '#dde2ea'
TEXT = '#1f2937'
MUTED = '#6b7280'
ACCENT = '#2563eb'
ACCENT_DARK = '#1d4ed8'
HEADER = '#1e293b'
GOOD = '#15803d'
WARN = '#b45309'
BAD = '#dc2626'
BLUE, ORANGE, GREEN, PURPLE, GREY = '#2563eb', '#ea580c', '#16a34a', '#7c3aed', '#9ca3af'
FONT = 'Segoe UI'


def apply_theme(root):
    """A light, flat ttk theme and a matching matplotlib style."""
    root.configure(background=BG)
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('.', background=BG, foreground=TEXT, font=(FONT, 10), bordercolor=BORDER,
                    lightcolor=BORDER, darkcolor=BORDER, troughcolor='#e5e9f0',
                    focuscolor=ACCENT, selectbackground=ACCENT, selectforeground='white')
    style.configure('TFrame', background=BG)
    style.configure('Card.TFrame', background=CARD)
    for name, colour, font in (('Card.TLabel', TEXT, (FONT, 10)),
                               ('Muted.TLabel', MUTED, (FONT, 9)),
                               ('Value.TLabel', TEXT, (FONT, 11, 'bold')),
                               ('Title.TLabel', TEXT, (FONT, 11, 'bold')),
                               ('Good.TLabel', GOOD, (FONT, 9)),
                               ('Warn.TLabel', WARN, (FONT, 9))):
        style.configure(name, background=CARD, foreground=colour, font=font)
    style.configure('Step.TLabel', background=ACCENT, foreground='white', font=(FONT, 9, 'bold'),
                    anchor='center', padding=(6, 1))
    style.configure('Card.TCheckbutton', background=CARD, font=(FONT, 10))
    style.map('Card.TCheckbutton', background=[('active', CARD)])
    style.configure('TButton', background='#eef1f6', padding=(10, 5), relief='flat',
                    font=(FONT, 10))
    style.map('TButton', background=[('pressed', '#dfe5ee'), ('active', '#e5eaf2')])
    style.configure('Accent.TButton', background=ACCENT, foreground='white', padding=(12, 7),
                    font=(FONT, 10, 'bold'), bordercolor=ACCENT)
    style.map('Accent.TButton', background=[('disabled', '#9db6ef'), ('pressed', ACCENT_DARK),
                                            ('active', ACCENT_DARK)],
              foreground=[('disabled', '#eef2ff')])
    style.configure('Header.TButton', background='#334155', foreground='white', padding=(12, 6),
                    font=(FONT, 10, 'bold'), bordercolor='#334155')
    style.map('Header.TButton', background=[('pressed', '#0f172a'), ('active', '#475569')])
    style.configure('TCombobox', fieldbackground='white', background='white', padding=4,
                    arrowsize=14)
    style.map('TCombobox', fieldbackground=[('readonly', 'white')],
              selectbackground=[('readonly', 'white')], selectforeground=[('readonly', TEXT)])
    style.configure('Horizontal.TScale', background=CARD)
    style.configure('TNotebook', background=BG, borderwidth=0, tabmargins=(0, 4, 0, 0))
    style.configure('TNotebook.Tab', padding=(16, 7), font=(FONT, 10), background='#e6eaf1',
                    foreground=MUTED, borderwidth=0)
    style.map('TNotebook.Tab', background=[('selected', CARD)],
              foreground=[('selected', TEXT)], expand=[('selected', (0, 2, 0, 0))])
    style.configure('Treeview', background=CARD, fieldbackground=CARD, rowheight=24,
                    font=(FONT, 9), borderwidth=0)
    style.configure('Treeview.Heading', background='#eef1f6', font=(FONT, 9, 'bold'),
                    relief='flat', padding=(4, 4))
    style.map('Treeview', background=[('selected', '#dbeafe')], foreground=[('selected', TEXT)])
    style.configure('Status.TLabel', background='#e8ecf2', foreground=MUTED, padding=(10, 4),
                    font=(FONT, 9))
    style.configure('Toolbar.TFrame', background=CARD)
    style.configure('Toolbar.TLabel', background=CARD, foreground=MUTED, font=(FONT, 9))
    style.configure('Toolbar.TRadiobutton', background=CARD, font=(FONT, 9))
    style.map('Toolbar.TRadiobutton', background=[('active', CARD)])

    plt.rcParams.update({
        'font.family': [FONT, 'DejaVu Sans'], 'font.size': 9,
        'figure.facecolor': CARD, 'axes.facecolor': CARD,
        'axes.edgecolor': '#c4cad4', 'axes.labelcolor': '#374151',
        'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.titlecolor': TEXT, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': '#eceff4', 'grid.linewidth': 0.8,
        'xtick.color': '#6b7280', 'ytick.color': '#6b7280',
        'legend.frameon': False, 'legend.fontsize': 8,
        'lines.solid_capstyle': 'round',
    })


@contextmanager
def busy(app, message):
    """Shows a message and the busy cursor while something slow runs."""
    previous = app.status_var.get()
    app.status_var.set(message)
    app.root.configure(cursor='watch')
    app.root.update_idletasks()
    try:
        yield
    finally:
        app.root.configure(cursor='')
        if app.status_var.get() == message:
            app.status_var.set(previous)


def ask_settings(root, acquisition, name, message):
    """Asks for the sampling and the light frequency, prefilled with what is known. Returns a new
    Acquisition, or None when cancelled."""
    dialog = tk.Toplevel(root)
    dialog.title('Recording settings')
    dialog.configure(background=CARD)
    dialog.transient(root)
    dialog.resizable(False, False)
    frame = ttk.Frame(dialog, style='Card.TFrame', padding=18)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='Recording settings', style='Title.TLabel').grid(
        row=0, column=0, columnspan=3, sticky='w')
    ttk.Label(frame, text=message, style='Muted.TLabel', wraplength=440).grid(
        row=1, column=0, columnspan=3, sticky='w', pady=(4, 12))
    suggested = None if acquisition.stimulus_hz else suggestion_from_name(name)
    rows = (('Sampling frequency (Hz)', acquisition.fs, acquisition.fs_source),
            ('Light (stimulus) frequency (Hz)', acquisition.stimulus_hz or suggested,
             acquisition.stimulus_source or
             ('suggested by the file name, please check' if suggested else 'not in the file')))
    values = []
    for row, (label, value, note) in enumerate(rows, start=2):
        ttk.Label(frame, text=label, style='Card.TLabel').grid(row=row, column=0, sticky='w')
        var = tk.StringVar(value='' if not value else f'{value:g}')
        ttk.Entry(frame, textvariable=var, width=10).grid(row=row, column=1, padx=8, pady=3)
        ttk.Label(frame, text=note or 'not in the file', style='Muted.TLabel',
                  wraplength=220).grid(row=row, column=2, sticky='w')
        values.append(var)
    result = {}

    def accept():
        try:
            fs, light = (float(v.get().replace(',', '.')) for v in values)
        except ValueError:
            messagebox.showerror('Recording settings', 'Both values must be numbers.',
                                 parent=dialog)
            return
        if fs <= 0 or light <= 0 or fs < 4 * light:
            messagebox.showerror('Recording settings', 'Both must be positive, and one light '
                                 'period must hold at least four samples.', parent=dialog)
            return
        given = 'given by the user'
        result['value'] = Acquisition(
            fs=fs, fs_source=acquisition.fs_source if fs == acquisition.fs else given,
            stimulus_hz=light,
            stimulus_source=(acquisition.stimulus_source if light == acquisition.stimulus_hz
                             else given))
        dialog.destroy()

    buttons = ttk.Frame(frame, style='Card.TFrame')
    buttons.grid(row=4, column=0, columnspan=3, sticky='e', pady=(16, 0))
    ttk.Button(buttons, text='Cancel', command=dialog.destroy).pack(side='right')
    ttk.Button(buttons, text='OK', style='Accent.TButton', command=accept).pack(side='right',
                                                                               padx=6)
    dialog.bind('<Return>', lambda e: accept())
    dialog.bind('<Escape>', lambda e: dialog.destroy())
    dialog.grab_set()
    root.wait_window(dialog)
    return result.get('value')


def _number(value, digits=4):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, digits) if np.isfinite(value) else None


# ------------------------------------------------------------------ widgets

class ScrollArea(ttk.Frame):
    """A vertically scrolling area; put widgets into .inner. The wheel scrolls it while the
    pointer is over it."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.canvas = tk.Canvas(self, highlightthickness=0, background=BG, borderwidth=0)
        bar = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set)
        bar.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.inner = ttk.Frame(self.canvas)
        window = self.canvas.create_window((0, 0), window=self.inner, anchor='nw')
        self.inner.bind('<Configure>', lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>', lambda e: self.canvas.itemconfigure(window, width=e.width))
        self.bind('<Enter>', lambda e: self.canvas.bind_all('<MouseWheel>', self._wheel))
        self.bind('<Leave>', lambda e: self.canvas.unbind_all('<MouseWheel>'))

    def _wheel(self, event):
        if self.inner.winfo_height() > self.canvas.winfo_height():
            self.canvas.yview_scroll(int(-event.delta / 120), 'units')


def card(master, step, title):
    """A white card with a numbered title; returns the frame to fill."""
    outer = tk.Frame(master, background=CARD, highlightbackground=BORDER, highlightthickness=1)
    outer.pack(fill='x', pady=(0, 10))
    head = ttk.Frame(outer, style='Card.TFrame', padding=(12, 10, 12, 0))
    head.pack(fill='x')
    if step:
        ttk.Label(head, text=str(step), style='Step.TLabel').pack(side='left', padx=(0, 8))
    ttk.Label(head, text=title, style='Title.TLabel').pack(side='left')
    body = ttk.Frame(outer, style='Card.TFrame', padding=(12, 8, 12, 12))
    body.pack(fill='both', expand=True)
    return body


def empty_figure(fig, text):
    fig.clear()
    fig.text(0.5, 0.5, text, ha='center', va='center', fontsize=12, color=MUTED)


# --------------------------------------------------------------------- app

RHYTHM_MODES = {
    'auto': 'Automatic (recommended)',
    'keep': 'Keep it in the recording',
    'model': 'Remove it beat by beat',
    'frequency': 'Remove everything below the light frequency',
}
DETECTORS = {
    'combined': 'Unexplained part + form and size (recommended)',
    'residual': 'Unexplained part only',
    'shape': 'Form and size only',
}
DETECTOR_HELP = {
    'combined': 'Flags a period when too much of it is unexplained by the model, or when its '
                'form or size differs from the usual.',
    'residual': 'Flags a period when too much of it is unexplained by the model (spikes, steps, '
                'movement).',
    'shape': 'Flags a period whose form or size differs from the usual (e.g. a signal dropout).',
}
SHOW = ('Recording and model', 'Recording without the two rhythms',
        'Check the second rhythm and its model', 'Check the fast train and its model')
AVERAGES = ('ERG average (the response to the light)', 'Second rhythm: its average beat',
            'Fast train: its average beat')
BURST_HINT = ('Short bursts of fast (105–295 Hz) activity that come at one point of every beat '
              'of the second rhythm, like muscle activity. When ticked they are counted with the '
              'second rhythm; this does not change the a- and b-waves.')
TABS = ('Recording', 'Average', 'Cycles', 'Heatmap', 'Rhythms', 'Frequency', 'Artifacts')
# The Heatmap tab: the whole band, or 30-300 Hz (zero-phase 4th-order Butterworth), where the
# sharp events of the fast train draw slanted lines; the periods as cleaned,
# or the original recording cut at the same places
HEAT_BANDS = ('Whole signal', '30–300 Hz (sharp events)')
HEAT_SOURCES = ('After the clean-up', 'Original recording')
HEAT_BAND_HZ = (30.0, 300.0)


class SimpleApp:
    def __init__(self, root):
        self.root = root
        root.title(APP_NAME)
        root.protocol('WM_DELETE_WINDOW', self.close)
        # fits the screen it opens on, up to 1500 x 940
        width = min(1500, root.winfo_screenwidth() - 40)
        height = min(940, root.winfo_screenheight() - 80)
        root.geometry(f'{width}x{height}+20+10')
        root.minsize(1000, 620)
        apply_theme(root)

        self.recording = None
        self.acquisition = None
        self.period = None             # one light period in samples
        self.clock_ratio = None
        self.choice = None             # rhythm.choose_rhythm_pipeline()
        self._parts = {}               # decomposition per method
        self._fast = {}                # (check, model) per decomposition method
        self._fast_user = False        # the fast-train switch was set by hand
        self._bursts = None            # (key, emg_bursts.rhythm_bursts result)
        self._fast_trace = None        # (key, what is left above 15 Hz) for checking the fast train
        self._artifacts = None         # (method, fast on, bursts on, result)
        self.cycles = None
        self.starts = None
        self.result = None
        self.rejected = set()
        self.view_start = 0.0
        self.rhythm_from = 0.0
        self.freq_start = 0.0
        self._dirty = set(TABS)
        self._fq_twin = None

        self._build()
        self.refresh()

    def close(self):
        """The window's close button. The figures come from plt.figure(), and with TkAgg every
        one of them also opens a hidden Tk window of its own; mainloop runs while any Tk window
        lives, so they are closed first; otherwise the program would keep running unseen."""
        plt.close('all')
        self.root.quit()
        self.root.destroy()

    # ================================================================== UI

    def _build(self):
        header = tk.Frame(self.root, background=HEADER)
        header.pack(fill='x')
        tk.Label(header, text=APP_NAME, background=HEADER, foreground='white',
                 font=(FONT, 15, 'bold')).pack(side='left', padx=(18, 10), pady=10)
        tk.Label(header, text='mouse ERG: clean the recording, check the periods, save the average',
                 background=HEADER, foreground='#94a3b8', font=(FONT, 10)).pack(side='left')
        ttk.Button(header, text='Open recording…', style='Header.TButton',
                   command=self.open_file).pack(side='right', padx=18)

        # packed before the body, so the body cannot take its room
        self.status_var = tk.StringVar(value='Open a recording to begin (button at the top right).')
        ttk.Label(self.root, textvariable=self.status_var, style='Status.TLabel').pack(
            fill='x', side='bottom', pady=(10, 0))

        body = ttk.Frame(self.root, padding=(12, 12, 12, 0))
        body.pack(fill='both', expand=True)
        left = ttk.Frame(body, width=400)
        left.pack(side='left', fill='y', padx=(0, 12))
        left.pack_propagate(False)
        self._build_sidebar(left)
        right = ttk.Frame(body)
        right.pack(side='left', fill='both', expand=True)
        self._build_tabs(right)

    def _build_sidebar(self, left):
        save = ttk.Button(left, text='Save average and cycles…', style='Accent.TButton',
                          command=self.save)
        save.pack(side='bottom', fill='x', pady=(10, 0))
        self.save_button = save
        panes = ttk.PanedWindow(left, orient='vertical')
        panes.pack(side='top', fill='both', expand=True)
        scroll = ScrollArea(panes)
        panes.add(scroll, weight=3)
        area = scroll.inner
        hint = dict(style='Muted.TLabel', wraplength=340, justify='left')

        # 1. recording
        box = card(area, 1, 'Recording')
        self.file_var = tk.StringVar(value='No recording open')
        ttk.Label(box, textvariable=self.file_var, style='Value.TLabel', wraplength=340).pack(
            anchor='w')
        self.info_var = tk.StringVar(value='Open a CSV recording with the button at the top.')
        ttk.Label(box, textvariable=self.info_var, **hint).pack(anchor='w', pady=(2, 0))
        self.clock_label = ttk.Label(box, text='', style='Good.TLabel', wraplength=340)
        self.clock_label.pack(anchor='w', pady=(2, 0))
        ttk.Button(box, text='Sampling and light frequency…', command=self.change_settings).pack(
            anchor='w', pady=(8, 0))

        # 2. the two rhythms
        box = card(area, 2, 'Remove the rhythms that are not the ERG')
        ttk.Label(box, text='Second rhythm (slow, its own rate)', style='Card.TLabel').pack(
            anchor='w')
        self.rhythm_var = tk.StringVar(value=RHYTHM_MODES['auto'])
        self.rhythm_box = ttk.Combobox(box, textvariable=self.rhythm_var, state='readonly',
                                       values=list(RHYTHM_MODES.values()))
        self.rhythm_box.pack(fill='x', pady=(4, 2))
        self.rhythm_box.bind('<<ComboboxSelected>>', lambda e: self.on_rhythm_mode())
        self.rhythm_text = tk.StringVar(value='')
        ttk.Label(box, textvariable=self.rhythm_text, **hint).pack(anchor='w')
        ttk.Separator(box).pack(fill='x', pady=10)
        self.fast_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text='Remove the fast train of sharp events',
                        style='Card.TCheckbutton', variable=self.fast_var,
                        command=self.on_fast_toggle).pack(anchor='w')
        self.fast_text = tk.StringVar(value='')
        ttk.Label(box, textvariable=self.fast_text, **hint).pack(anchor='w', pady=(2, 0))
        ttk.Separator(box).pack(fill='x', pady=10)
        self.burst_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text='Count the muscle bursts with the second rhythm',
                        style='Card.TCheckbutton', variable=self.burst_var,
                        command=self.on_burst_toggle).pack(anchor='w')
        self.burst_text = tk.StringVar(value=BURST_HINT)
        ttk.Label(box, textvariable=self.burst_text, **hint).pack(anchor='w', pady=(2, 0))

        # 3. outlier periods
        box = card(area, 3, 'Find outlier periods')
        self.detector_var = tk.StringVar(value=DETECTORS['combined'])
        detector = ttk.Combobox(box, textvariable=self.detector_var, state='readonly',
                                values=list(DETECTORS.values()))
        detector.pack(fill='x')
        detector.bind('<<ComboboxSelected>>', lambda e: self.on_detector())
        self.detector_help = tk.StringVar(value=DETECTOR_HELP['combined'])
        ttk.Label(box, textvariable=self.detector_help, **hint).pack(anchor='w', pady=(4, 8))
        row = ttk.Frame(box, style='Card.TFrame')
        row.pack(fill='x')
        ttk.Label(row, text='Threshold', style='Card.TLabel').pack(side='left')
        self.knob_text = tk.StringVar(value='4.0')
        ttk.Label(row, textvariable=self.knob_text, style='Value.TLabel').pack(side='right')
        self.knob_var = tk.DoubleVar(value=4.0)
        knob = ttk.Scale(box, from_=2.0, to=12.0, variable=self.knob_var,
                         command=lambda v: self.knob_text.set(f'{float(v):.1f}'))
        knob.pack(fill='x', pady=(2, 0))
        knob.bind('<ButtonRelease-1>', lambda e: self.run_detector())
        ends = ttk.Frame(box, style='Card.TFrame')
        ends.pack(fill='x')
        ttk.Label(ends, text='flags more', style='Muted.TLabel').pack(side='left')
        ttk.Label(ends, text='flags fewer', style='Muted.TLabel').pack(side='right')
        ttk.Separator(box).pack(fill='x', pady=10)
        self.mask_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text='Also mask short artifacts inside periods',
                        style='Card.TCheckbutton', variable=self.mask_var,
                        command=self.on_mask_toggle).pack(anchor='w')
        self.mask_text = tk.StringVar(value='The masked samples are left out of the average; '
                                            'the periods are kept.')
        ttk.Label(box, textvariable=self.mask_text, **hint).pack(anchor='w', pady=(2, 0))

        # 4. the periods
        outer = tk.Frame(panes, background=CARD, highlightbackground=BORDER, highlightthickness=1)
        panes.add(outer, weight=2)
        head = ttk.Frame(outer, style='Card.TFrame', padding=(12, 10, 12, 0))
        head.pack(fill='x')
        ttk.Label(head, text='4', style='Step.TLabel').pack(side='left', padx=(0, 8))
        ttk.Label(head, text='Periods', style='Title.TLabel').pack(side='left')
        self.count_var = tk.StringVar(value='')
        ttk.Label(head, textvariable=self.count_var, style='Muted.TLabel').pack(side='right')
        body = ttk.Frame(outer, style='Card.TFrame', padding=(12, 6, 12, 12))
        body.pack(fill='both', expand=True)
        ttk.Label(body, text='Click a row, or a period in the Recording tab, to reject it or keep '
                             'it again.', **hint).pack(anchor='w')
        buttons = ttk.Frame(body, style='Card.TFrame')
        buttons.pack(fill='x', pady=6)
        ttk.Button(buttons, text='Use automatic flags', command=self.use_auto).pack(side='left')
        ttk.Button(buttons, text='Keep all', command=self.keep_all).pack(side='left', padx=6)
        holder = ttk.Frame(body, style='Card.TFrame')
        holder.pack(fill='both', expand=True)
        columns = ('period', 'status', 'score', 'why')
        self.table = ttk.Treeview(holder, columns=columns, show='headings', selectmode='none',
                                  height=6)
        for name, text, width, anchor in (('period', 'Period', 56, 'e'),
                                          ('status', 'Status', 76, 'w'),
                                          ('score', 'Score', 52, 'e'),
                                          ('why', 'Why it stands out', 160, 'w')):
            self.table.heading(name, text=text, command=lambda n=name: self.sort_table(n))
            self.table.column(name, width=width, anchor=anchor, stretch=(name == 'why'))
        self.table.tag_configure('rejected', background='#fde8e8', foreground='#991b1b')
        self.table.tag_configure('flagged', background='#fff7e6')
        bar = ttk.Scrollbar(holder, orient='vertical', command=self.table.yview)
        self.table.configure(yscrollcommand=bar.set)
        bar.pack(side='right', fill='y')
        self.table.pack(side='left', fill='both', expand=True)
        self.table.bind('<ButtonRelease-1>', self.on_table_click)
        self.table.bind('<space>', self.on_table_key)
        self.sort_key = 'period'
        self.left_panes, self.controls_area = panes, scroll
        # the periods get about 260 px (at least ~5 rows), the steps above them the rest
        self.root.after(300, lambda: panes.sashpos(0, max(panes.winfo_height() - 260, 200)))

    def _build_tabs(self, right):
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill='both', expand=True)
        self.tabs.bind('<<NotebookTabChanged>>', lambda e: self.refresh())
        self.frames, self.figures, self.canvases = {}, {}, {}
        for name in TABS:
            frame = ttk.Frame(self.tabs, style='Card.TFrame')
            self.tabs.add(frame, text=name)
            self.frames[name] = frame

        # Recording: window, what to show, scrollbar
        bar = self._toolbar('Recording')
        ttk.Label(bar, text='Window (s)', style='Toolbar.TLabel').pack(side='left')
        self.width_var = tk.StringVar(value='3')
        width = ttk.Combobox(bar, textvariable=self.width_var, width=4, state='readonly',
                             values=['1', '2', '3', '5', '10', '20'])
        width.pack(side='left', padx=(4, 14))
        width.bind('<<ComboboxSelected>>', lambda e: self.redraw('Recording'))
        ttk.Label(bar, text='Show', style='Toolbar.TLabel').pack(side='left')
        self.show_var = tk.StringVar(value=SHOW[0])
        show = ttk.Combobox(bar, textvariable=self.show_var, width=38, state='readonly',
                            values=list(SHOW))
        show.pack(side='left', padx=4)
        show.bind('<<ComboboxSelected>>', lambda e: self.redraw('Recording'))
        ttk.Label(bar, text='Click a period to reject or keep it · mouse wheel or the bottom strip '
                            'to move', style='Toolbar.TLabel').pack(side='right')
        self.rec_scroll = ttk.Scrollbar(self.frames['Recording'], orient='horizontal',
                                        command=self.on_rec_scroll)
        self.rec_scroll.pack(side='bottom', fill='x', padx=8, pady=(0, 6))
        canvas = self._figure('Recording', (9, 7))
        canvas.mpl_connect('button_press_event', self.on_rec_click)
        canvas.mpl_connect('scroll_event', self.on_rec_wheel)

        bar = self._toolbar('Average')
        ttk.Label(bar, text='Show', style='Toolbar.TLabel').pack(side='left')
        self.avg_show = tk.StringVar(value=AVERAGES[0])
        box = ttk.Combobox(bar, textvariable=self.avg_show, width=40, state='readonly',
                           values=list(AVERAGES))
        box.pack(side='left', padx=4)
        box.bind('<<ComboboxSelected>>', lambda e: self.redraw('Average'))
        ttk.Label(bar, text='Grey: 40 single periods or beats · shaded: ± standard error of the mean',
                  style='Toolbar.TLabel').pack(side='right')
        self._figure('Average', (9, 6))
        self._figure('Cycles', (9, 6))

        bar = self._toolbar('Heatmap')
        ttk.Label(bar, text='Band', style='Toolbar.TLabel').pack(side='left')
        self.heat_band = tk.StringVar(value=HEAT_BANDS[0])
        box = ttk.Combobox(bar, textvariable=self.heat_band, width=24, state='readonly',
                           values=list(HEAT_BANDS))
        box.pack(side='left', padx=(4, 14))
        box.bind('<<ComboboxSelected>>', lambda e: self.redraw('Heatmap'))
        ttk.Label(bar, text='Signal', style='Toolbar.TLabel').pack(side='left')
        self.heat_source = tk.StringVar(value=HEAT_SOURCES[0])
        box = ttk.Combobox(bar, textvariable=self.heat_source, width=20, state='readonly',
                           values=list(HEAT_SOURCES))
        box.pack(side='left', padx=4)
        box.bind('<<ComboboxSelected>>', lambda e: self.redraw('Heatmap'))
        ttk.Label(bar, text='Each row is one light period · something locked to the light draws '
                            'vertical lines, anything with its own rate slanted ones',
                  style='Toolbar.TLabel').pack(side='right')
        self._figure('Heatmap', (9, 6))
        self._heat_cache = None

        bar = self._toolbar('Rhythms')
        ttk.Label(bar, text='Show 3 s from', style='Toolbar.TLabel').pack(side='left')
        self.rhythm_slider = ttk.Scale(bar, from_=0.0, to=1.0, length=420,
                                       command=lambda v: self.rhythm_from_text.set(
                                           f'{float(v):.1f} s'))
        self.rhythm_slider.pack(side='left', padx=8)
        self.rhythm_slider.bind('<ButtonRelease-1>', lambda e: self.on_rhythm_slider())
        self.rhythm_from_text = tk.StringVar(value='0.0 s')
        ttk.Label(bar, textvariable=self.rhythm_from_text, style='Toolbar.TLabel').pack(
            side='left')
        self._figure('Rhythms', (9, 7))

        bar = self._toolbar('Frequency')
        ttk.Label(bar, text='Signal', style='Toolbar.TLabel').pack(side='left')
        self.freq_signal = tk.StringVar(value='recording')
        box = ttk.Combobox(bar, textvariable=self.freq_signal, width=24, state='readonly',
                           values=['recording', 'without the two rhythms', 'stimulus response',
                                   'second rhythm', 'fast train', 'unexplained part'])
        box.pack(side='left', padx=(4, 14))
        box.bind('<<ComboboxSelected>>', lambda e: self.redraw('Frequency'))
        ttk.Label(bar, text='Up to (Hz)', style='Toolbar.TLabel').pack(side='left')
        self.freq_max = tk.StringVar(value='60')
        box = ttk.Combobox(bar, textvariable=self.freq_max, width=5, state='readonly',
                           values=['20', '40', '60', '100', '150', '300'])
        box.pack(side='left', padx=(4, 14))
        box.bind('<<ComboboxSelected>>', lambda e: self.redraw('Frequency'))
        ttk.Label(bar, text='Wavelet', style='Toolbar.TLabel').pack(side='left')
        self.freq_mode = tk.StringVar(value='amplitude')
        for mode in ('amplitude', 'phase'):
            ttk.Radiobutton(bar, text=mode, value=mode, variable=self.freq_mode,
                            style='Toolbar.TRadiobutton',
                            command=lambda: self.redraw('Frequency')).pack(side='left', padx=2)
        self.freq_scroll = ttk.Scrollbar(self.frames['Frequency'], orient='horizontal',
                                         command=self.on_freq_scroll)
        self.freq_scroll.pack(side='bottom', fill='x', padx=8, pady=(0, 6))
        self._figure('Frequency', (9, 8))

        bar = self._toolbar('Artifacts')
        ttk.Label(bar, text='Show 3 s from', style='Toolbar.TLabel').pack(side='left')
        self.art_slider = ttk.Scale(bar, from_=0.0, to=1.0, length=420,
                                    command=lambda v: self.art_from_text.set(f'{float(v):.1f} s'))
        self.art_slider.pack(side='left', padx=8)
        self.art_slider.bind('<ButtonRelease-1>', lambda e: self.redraw('Artifacts'))
        self.art_from_text = tk.StringVar(value='auto')
        ttk.Label(bar, textvariable=self.art_from_text, style='Toolbar.TLabel').pack(side='left')
        self._art_moved = False
        self.art_slider.bind('<ButtonPress-1>', lambda e: setattr(self, '_art_moved', True), '+')
        self._figure('Artifacts', (9, 8))

    def _toolbar(self, tab):
        bar = ttk.Frame(self.frames[tab], style='Toolbar.TFrame', padding=(10, 8))
        bar.pack(fill='x')
        return bar

    def _figure(self, tab, size):
        fig = plt.figure(figsize=size)
        canvas = FigureCanvasTkAgg(fig, master=self.frames[tab])
        canvas.get_tk_widget().pack(fill='both', expand=True)
        self.figures[tab], self.canvases[tab] = fig, canvas
        return canvas

    # ============================================================= loading

    def open_file(self):
        path = filedialog.askopenfilename(title='Open a recording',
                                          filetypes=[('CSV recordings', '*.csv'),
                                                     ('All files', '*.*')])
        if path:
            self.load(path)

    def load(self, path):
        """Reads the file (asking for what it does not say), then analyses it."""
        try:
            name = os.path.splitext(os.path.basename(path))[0]
            acquisition = from_metadata(read_metadata(path), name)
            if not acquisition.complete:
                missing = ' and '.join(label for label, value in
                                       (('the sampling frequency', acquisition.fs),
                                        ('the light frequency', acquisition.stimulus_hz))
                                       if not value)
                acquisition = ask_settings(self.root, acquisition, name,
                                           f'The file does not say {missing}. Please give it, so '
                                           'that one light period can be cut correctly.')
                if acquisition is None:
                    return
            self._read(path, acquisition)
        except Exception as exc:
            messagebox.showerror('Could not open the recording', str(exc))

    def change_settings(self):
        if self.recording is None:
            messagebox.showinfo('Recording settings', 'Open a recording first.')
            return
        updated = ask_settings(self.root, self.acquisition, self.recording.name,
                               'One light period is (sampling frequency / light frequency) '
                               'samples. Change either if the file is wrong.')
        if updated is not None:
            try:
                self._read(self.recording.path, updated)
            except Exception as exc:
                messagebox.showerror('Could not use these settings', str(exc))

    def _read(self, path, acquisition):
        recording = read_recording(path, sample_dist=1.0 / acquisition.fs)
        period = acquisition.period
        if len(recording.signal) < 8 * period:
            raise ValueError('The recording is shorter than eight light periods.')
        self.recording, self.acquisition, self.period = recording, acquisition, period
        self._parts, self._fast, self._artifacts = {}, {}, None
        self._bursts = self._fast_trace = None
        self._fast_user = False
        self.view_start = self.rhythm_from = self.freq_start = 0.0
        self._art_moved = False
        self.file_var.set(recording.name)
        n_periods = int(len(recording.signal) // period)
        self.info_var.set(f'{recording.duration:.1f} s · {n_periods} light periods\n'
                          f'sampling {acquisition.fs:g} Hz · light {acquisition.stimulus_hz:g} Hz'
                          f' · one period = {period:g} samples')
        with busy(self, 'Analysing the recording… (this takes a few seconds)'):
            self.clock_ratio = clock_strength(recording.signal, period)
            if self.clock_ratio < 2.0:
                self.clock_label.configure(
                    style='Warn.TLabel',
                    text=f'⚠ The response to the light is weak ({self.clock_ratio:.1f}× its noise).'
                         ' Check the light frequency.')
            else:
                self.clock_label.configure(
                    style='Good.TLabel',
                    text=f'✓ Clear response to the light ({self.clock_ratio:.1f}× its noise).')
            try:
                self.choice = choose_rhythm_pipeline(recording.signal, recording.fs, period)
            except Exception:
                self.choice = None
            self.rhythm_var.set(RHYTHM_MODES['auto'])
            self.rhythm_box.configure(state='readonly' if self.choice else 'disabled')
            self._update_fast(apply=True)
        self.recut()
        self.status_var.set(f'Opened {recording.name}.')

    # ============================================================== model

    @property
    def rhythm_mode(self):
        """'keep', 'model' or 'frequency': what is done with the second rhythm."""
        chosen = next((k for k, v in RHYTHM_MODES.items() if v == self.rhythm_var.get()), 'auto')
        if self.choice is None:
            return 'keep'
        return self.choice.method if chosen == 'auto' else chosen

    def decomposition_method(self):
        """How the model splits off the rhythm; with the rhythm kept, the way that fits it, so
        the model and its residual still describe it."""
        mode = self.rhythm_mode
        if mode != 'keep' or self.choice is None:
            return mode
        return 'frequency' if self.choice.separable else 'model'

    def parts(self):
        """The recording split into stimulus response, second rhythm and the rest (cached), or
        None when no second rhythm was found."""
        if self.choice is None:
            return None
        method = self.decomposition_method()
        if method not in self._parts:
            with busy(self, 'Separating the second rhythm…'):
                split = split_by_frequency if method == 'frequency' else decompose
                self._parts[method] = split(self.recording.signal, self.recording.fs,
                                            self.choice.frequency, period=self.period)
        return self._parts[method]

    def _fast_fit(self):
        """(choice, model) of the fast train for the current decomposition (cached). Its events
        are found one by one, or from the train's followed phase when that fails
        (fast_train.choose_fast_train)."""
        parts = self.parts()
        if parts is None:
            return None
        method = parts['method']
        if method not in self._fast:
            with busy(self, 'Looking for the fast train of sharp events…'):
                residual = parts['cleaned'] - parts['clock']
                choice = choose_fast_train(residual, self.recording.fs, 'auto',
                                           rhythm_track=parts['track'], period=self.period)
                self._fast[method] = (choice, choice.parts['model'])
        return self._fast[method]

    def _update_fast(self, apply):
        fit = self._fast_fit()
        if fit is None:
            self.fast_var.set(False)
            self.fast_text.set('Needs the second rhythm, which was not found.')
            return
        choice = fit[0]
        if apply and not self._fast_user:
            self.fast_var.set(choice.worth_applying)
        train = choice.check.train
        if not np.isfinite(train.frequency):
            self.fast_text.set('Not found: no regular train of sharp events in this recording.'
                               if not getattr(train, 'tied_to_rhythm', False) else
                               'Not found: the only sharp events keep to the second rhythm (they '
                               'are part of it).')
            return
        verdict = ('found: removing it is recommended' if choice.worth_applying
                   else 'weak or absent: removing it is not recommended')
        events = len(choice.parts['centres'])
        how = ('each beat found on its own' if choice.method == 'direct'
               else 'beats placed along its followed rhythm')
        self.fast_text.set(f'{train.frequency:.2f} Hz ({train.frequency * 60:.0f} per minute, '
                           f'{events} beats, {how}), {verdict}. Its model removes '
                           f'{100 * choice.check.removed:.0f}% of the sharp-event power in '
                           'held-out beats.')

    def fast_model(self):
        if not self.fast_var.get():
            return None
        fit = self._fast_fit()
        return None if fit is None else fit[1]

    # --- the second rhythm's muscle bursts

    def burst_part(self):
        """The 105-295 Hz bursts at one point of every second-rhythm beat, taken out of what the
        model leaves by a gated filter (emg_bursts.rhythm_bursts), or None when off / none."""
        if not self.burst_var.get():
            return None
        parts = self.parts()
        if parts is None:
            return None
        fast = self.fast_model()
        key = (parts['method'], fast is not None)
        if self._bursts is None or self._bursts[0] != key:
            with busy(self, 'Looking for the muscle bursts of the second rhythm…'):
                residual = parts['cleaned'] - parts['clock'] - (0.0 if fast is None else fast)
                self._bursts = (key, rhythm_bursts(residual, self.recording.fs, parts['track']))
            b = self._bursts[1]
            self.burst_text.set(
                f'Found: they come at one point of every beat ({b["modulation"]:.1f}× stronger '
                f'there) and hold {100 * b["share"]:.0f}% of the 105–295 Hz activity that is '
                'left; they are now counted with the second rhythm.' if b['share'] > 0 else
                'None here: the 105–295 Hz activity does not follow the second rhythm.')
        burst = self._bursts[1]['burst']
        return burst if np.any(burst) else None

    def rhythm_with_bursts(self, parts):
        burst = self.burst_part()
        return parts['rhythm'] if burst is None else parts['rhythm'] + burst

    def on_burst_toggle(self):
        if self.burst_var.get() and self.parts() is None:
            messagebox.showinfo('Muscle bursts', 'This needs the second rhythm, which was not '
                                                 'found in this recording.')
            self.burst_var.set(False)
        if not self.burst_var.get():
            self.burst_text.set(BURST_HINT)
        if self.recording is not None:
            self.recut()

    def model_view(self):
        """(recording, model, rhythm part that may shift, description)."""
        parts = self.parts()
        if parts is None:
            x = self.recording.signal - np.mean(self.recording.signal)
            return x, clock_component(x, self.period), None, 'model: stimulus response'
        model = parts['clock'] + self.rhythm_with_bursts(parts)
        what = 'stimulus response + second rhythm'
        if self.burst_part() is not None:
            what += ' (with its muscle bursts)'
        fast = self.fast_model()
        if fast is not None:
            model = model + fast
            what += ' + fast train'
        return parts['signal'], model, parts['rhythm'], f'model: {what}'

    def clean_view(self):
        """(recording - second rhythm - fast train, stimulus response, label) or None."""
        parts = self.parts()
        if parts is None:
            return None
        fast = self.fast_model()
        cleaned = parts['signal'] - self.rhythm_with_bursts(parts) - (0.0 if fast is None else fast)
        return cleaned, parts['clock'], 'recording without the two rhythms'

    def rhythm_view(self):
        """For checking the second rhythm: (what the stimulus response and the fast train leave,
        the second rhythm's model, label, burst gain or None) or None."""
        parts = self.parts()
        if parts is None:
            return None
        fast = self.fast_model()
        trace = parts['signal'] - parts['clock'] - (0.0 if fast is None else fast)
        burst = self.burst_part()
        gain = self._bursts[1]['gain'] if burst is not None else None
        label = ('second rhythm, beat by beat' if parts['method'] == 'model' else
                 f'second rhythm (everything below {SPLIT_EDGES[0] * self.choice.stimulus_hz:.1f} Hz)')
        if burst is not None:
            label += ' + its muscle bursts'
        return trace, self.rhythm_with_bursts(parts), label, gain

    def fast_view(self):
        """For checking the fast train: (what the stimulus response and the second rhythm leave
        above 15 Hz, the fast train's model, label, beat times in s) or None."""
        parts = self.parts()
        fit = self._fast_fit()
        if parts is None or fit is None:
            return None
        choice, model = fit
        key = (parts['method'], self.burst_part() is not None)
        if self._fast_trace is None or self._fast_trace[0] != key:
            base = parts['signal'] - parts['clock'] - self.rhythm_with_bursts(parts)
            sos = butter(4, 15.0, btype='high', fs=self.recording.fs, output='sos')
            self._fast_trace = (key, sosfiltfilt(sos, base))
        on = self.fast_var.get()
        label = ('fast train model, one template per beat' + ('' if on else ' (not removed)'))
        beats = np.asarray(choice.parts['centres'], dtype=float) / self.recording.fs
        return self._fast_trace[1], model, label, beats, on

    def signal_to_cut(self):
        parts = self.parts()
        if parts is not None and self.rhythm_mode != 'keep':
            signal = parts['cleaned']
            burst = self.burst_part()
            if burst is not None:
                signal = signal - burst
        else:
            signal = self.recording.signal
        fast = self.fast_model()
        return signal if fast is None else signal - fast

    def recut(self):
        """Cuts the cleaned recording at the light periods, then finds the outliers."""
        if self.recording is None:
            return
        self.cycles, self.starts = extract_cycles(self.signal_to_cut(), self.period, offset=0.0,
                                                  length=int(round(self.period)))
        self._artifacts = None
        self._describe_rhythm()
        self.run_detector()

    def _describe_rhythm(self):
        choice = self.choice
        if choice is None:
            self.rhythm_text.set('No second rhythm found: the recording is used as it is.')
            return
        low, high = choice.frequency_range
        done = {'keep': 'kept in the recording',
                'model': 'removed beat by beat',
                'frequency': f'removed below {SPLIT_EDGES[0] * choice.stimulus_hz:.1f} Hz '
                             '(the ERG average is not changed by this)'}[self.rhythm_mode]
        auto = self.rhythm_var.get() == RHYTHM_MODES['auto']
        self.rhythm_text.set(f'Found at {choice.frequency:.2f} Hz ({low:.2f}–{high:.2f} Hz, '
                             f'{choice.frequency * 60:.0f} per minute): {done}.'
                             + (' Chosen automatically.' if auto else ''))

    # =========================================================== outliers

    @property
    def detector(self):
        return next((k for k, v in DETECTORS.items() if v == self.detector_var.get()), 'combined')

    def run_detector(self):
        """Scores every period against the model; the flagged ones become the rejected ones."""
        if self.cycles is None:
            return
        x, model, rhythm, _ = self.model_view()
        fs, knob = self.recording.fs, float(self.knob_var.get())
        with busy(self, 'Scoring the periods…'):
            if self.detector == 'shape':
                result = model_shape_outliers(x, model, self.period, fs, knob=knob, rhythm=rhythm)
            elif self.detector == 'residual':
                result = residual_period_outliers(x - model, self.period, fs, knob=knob)
            else:
                result = combined_outliers(x, model, self.period, fs, knob=knob, rhythm=rhythm)
        n = min(len(result.score), self.cycles.shape[1])
        self.cycles, self.starts = self.cycles[:, :n], self.starts[:n]
        result.score, result.mask = result.score[:n], result.mask[:n]
        result.feature_scores = {k: v[:n] for k, v in result.feature_scores.items()}
        self.result = result
        self.rejected = set(np.flatnonzero(result.mask).tolist())
        self.fill_table()
        self.refresh(all_tabs=True)

    def on_detector(self):
        self.detector_help.set(DETECTOR_HELP[self.detector])
        self.run_detector()

    def on_rhythm_mode(self):
        if self.recording is None:
            return
        self._update_fast(apply=True)
        self.recut()

    def on_fast_toggle(self):
        self._fast_user = True
        if self.recording is not None:
            self.recut()

    def on_mask_toggle(self):
        if self.mask_var.get() and self.parts() is None:
            messagebox.showinfo('Mask short artifacts', 'This needs the second rhythm, which was '
                                                        'not found in this recording.')
            self.mask_var.set(False)
        art = self.artifacts() if self.mask_var.get() else None
        self.mask_text.set(
            'The masked samples are left out of the average; the periods are kept.'
            if art is None else
            f'{100 * art.mask.mean():.1f}% of the samples masked ({len(art.dips)} sharp dips, '
            f'{100 * (art.artifact_mask & ~art.dip_mask).mean():.1f}% artifacts).')
        self.refresh(all_tabs=True)

    def artifacts(self):
        """detect_artifacts() on the model's residual (cached), or None."""
        parts = self.parts() if self.recording is not None else None
        if parts is None:
            return None
        fast = self.fast_model()
        burst = self.burst_part()
        key = (parts['method'], fast is not None, burst is not None)
        if self._artifacts is None or self._artifacts[0] != key:
            with busy(self, 'Looking for artifacts…'):
                extra = (0.0 if fast is None else fast) + (0.0 if burst is None else burst)
                art_parts = (parts if fast is None and burst is None else
                             {**parts, 'rhythm': parts['rhythm'] + extra,
                              'cleaned': parts['cleaned'] - extra})
                self._artifacts = (key, art_parts, detect_artifacts(art_parts, self.recording.fs))
        return self._artifacts[2]

    def sample_mask(self):
        """Masked samples of the cycles (shape like self.cycles), or None."""
        if not self.mask_var.get() or self.cycles is None:
            return None
        art = self.artifacts()
        if art is None:
            return None
        view = cycle_view(art.mask, self.period)
        mask = np.zeros(self.cycles.shape, dtype=bool)
        n = min(view.shape[1], self.cycles.shape[1])
        mask[:, :n] = view[:, :n]
        return mask

    def keep_mask(self):
        keep = np.ones(self.cycles.shape[1], dtype=bool)
        keep[list(self.rejected)] = False
        return keep

    def average(self, cycles, keep, mask):
        if mask is None:
            return average_cycle(cycles, mask=keep)
        return masked_average(cycles[:, keep], mask[:, keep])[0]

    # ============================================================ periods

    def _row(self, i):
        flagged = bool(self.result.mask[i])
        rejected = i in self.rejected
        status = 'rejected' if rejected else 'kept'
        if flagged:
            status += ' ⚑'
        why = self.result.reason(i) if (flagged or rejected) else ''
        tags = ('rejected',) if rejected else (('flagged',) if flagged else ())
        return (i, status, f'{self.result.score[i]:.1f}', why), tags

    def fill_table(self):
        self.table.delete(*self.table.get_children())
        if self.result is None:
            self.count_var.set('')
            return
        order = np.arange(len(self.result.score))
        if self.sort_key == 'score':
            order = np.argsort(-self.result.score)
        elif self.sort_key == 'status':
            order = sorted(order, key=lambda i: (i not in self.rejected, not self.result.mask[i], i))
        for i in order:
            values, tags = self._row(int(i))
            self.table.insert('', 'end', iid=str(int(i)), values=values, tags=tags)
        self.update_count()

    def sort_table(self, column):
        self.sort_key = {'score': 'score', 'status': 'status', 'why': 'status'}.get(column,
                                                                                 'period')
        self.fill_table()

    def update_count(self):
        n = self.cycles.shape[1]
        self.count_var.set(f'{n - len(self.rejected)} kept · {len(self.rejected)} rejected '
                           f'({self.result.n_flagged} flagged)')

    def toggle(self, i):
        if i in self.rejected:
            self.rejected.discard(i)
        else:
            self.rejected.add(i)
        values, tags = self._row(i)
        self.table.item(str(i), values=values, tags=tags)
        self.update_count()
        self.refresh(all_tabs=True)

    def on_table_click(self, event):
        if self.table.identify_region(event.x, event.y) != 'cell':
            return
        row = self.table.identify_row(event.y)
        if row:
            self.table.focus(row)
            self.toggle(int(row))

    def on_table_key(self, _event):
        row = self.table.focus()
        if row:
            self.toggle(int(row))

    def use_auto(self):
        if self.result is not None:
            self.rejected = set(np.flatnonzero(self.result.mask).tolist())
            self.fill_table()
            self.refresh(all_tabs=True)

    def keep_all(self):
        if self.result is not None:
            self.rejected = set()
            self.fill_table()
            self.refresh(all_tabs=True)

    # ============================================================ drawing

    def refresh(self, all_tabs=False):
        """Redraws the tab on show; the others when they are opened next."""
        if all_tabs:
            self._dirty = set(TABS)
        current = self.tabs.tab(self.tabs.select(), 'text')
        if current in self._dirty:
            self.redraw(current)

    def redraw(self, tab):
        self._dirty.discard(tab)
        fig = self.figures[tab]
        if self.recording is None or self.cycles is None:
            empty_figure(fig, 'Open a recording to begin\n(“Open recording…” at the top right)')
            self.canvases[tab].draw_idle()
            return
        try:
            {'Recording': self.draw_recording, 'Average': self.draw_average,
             'Cycles': self.draw_cycles, 'Heatmap': self.draw_heatmap,
             'Rhythms': self.draw_rhythms,
             'Frequency': self.draw_frequency, 'Artifacts': self.draw_artifacts}[tab](fig)
        except Exception as exc:          # a picture must never take the window down
            empty_figure(fig, f'This view could not be drawn:\n{exc}')
        self.canvases[tab].draw_idle()

    # --- Recording

    def view_width(self):
        try:
            return min(max(float(self.width_var.get()), 0.25), self.recording.duration)
        except ValueError:
            return 3.0

    def on_rec_scroll(self, *args):
        if self.recording is None or not args:
            return
        width = self.view_width()
        if args[0] == 'moveto':
            self.view_start = float(args[1]) * self.recording.duration
        elif args[0] == 'scroll':
            self.view_start += int(args[1]) * (width if args[2] == 'pages' else width / 4)
        self.redraw('Recording')

    def on_rec_wheel(self, event):
        if self.recording is not None:
            self.view_start += (-1 if event.button == 'up' else 1) * self.view_width() / 4
            self.redraw('Recording')

    def on_rec_click(self, event):
        if self.cycles is None or event.xdata is None or event.button != 1:
            return
        axes = self.figures['Recording'].axes
        if len(axes) < 3:
            return
        if event.inaxes is axes[2]:
            self.view_start = event.xdata - self.view_width() / 2
            self.redraw('Recording')
            return
        if event.inaxes not in axes[:2]:
            return
        sample = event.xdata * self.recording.fs
        length = self.cycles.shape[0]
        inside = np.flatnonzero((self.starts <= sample) & (sample < self.starts + length))
        if len(inside):
            i = int(inside[-1])
            self.toggle(i)
            self.table.see(str(i))

    def draw_recording(self, fig):
        fig.clear()
        grid = fig.add_gridspec(3, 1, height_ratios=[3, 1.3, 0.9], hspace=0.45)
        main = fig.add_subplot(grid[0])
        below = fig.add_subplot(grid[1], sharex=main)
        strip = fig.add_subplot(grid[2])
        x, model, _, label = self.model_view()
        trace = 'recording'
        show = self.show_var.get()
        title = 'The recording, period by period'
        below_title = 'Unexplained part (recording − model)'
        model_colour, gain, beats, note = TEXT, None, None, ''
        clean = self.clean_view() if show == SHOW[1] else None
        if clean is not None:
            x, model, trace = clean
            label = 'stimulus response (average of all periods)'
        elif show == SHOW[2]:
            view = self.rhythm_view()
            if view is None:
                note = ' · no second rhythm in this recording'
            else:
                x, model, label, gain = view
                trace = 'recording − stimulus response' + (' − fast train' if self.fast_model()
                                                            is not None else '')
                model_colour = ORANGE
                title = 'The second rhythm: what is left without the light response, and its model'
                below_title = 'Unexplained part (the same as in “Recording and model”)'
        elif show == SHOW[3]:
            view = self.fast_view()
            if view is None:
                note = ' · no second rhythm, so no fast train either'
            else:
                x, model, label, beats, on = view
                trace = 'what the light response and the second rhythm leave, above 15 Hz'
                model_colour = PURPLE
                title = 'The fast train of sharp events: each beat and its model'
                below_title = ('Left after taking the fast train out' if on else
                               'Left if the fast train were taken out (it is not removed now)')
        fs, n = self.recording.fs, len(x)
        duration = n / fs
        width = self.view_width()
        self.view_start = float(np.clip(self.view_start, 0.0, duration - width))
        start, stop = int(self.view_start * fs), min(int((self.view_start + width) * fs), n)
        index = np.arange(start, stop, max((stop - start) // 8000, 1))
        seconds = index / fs
        residual = x - model
        if show == SHOW[2] and gain is not None:
            # where the gate took the muscle bursts into the second rhythm
            g = gain[start:stop] > 0.3
            join = max(int(0.03 * fs), 1)          # one band per burst: close gaps under 30 ms
            g = np.convolve(g.astype(float), np.ones(join), mode='same') > 0
            if g.any():
                t_all = np.arange(start, stop) / fs
                edges = np.flatnonzero(np.diff(np.concatenate([[0], g.astype(int), [0]])))
                for a, b in zip(edges[::2], edges[1::2]):
                    for ax in (main, below):
                        ax.axvspan(t_all[a], t_all[min(b, len(t_all) - 1)], color='#f9a8d4',
                                   alpha=0.35, lw=0, zorder=0)
                main.plot([], [], color='#f9a8d4', lw=6, alpha=0.6,
                          label='muscle bursts (counted with the second rhythm)')
        dense = show == SHOW[3]
        main.plot(seconds, x[index] * 1e6, color=GREY, lw=0.6 if dense else 0.7, label=trace)
        main.plot(seconds, model[index] * 1e6, color=model_colour, lw=1.0 if dense else 1.2,
                  label=label)
        if beats is not None:
            shown = beats[(beats >= start / fs) & (beats <= stop / fs)]
            if len(shown):
                main.plot(shown, np.full(len(shown), 1.0), transform=main.get_xaxis_transform(),
                          ls='', marker='v', ms=5, color=PURPLE, clip_on=False,
                          label='beats found')
        below.plot(seconds, residual[index] * 1e6, color=GREEN, lw=0.7)
        length = self.cycles.shape[0]
        flagged = set(np.flatnonzero(self.result.mask).tolist())
        visible = np.flatnonzero((self.starts + length > start) & (self.starts < stop))
        for i in visible:
            left, right = self.starts[i] / fs, (self.starts[i] + length) / fs
            for ax in (main, below):
                ax.axvline(left, color=BLUE, lw=0.5, alpha=0.25)
                if i in self.rejected:
                    ax.axvspan(left, right, color=BAD, alpha=0.13, lw=0)
                elif i in flagged:
                    ax.axvspan(left, right, color='#f59e0b', alpha=0.12, lw=0)
            if len(visible) <= 40:
                main.text((left + right) / 2, 1.01, str(i), transform=main.get_xaxis_transform(),
                          ha='center', va='bottom', fontsize=7,
                          color=BAD if i in self.rejected else MUTED)
        main.set_xlim(self.view_start, self.view_start + width)
        main.set_ylabel('µV')
        main.legend(loc='upper right')
        main.set_title(f'{title}   (red: rejected · amber: flagged but kept){note}', pad=16)
        main.tick_params(labelbottom=False)
        below.set_ylabel('µV')
        below.set_xlabel('time (s)')
        below.set_title(below_title)
        score = self.result.score
        strip.plot(self.starts / fs, score, color='#64748b', lw=0.7, drawstyle='steps-post')
        strip.axhline(self.result.knob, color='#f59e0b', ls='--', lw=0.9)
        marked = sorted(self.rejected)
        strip.scatter(self.starts[marked] / fs, score[marked], color=BAD, s=10, zorder=3)
        strip.axvspan(self.view_start, self.view_start + width, color=BLUE, alpha=0.12)
        strip.set_xlim(0, duration)
        strip.set_ylabel('score')
        strip.set_title('Whole recording: outlier score of every period (dashed: threshold) · '
                        'click to jump')
        self.rec_scroll.set(self.view_start / duration, (self.view_start + width) / duration)
        fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.07)

    # --- Average

    def _beat_figure(self, fig, ms, beats, colour, title, xlabel, note):
        """One average beat drawn large: 40 single beats in grey, the mean and its standard error."""
        fig.clear()
        ax = fig.add_subplot(111)
        rng = np.random.default_rng(0)
        picked = rng.choice(len(beats), size=min(40, len(beats)), replace=False)
        centred = beats - beats.mean(axis=1, keepdims=True)
        ax.add_collection(LineCollection([np.column_stack([ms, centred[i] * 1e6]) for i in picked],
                                         colors='#d9dee7', linewidths=0.6, zorder=1))
        mean = centred.mean(axis=0)
        sem = centred.std(axis=0) / np.sqrt(len(beats))
        ax.fill_between(ms, (mean - sem) * 1e6, (mean + sem) * 1e6, color=colour, alpha=0.2, lw=0,
                        zorder=2, label='± standard error of the mean')
        ax.plot(ms, mean * 1e6, color=colour, lw=2.6, zorder=3, label=f'average of {len(beats)} beats')
        ax.axhline(0, color='#d1d5db', lw=0.8, zorder=0)
        spread = np.percentile(np.abs(centred[picked]), 99) * 1e6
        top = max(spread, np.abs(mean).max() * 1e6 * 1.3)
        ax.set_ylim(-top, top)
        ax.set_xlim(ms[0], ms[-1])
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('µV', fontsize=11)
        ax.tick_params(labelsize=10)
        ax.set_title(f'{title} · {self.recording.name}', fontsize=13)
        ax.legend(loc='upper right', fontsize=10)
        if note:
            ax.text(0.01, 0.02, note, transform=ax.transAxes, fontsize=9, color=MUTED, va='bottom',
                    wrap=True)
        fig.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.1)

    def draw_rhythm_beat(self, fig):
        """The second rhythm's average beat: every beat taken along its own followed phase and
        stretched to the mean beat length (as its model is built), the fast train taken out."""
        parts = self.parts()
        if parts is None:
            empty_figure(fig, 'No second rhythm was found in this recording.')
            return
        fast = self.fast_model()
        source = parts['signal'] - parts['clock'] - (0.0 if fast is None else fast)
        beats = phase_beats(source, parts['track'], 512)
        if len(beats) < 3:
            empty_figure(fig, 'Too few beats of the second rhythm to average.')
            return
        f = self.choice.frequency
        ms = np.arange(512) / 512 * 1000 / f
        how = ('removed beat by beat' if parts['method'] == 'model' else
               f'removed below {SPLIT_EDGES[0] * self.choice.stimulus_hz:.1f} Hz' if
               self.rhythm_mode != 'keep' else 'kept in the recording')
        note = (f'{f:.2f} Hz ({f * 60:.0f} per minute), {how}. Each beat starts where the '
                'followed rhythm completes a turn and is stretched to the mean beat length. '
                + ('Its muscle bursts change from beat to beat, so they average out here.'
                   if self.burst_part() is not None else ''))
        self._beat_figure(fig, ms, beats, ORANGE, 'Second rhythm: its average beat',
                          'time from the start of the beat (ms, at the mean beat length)', note)

    def draw_fast_beat(self, fig):
        """The fast train's average beat: the recording without the light response and the
        second rhythm, cut around every beat found (whole band, so slow parts of the beat
        show too; what else is there averages out)."""
        parts = self.parts()
        fit = self._fast_fit()
        if parts is None or fit is None:
            empty_figure(fig, 'No second rhythm was found, so the fast train was not looked for.')
            return
        choice = fit[0]
        centres = np.sort(np.asarray(choice.parts['centres'], dtype=float))
        if len(centres) < 10 or not np.isfinite(choice.check.train.frequency):
            empty_figure(fig, 'No fast train was found in this recording.')
            return
        fs = self.recording.fs
        interval = float(np.median(np.diff(centres)))
        half = int(min(0.45 * interval, 0.15 * fs))
        source = parts['signal'] - parts['clock'] - self.rhythm_with_bursts(parts)
        centres = centres[(centres - half >= 0) & (centres + half < len(source) - 1)]
        index = centres[:, None] + np.arange(-half, half + 1)[None, :]
        beats = np.interp(index.ravel(), np.arange(len(source)), source).reshape(index.shape)
        ms = np.arange(-half, half + 1) / fs * 1000
        rate = fs / interval
        note = (f'{rate:.2f} Hz ({rate * 60:.0f} per minute), '
                + ('each beat found on its own' if choice.method == 'direct'
                   else 'beats placed along its followed rhythm')
                + ('' if self.fast_var.get() else '; not removed from the recording')
                + '. Cut from the recording without the light response and the second rhythm.')
        self._beat_figure(fig, ms, beats, PURPLE, 'Fast train: its average beat',
                          'time from the beat (ms)', note)

    def draw_average(self, fig):
        shown = self.avg_show.get()
        if shown == AVERAGES[1]:
            return self.draw_rhythm_beat(fig)
        if shown == AVERAGES[2]:
            return self.draw_fast_beat(fig)
        fig.clear()
        ax = fig.add_subplot(111)
        t = np.arange(self.cycles.shape[0]) / self.recording.fs * 1000
        keep = self.keep_mask()
        raw, _ = cut_at(self.recording.signal, self.starts, self.cycles.shape[0])
        before = raw.mean(axis=1)
        steps = []
        if self.rhythm_mode != 'keep':
            steps.append('second rhythm removed')
        if self.fast_model() is not None:
            steps.append('fast train removed')
        if self.rejected:
            steps.append(f'{len(self.rejected)} periods left out')
        mask = self.sample_mask()
        if mask is not None:
            steps.append('artifacts masked')
        if keep.any():
            after = self.average(self.cycles, keep, mask)
            kept = self.cycles[:, keep]
            if mask is not None:
                kept = np.where(mask[:, keep], np.nan, kept)
            count = np.sum(np.isfinite(kept), axis=1)
            sem = np.nanstd(kept, axis=1) / np.sqrt(np.maximum(count, 1))
            centre = (after - np.nanmean(after)) * 1e6
            ax.fill_between(t, centre - sem * 1e6, centre + sem * 1e6, color=BLUE, alpha=0.15,
                            lw=0, label='± standard error of the mean')
            ax.plot(t, centre, color=BLUE, lw=2.6,
                    label=f'after: {int(keep.sum())} periods'
                          + (f' ({", ".join(steps)})' if steps else ''))
        # on top and dashed, so it shows even where the two coincide (the frequency split does
        # not change the average at all)
        ax.plot(t, (before - before.mean()) * 1e6, color='#4b5563', lw=1.3, ls=(0, (4, 3)),
                label=f'before: all {raw.shape[1]} periods, nothing removed')
        ax.axhline(0, color='#d1d5db', lw=0.8)
        ax.set_xlim(t[0], t[-1])
        ax.set_xlabel('time from the start of the light period (ms)', fontsize=11)
        ax.set_ylabel('µV', fontsize=11)
        ax.tick_params(labelsize=10)
        ax.set_title(f'ERG average · {self.recording.name}', fontsize=13)
        ax.legend(loc='best', fontsize=10)
        fig.tight_layout()

    # --- Cycles

    def draw_cycles(self, fig):
        fig.clear()
        ax = fig.add_subplot(111)
        t = np.arange(self.cycles.shape[0]) / self.recording.fs * 1000
        keep = self.keep_mask()
        lines = lambda idx: [np.column_stack([t, self.cycles[:, i] * 1e6]) for i in idx]
        if keep.any():
            ax.add_collection(LineCollection(lines(np.flatnonzero(keep)), colors='#cbd5e1',
                                             linewidths=0.5))
        if (~keep).any():
            ax.add_collection(LineCollection(lines(np.flatnonzero(~keep)), colors=BAD,
                                             linewidths=0.6, alpha=0.6))
        mask = self.sample_mask()
        if mask is not None:
            masked = [np.column_stack([t, np.where(mask[:, i], self.cycles[:, i], np.nan) * 1e6])
                      for i in np.flatnonzero(keep) if mask[:, i].any()]
            if masked:
                ax.add_collection(LineCollection(masked, colors='#f59e0b', linewidths=0.7))
        if keep.any():
            ax.plot(t, self.average(self.cycles, keep, mask) * 1e6, color=BLUE, lw=2.2,
                    label=f'average of the {int(keep.sum())} kept periods')
        if (~keep).any():
            ax.plot(t, average_cycle(self.cycles, mask=~keep) * 1e6, color='#991b1b', lw=1.3,
                    ls='--', label=f'average of the {int((~keep).sum())} rejected')
        ax.set_xlim(t[0], t[-1])
        ax.autoscale_view()
        ax.set_xlabel('time from the start of the light period (ms)')
        ax.set_ylabel('µV')
        ax.set_title('Every period on top of each other (grey: kept · red: rejected'
                     + (' · amber: masked samples)' if mask is not None else ')'))
        ax.legend(loc='upper right', fontsize=9)
        fig.tight_layout()

    # --- Heatmap

    def draw_heatmap(self, fig):
        original = self.heat_source.get() == HEAT_SOURCES[1]
        band = self.heat_band.get() == HEAT_BANDS[1]
        source = self.recording.signal if original else self.signal_to_cut()
        if band:
            # the cleaned signal is rebuilt on every call, so the cache is keyed by what made it
            key = (original, self.rhythm_mode, self.fast_var.get(), self.recording.path,
                   self.period)
            if self._heat_cache is None or self._heat_cache[0] != key:
                high = min(HEAT_BAND_HZ[1], 0.45 * self.recording.fs)
                sos = butter(4, [HEAT_BAND_HZ[0], high], btype='band', fs=self.recording.fs,
                             output='sos')
                self._heat_cache = (key, sosfiltfilt(sos, source - np.mean(source)))
            source = self._heat_cache[1]
        cycles, _ = cut_at(source, self.starts, self.cycles.shape[0])
        fig.clear()
        grid = fig.add_gridspec(1, 2, width_ratios=[1, 0.02], wspace=0.03)
        ax, bar = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
        data = cycles.T * 1e6
        limit = np.percentile(np.abs(data), 99) or 1.0
        t = np.arange(cycles.shape[0]) / self.recording.fs * 1000
        image = ax.imshow(data, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit,
                          extent=[t[0], t[-1], data.shape[0] - 0.5, -0.5],
                          interpolation='nearest')
        ax.grid(False)
        rejected = sorted(self.rejected)
        if rejected:
            ax.scatter(np.full(len(rejected), t[0]), rejected, marker='_', color='k', s=60,
                       clip_on=False, zorder=3)
        ax.set_xlabel('time from the start of the light period (ms)')
        ax.set_ylabel('period')
        ax.set_title(f'Every period as a row · {self.heat_source.get().lower()}, '
                     f'{self.heat_band.get()}   (black tick on the left: rejected)')
        fig.colorbar(image, cax=bar, label='µV')
        fig.subplots_adjust(left=0.07, right=0.94, top=0.94, bottom=0.08)

    # --- Rhythms

    def on_rhythm_slider(self):
        self.rhythm_from = float(self.rhythm_slider.get())
        self.redraw('Rhythms')

    def draw_rhythms(self, fig):
        parts = self.parts()
        if parts is None:
            empty_figure(fig, 'No second rhythm was found in this recording.')
            return
        fig.clear()
        grid = fig.add_gridspec(4, 3, height_ratios=[1, 0.85, 0.8, 1.1], hspace=0.7, wspace=0.3)
        ax_trace = fig.add_subplot(grid[0, :])
        ax_parts = fig.add_subplot(grid[1, :], sharex=ax_trace)
        ax_rest = fig.add_subplot(grid[2, :], sharex=ax_trace)
        ax_clock, ax_beat, ax_rate = (fig.add_subplot(grid[3, k]) for k in range(3))
        fs, clock = self.recording.fs, self.period
        x, n = parts['signal'], len(parts['signal'])
        fast = self.fast_model()
        rhythm = self.rhythm_with_bursts(parts)
        bursts_on = self.burst_part() is not None
        model = parts['clock'] + rhythm + (0.0 if fast is None else fast)

        def explained(part):
            return 100 * (1 - np.var(x - part) / np.var(x))

        duration = n / fs
        self.rhythm_slider.configure(to=max(duration - 3.0, 0.0))
        start_s = min(max(self.rhythm_from, 0.0), max(duration - 3.0, 0.0))
        start, stop = int(start_s * fs), min(int(start_s * fs) + int(3 * fs), n)
        seconds = np.arange(start, stop) / fs

        ax_trace.plot(seconds, x[start:stop] * 1e6, color=GREY, lw=0.8, label='recording')
        ax_trace.plot(seconds, model[start:stop] * 1e6, color=TEXT, lw=1.3, label='model')
        ax_trace.set_title(f'Recording and model: the model explains {explained(model):.0f}% '
                           f'(stimulus response {explained(parts["clock"]):.0f}%, second rhythm '
                           f'{explained(rhythm):.0f}%)')
        ax_trace.legend(loc='upper right')
        ax_parts.plot(seconds, parts['clock'][start:stop] * 1e6, color=BLUE, lw=1.4,
                      label=f'stimulus response ({fs / clock:.2f} Hz)')
        ax_parts.plot(seconds, rhythm[start:stop] * 1e6, color=ORANGE, lw=1.4,
                      label=f'second rhythm ({self.choice.frequency:.2f} Hz)'
                            + (' with its muscle bursts' if bursts_on else ''))
        if fast is not None:
            ax_parts.plot(seconds, fast[start:stop] * 1e6, color=PURPLE, lw=1.0,
                          label=f'fast train ({self._fast_fit()[0].check.train.frequency:.2f} Hz)')
        ax_parts.set_title('The parts of the model')
        ax_parts.legend(loc='upper right')
        residual = x - model
        ax_rest.plot(seconds, residual[start:stop] * 1e6, color=GREEN, lw=0.8)
        ax_rest.set_title(f'Unexplained part (RMS {np.std(residual) * 1e6:.0f} µV)')
        ax_rest.set_xlabel('time (s)')
        for ax in (ax_trace, ax_parts, ax_rest):
            ax.set_ylabel('µV')
            ax.set_xlim(seconds[0], seconds[-1])
        ax_trace.tick_params(labelbottom=False)
        ax_parts.tick_params(labelbottom=False)

        rng = np.random.default_rng(0)
        length = int(round(clock))
        cycles = extract_cycles(parts['cleaned'], clock, offset=0.0, length=length)[0]
        picked = rng.choice(cycles.shape[1], size=min(40, cycles.shape[1]), replace=False)
        ms = np.arange(length) / fs * 1000
        ax_clock.add_collection(LineCollection(
            [np.column_stack([ms, cycles[:, i] * 1e6]) for i in picked], colors='#dbe1ea',
            linewidths=0.5))
        ax_clock.plot(ms, parts['clock'][:length] * 1e6, color=BLUE, lw=1.8)
        ax_clock.autoscale_view()
        ax_clock.set_title('Stimulus response (40 periods)')
        ax_clock.set_xlabel('ms')
        ax_clock.set_ylabel('µV')
        template = parts['template']
        beats = phase_beats(x - parts['clock'], parts['track'], len(template))
        beat_ms = np.arange(len(template)) / len(template) * 1000 / self.choice.frequency
        if len(beats):
            picked = rng.choice(len(beats), size=min(40, len(beats)), replace=False)
            ax_beat.add_collection(LineCollection(
                [np.column_stack([beat_ms, beats[i] * 1e6]) for i in picked], colors='#f3dccd',
                linewidths=0.5))
        ax_beat.plot(beat_ms, template * 1e6, color=ORANGE, lw=1.8)
        ax_beat.autoscale_view()
        ax_beat.set_title('Second rhythm (40 beats)')
        ax_beat.set_xlabel('ms')
        rate = np.gradient(parts['track']) * fs / (2 * np.pi)
        edge = int(2 * fs)
        keep = slice(edge, max(n - edge, edge + 1), max(n // 2000, 1))
        ax_rate.plot(np.arange(n)[keep] / fs, rate[keep], color=ORANGE, lw=1, label='second rhythm')
        if fast is not None:
            choice = self._fast_fit()[0]
            if choice.method == 'phase':
                fast_rate = np.gradient(choice.check.train.track) * fs / (2 * np.pi)
                ax_rate.plot(np.arange(n)[keep] / fs, fast_rate[keep], color=PURPLE, lw=1,
                             label='fast train')
            else:                          # beat by beat: the rate from each interval
                centres = np.sort(np.asarray(choice.parts['centres'], dtype=float))
                if len(centres) > 2:
                    ax_rate.plot((centres[1:] + centres[:-1]) / 2 / fs, fs / np.diff(centres),
                                 color=PURPLE, lw=0.8, label='fast train')
        ax_rate.axhline(fs / clock, color=BLUE, lw=1.4, label='light')
        ax_rate.axvspan(start / fs, stop / fs, color='#e5e7eb', zorder=0)
        ax_rate.set_title('Rates over time')
        ax_rate.set_xlabel('time (s)')
        ax_rate.set_ylabel('Hz')
        ax_rate.legend(fontsize=7)
        fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.07)

    # --- Frequency

    def on_freq_scroll(self, *args):
        if self.recording is None or not args:
            return
        width = min(3.0, self.recording.duration)
        if args[0] == 'moveto':
            self.freq_start = float(args[1]) * self.recording.duration
        elif args[0] == 'scroll':
            self.freq_start += int(args[1]) * (width if args[2] == 'pages' else width / 4)
        self.redraw('Frequency')

    def draw_frequency(self, fig):
        x, model, _, _ = self.model_view()
        parts = self.parts()
        choice = self.freq_signal.get()
        zeros = np.zeros_like(x)
        fast = self.fast_model()
        chosen = {'recording': x,
                  'without the two rhythms': (self.clean_view()[0] if parts is not None else x),
                  'stimulus response': parts['clock'] if parts is not None else model,
                  'second rhythm': self.rhythm_with_bursts(parts) if parts is not None else zeros,
                  'fast train': fast if fast is not None else zeros,
                  'unexplained part': x - model}[choice]
        fs, period = self.recording.fs, self.period
        f_max = min(float(self.freq_max.get()), 0.45 * fs)
        width = min(3.0, self.recording.duration)
        clock_hz = fs / period
        fig.clear()
        grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 2.1], hspace=0.55, wspace=0.25)
        ax_spec = fig.add_subplot(grid[0:2, 0])
        ax_amp = fig.add_subplot(grid[0, 1])
        ax_phase = fig.add_subplot(grid[1, 1], sharex=ax_amp)
        wave = grid[2, :].subgridspec(2, 2, width_ratios=[1, 0.015], height_ratios=[0.6, 1],
                                      wspace=0.02, hspace=0.25)
        ax_sig = fig.add_subplot(wave[0, 0])
        ax_wave = fig.add_subplot(wave[1, 0], sharex=ax_sig)
        ax_bar = fig.add_subplot(wave[1, 1])
        fig.add_subplot(wave[0, 1]).set_axis_off()
        rhythm_range = self.choice.frequency_range if self.choice is not None else None
        split = (tuple(e * clock_hz for e in SPLIT_EDGES)
                 if parts is not None and parts['method'] == 'frequency' else None)
        frequency_plot.draw_spectrum(ax_spec, x, None if choice == 'recording' else chosen, fs,
                                     f_max, clock_hz, rhythm_range, choice, split)
        frequency_plot.draw_harmonics(ax_amp, ax_phase, chosen, fs, period, f_max, choice)
        self.freq_start = float(np.clip(self.freq_start, 0.0, self.recording.duration - width))
        frequency_plot.draw_window(ax_sig, chosen, x, choice, fs, self.freq_start, width, period)
        image = frequency_plot.draw_scalogram(ax_wave, chosen, fs, self.freq_start, width, f_max,
                                              self.freq_mode.get(), clock_hz,
                                              parts['track'] if parts is not None else None)
        ax_sig.set_xlim(ax_wave.get_xlim())
        fig.colorbar(image, cax=ax_bar)
        self.freq_scroll.set(self.freq_start / self.recording.duration,
                             (self.freq_start + width) / self.recording.duration)
        fig.subplots_adjust(left=0.07, right=0.95, top=0.95, bottom=0.06)

    # --- Artifacts

    def draw_artifacts(self, fig):
        art = self.artifacts()
        if art is None:
            empty_figure(fig, 'The artifact search needs the second rhythm,\nwhich was not found '
                              'in this recording.')
            return
        duration = len(art.residual) / self.recording.fs
        self.art_slider.configure(to=max(duration - 3.0, 0.0))
        start = float(self.art_slider.get()) if self._art_moved else None
        draw_artifacts(fig, self._artifacts[1], art, self.recording.fs, start_s=start, lang='en')

    # =============================================================== save

    def save(self):
        if self.cycles is None:
            messagebox.showinfo('Save', 'Open a recording first.')
            return
        keep = self.keep_mask()
        if not keep.any():
            messagebox.showerror('Nothing to save', 'Every period is rejected.')
            return
        path = filedialog.asksaveasfilename(title='Save the cycles and the average',
                                            defaultextension='.csv',
                                            filetypes=[('CSV files', '*.csv')],
                                            initialfile=f'{self.recording.name}_cycles.csv')
        if not path:
            return
        info = self._sidecar(keep)
        try:
            save_cycles(path, self.cycles[:, keep], info=info,
                        sample_dist=self.recording.sample_dist)
            average_path = os.path.splitext(path)[0].replace('_cycles', '') + '_average.csv'
            save_average(average_path, self.average(self.cycles, keep, self.sample_mask()),
                         sample_dist=self.recording.sample_dist, info=info)
        except Exception as exc:
            messagebox.showerror('Could not save', str(exc))
            return
        messagebox.showinfo('Saved', f'{int(keep.sum())} periods and their average were saved:'
                                     f'\n\n{path}\n{average_path}')
        self.status_var.set(f'Saved {int(keep.sum())} periods to {os.path.basename(path)}.')

    def _sidecar(self, keep):
        """What is needed to reproduce the saved files."""
        fit = self._fast_fit() if self.choice is not None else None
        mask = self.sample_mask()
        return {
            'App': f'{APP_NAME} (app_simple.py)',
            'Source': self.recording.name,
            'SourcePath': self.recording.path,
            'Period': round(float(self.period), 4),
            'Frequency': round(self.recording.fs / self.period, 4),
            'SampleDist': self.recording.sample_dist,
            'SamplingRate': _number(self.recording.fs),
            'SamplingRateSource': self.acquisition.fs_source,
            'LightFrequency': _number(self.acquisition.stimulus_hz),
            'LightFrequencySource': self.acquisition.stimulus_source,
            'ClockStrength': _number(self.clock_ratio),
            'RhythmFrequency': _number(self.choice.frequency) if self.choice else None,
            'RhythmPipeline': self.rhythm_mode,
            'RhythmSuggested': self.choice.method if self.choice else None,
            'FastTrainRemoved': self.fast_model() is not None,
            'FastTrainFrequency': _number(fit[0].check.train.frequency) if fit else None,
            'FastTrainSuggested': fit[0].worth_applying if fit else None,
            'FastTrainMethod': fit[0].method if fit else None,       # 'direct' or 'phase'
            'FastTrainBeats': int(len(fit[0].parts['centres'])) if fit else None,
            'RhythmBurstsAdded': self.burst_part() is not None,
            'RhythmBurstsBandShare': (_number(self._bursts[1]['share'])
                                      if self.burst_part() is not None else None),
            'Method': self.detector,
            'Knob': round(float(self.knob_var.get()), 3),
            'KnobMeaning': 'Threshold (robust z)',
            'CyclesTotal': int(self.cycles.shape[1]),
            'CyclesKept': int(keep.sum()),
            'RejectedCycles': sorted(int(i) for i in self.rejected),
            'AutoFlagged': [int(i) for i in np.flatnonzero(self.result.mask)],
            'SamplesMasked': mask is not None,
            'MaskedPercent': _number(100 * mask[:, keep].mean()) if mask is not None else None,
            'CycleStarts': [_number(s, 2) for s in self.starts],
        }


def self_test(recording, out_csv):
    """For checking a packaged build without a screen: loads a recording in a hidden window,
    draws every tab, saves, and writes '<out_csv minus .csv>_selftest.txt' ('OK' or the error).
    Usage:  "ERG Cleaner" --selftest <recording.csv> <output_cycles.csv>"""
    report = os.path.splitext(out_csv)[0] + '_selftest.txt'
    try:
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo = lambda *a, **k: None
        errors = []
        messagebox.showerror = lambda *a, **k: errors.append(' '.join(map(str, a)))
        filedialog.asksaveasfilename = lambda **k: out_csv
        app = SimpleApp(root)
        app.load(recording)
        if app.cycles is None:
            raise RuntimeError('the recording was not loaded: ' + '; '.join(errors))
        for tab in TABS:
            app.tabs.select(TABS.index(tab))
            app.redraw(tab)
            texts = [t.get_text() for t in app.figures[tab].texts]
            if any('could not be drawn' in t for t in texts):
                raise RuntimeError(f'{tab}: ' + ' '.join(texts))
        # every view of the Recording tab, with and without the muscle bursts
        app.tabs.select(TABS.index('Recording'))
        for bursts in (False, True):
            app.burst_var.set(bursts)
            app.on_burst_toggle()
            for show in SHOW:
                app.show_var.set(show)
                app.redraw('Recording')
                texts = [t.get_text() for t in app.figures['Recording'].texts]
                if any('could not be drawn' in t for t in texts):
                    raise RuntimeError(f'Recording / {show}: ' + ' '.join(texts))
            app.redraw('Rhythms')
            for shown in AVERAGES:                # the three averages of the Average tab
                app.avg_show.set(shown)
                app.redraw('Average')
                texts = [t.get_text() for t in app.figures['Average'].texts]
                if any('could not be drawn' in t for t in texts):
                    raise RuntimeError(f'Average / {shown}: ' + ' '.join(texts))
        app.avg_show.set(AVERAGES[0])
        app.show_var.set(SHOW[0])
        app.save()
        if errors or not os.path.isfile(out_csv):
            raise RuntimeError('saving failed: ' + '; '.join(errors))
        text = (f'OK\n{app.count_var.get()}\n{app.rhythm_text.get()}\n'
                f'fast train removed: {app.fast_var.get()} ({app.fast_text.get()})\n'
                f'muscle bursts: {app.burst_text.get()}\n')
        root.destroy()
    except Exception as exc:            # written down, since a packaged app has no console
        import traceback
        text = 'FAILED\n' + traceback.format_exc()
    with open(report, 'w', encoding='utf-8') as fh:
        fh.write(text)
    return text.startswith('OK')


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--selftest':
        sys.exit(0 if self_test(sys.argv[2], sys.argv[3]) else 1)
    root = tk.Tk()
    app = SimpleApp(root)
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        root.after(100, lambda: app.load(sys.argv[1]))
    root.mainloop()


if __name__ == '__main__':
    main()
