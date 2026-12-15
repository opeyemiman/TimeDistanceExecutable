import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
import math
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from scipy import stats
import os
import threading
from itertools import product

# Set to False if tooltips still misbehave on macOS
USE_TOOLTIPS = True

# ----------------------------------------------------------------------
# Tooltip (robust version)
# ----------------------------------------------------------------------

class ToolTip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip_window = None
        self._after_id = None
        if not USE_TOOLTIPS:
            return
        widget.bind('<Enter>', self._schedule, add='+')
        widget.bind('<Leave>', self.hide_tip, add='+')
        widget.bind('<ButtonPress>', self.hide_tip, add='+')
        widget.bind('<Destroy>', self._on_destroy, add='+')

    def _schedule(self, event=None):
        self._cancel()
        try:
            self._after_id = self.widget.after(600, self._show)
        except Exception:
            pass

    def _cancel(self):
        if self._after_id:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self):
        self._after_id = None
        if self.tip_window or not self.text:
            return
        try:
            x = self.widget.winfo_rootx() + 15
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 5
            sw = self.widget.winfo_screenwidth()
            sh = self.widget.winfo_screenheight()
            if x + 250 > sw:
                x = sw - 260
            if y + 40 > sh:
                y = self.widget.winfo_rooty() - 35

            tw = tk.Toplevel(self.widget)
            tw.withdraw()
            tw.wm_overrideredirect(True)
            tw.wm_geometry(f"+{x}+{y}")
            try:
                tw.attributes('-topmost', True)
            except Exception:
                pass
            try:
                tw.attributes('-alpha', 0.95)
            except Exception:
                pass
            tw.configure(background='#ffffe0')
            label = tk.Label(tw, text=self.text, justify='left',
                             background='#ffffe0', foreground='black',
                             relief='solid', borderwidth=1, padx=4, pady=2)
            label.pack(fill='both', expand=True)
            tw.deiconify()
            self.tip_window = tw
        except Exception:
            self._destroy()

    def _destroy(self):
        tw = self.tip_window
        self.tip_window = None
        if tw:
            try:
                tw.destroy()
            except Exception:
                pass

    def hide_tip(self, event=None):
        self._cancel()
        self._destroy()

    def _on_destroy(self, event=None):
        self._cancel()
        self._destroy()

# ----------------------------------------------------------------------
# Core SUVAT functions
# ----------------------------------------------------------------------

def all_eom(v=None, u=None, a=None, s=None, t=None):
    knowns = [v, u, a, s, t]
    if knowns.count(None) != 2:
        raise ValueError("Provide exactly three known variables.")

    if v is None and t is None:
        v = math.sqrt(u**2 + 2*a*s) if a != 0 else u
        t = (v - u) / a if a != 0 else (s / v if v != 0 else 0)
    elif u is None and t is None:
        u = math.sqrt(v**2 - 2*a*s) if a != 0 else v
        t = (v - u) / a if a != 0 else (s / v if v != 0 else 0)
    elif a is None and t is None:
        a = (v**2 - u**2) / (2*s) if s != 0 else 0
        t = (v - u) / a if a != 0 else (s / v if v != 0 else 0)
    elif s is None and t is None:
        s = (v**2 - u**2) / (2*a) if a != 0 else u * t
        t = (v - u) / a if a != 0 else (s / u if u != 0 else 0)
    elif v is None and a is None:
        a = (2*(s - u*t)) / (t**2) if t != 0 else 0
        v = u + a*t
    elif u is None and a is None:
        a = (2*(s - v*t)) / (-t**2) if t != 0 else 0
        u = v - a*t
    elif s is None and a is None:
        a = (v - u) / t if t != 0 else 0
        s = (u + v) / 2 * t
    elif v is None and s is None:
        v = u + a*t
        s = u*t + 0.5*a*(t**2)
    elif u is None and s is None:
        u = v - a*t
        s = u*t + 0.5*a*(t**2)
    elif a is None and s is None:
        a = (v - u) / t if t != 0 else 0
        s = (u + v) / 2 * t
    elif u is None and v is None:
        u = (s - 0.5*a*(t**2))/t if t != 0 else 0
        v = u + a*t
    return {'v': v, 'u': u, 'a': a, 's': s, 't': t}

def t_d_single(u_list=None, a_list=None, s_list=None, v_list=None, t_list=None):
    u_list = u_list if u_list is not None else [None]
    a_list = a_list if a_list is not None else [None]
    s_list = s_list if s_list is not None else [None]
    v_list = v_list if v_list is not None else [None]
    t_list = t_list if t_list is not None else [None]
    results = []
    for u, a, s, v, t in product(u_list, a_list, s_list, v_list, t_list):
        try:
            res = all_eom(v=v, u=u, a=a, s=s, t=t)
            results.append(res)
        except ValueError:
            pass
    if not results:
        raise ValueError("No valid combination – exactly three variables must be known.")
    return pd.DataFrame(results)

# ----------------------------------------------------------------------
# Unit conversion
# ----------------------------------------------------------------------

def convert_to_feet_units(values, unit_type):
    unit_type = unit_type.lower()
    conversion_factors = {
        'mph': 1.46667, 'kmph': 0.911344, 'mps': 3.28084,
        'miles': 5280, 'meters': 3.28084, 'yards': 3,
        'mps2': 3.28084, 'kmph2': 0.000084645,
        'g': 32.2, '-g': -32.2,
        'feet': 1, 'fps': 1, 'fps2': 1,
        'seconds': 1, 'minutes': 60, 'hours': 3600
    }
    factor = conversion_factors.get(unit_type)
    if factor is None:
        raise ValueError(f"Unsupported unit type: {unit_type}")
    if isinstance(values, list):
        return [v * factor if v is not None else None for v in values]
    return values * factor if values is not None else None

def convert_from_feet_units(values, target_unit):
    target_unit = target_unit.lower()
    conversion_factors = {
        'mph': 1/1.46667, 'kmph': 1/0.911344, 'mps': 1/3.28084,
        'miles': 1/5280, 'meters': 1/3.28084, 'yards': 1/3,
        'mps2': 1/3.28084, 'kmph2': 1/0.000084645,
        'g': 1/32.2, '-g': -1/32.2,
        'feet': 1, 'fps': 1, 'fps2': 1,
        'seconds': 1, 'minutes': 1/60, 'hours': 1/3600
    }
    factor = conversion_factors.get(target_unit)
    if factor is None:
        raise ValueError(f"Unsupported target unit: {target_unit}")
    if isinstance(values, list):
        return [v * factor if v is not None else None for v in values]
    return values * factor if values is not None else None

# ----------------------------------------------------------------------
# Main Application
# ----------------------------------------------------------------------

class TimeDistanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("OGOP's Time-Distance Calculator")

        # --- Center window & clamp to screen --------------------------
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        width  = min(1150, int(screen_w * 0.8))
        height = min(780,  int(screen_h * 0.8))
        x = (screen_w - width) // 2
        y = (screen_h - height) // 2
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.minsize(800, 550)

        self.df = None

        self.mode_vars = {}
        self.unit_vars = {}
        self.entry_widgets = {}
        self.entry_frames = {}

        self.variable_keys = ['s', 'u', 'v', 't', 'a']
        self.variable_labels = ['Displacement (s)', 'Initial Velocity (u)',
                                'Final Velocity (v)', 'Time (t)', 'Acceleration (a)']

        self.out_dist_unit = tk.StringVar(value='feet')
        self.out_speed_unit = tk.StringVar(value='fps')
        self.out_accel_unit = tk.StringVar(value='fps2')
        self.out_time_unit = tk.StringVar(value='seconds')

        self._input_canvas = None
        self._canvas_window = None

        self.create_widgets()

    # ------------------------------------------------------------------
    # UI Creation (grid-based, proper hierarchy)
    # ------------------------------------------------------------------

    def create_widgets(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True)

        # ----- Tab 1: Calculate -----
        calc_frame = ttk.Frame(self.notebook)
        self.notebook.add(calc_frame, text='Calculate')

        calc_frame.columnconfigure(0, weight=1)
        calc_frame.rowconfigure(0, weight=1)   # input area
        calc_frame.rowconfigure(4, weight=2)   # results area

        # --- Row 0: scrollable input area -----------------------------
        input_container = ttk.Frame(calc_frame)
        input_container.grid(row=0, column=0, sticky='nsew', padx=5, pady=(5, 0))
        input_container.columnconfigure(0, weight=1)
        input_container.rowconfigure(0, weight=1)

        input_canvas = tk.Canvas(input_container, borderwidth=0, highlightthickness=0)
        input_scrollbar = ttk.Scrollbar(input_container, orient='vertical',
                                        command=input_canvas.yview)
        input_canvas.configure(yscrollcommand=input_scrollbar.set)

        self.input_frame = ttk.Frame(input_canvas)
        self._canvas_window = input_canvas.create_window(
            (0, 0), window=self.input_frame, anchor='nw')

        input_canvas.grid(row=0, column=0, sticky='nsew')
        input_scrollbar.grid(row=0, column=1, sticky='ns')

        self._input_canvas = input_canvas

        # Keep scrollregion in sync with content
        self.input_frame.bind(
            '<Configure>',
            lambda e: input_canvas.configure(scrollregion=input_canvas.bbox('all')))

        # Keep inner frame the same width as the canvas
        input_canvas.bind(
            '<Configure>',
            lambda e: input_canvas.itemconfig(self._canvas_window, width=e.width))

        # Mouse-wheel scrolling (works on macOS + Windows)
        def _on_mousewheel(event):
            try:
                w = event.widget
                in_canvas = False
                while w is not None:
                    if w is input_canvas or w is self.input_frame:
                        in_canvas = True
                        break
                    w = getattr(w, 'master', None)
                if in_canvas:
                    delta = event.delta
                    if abs(delta) >= 120:
                        delta = delta // 120
                    input_canvas.yview_scroll(int(-1 * delta), 'units')
            except Exception:
                pass

        self.root.bind_all('<MouseWheel>', _on_mousewheel)

        # Build the five input rows
        self.build_input_rows()

        # --- Row 1: Output units --------------------------------------
        out_frame = ttk.LabelFrame(calc_frame, text='Output Units')
        out_frame.grid(row=1, column=0, sticky='ew', padx=5, pady=5)
        self.create_output_unit_row(out_frame)

        # --- Row 2: Progress bar + status -----------------------------
        progress_frame = ttk.Frame(calc_frame)
        progress_frame.grid(row=2, column=0, sticky='ew', padx=5, pady=2)
        progress_frame.columnconfigure(0, weight=1)

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var,
                                            maximum=100)
        self.progress_bar.grid(row=0, column=0, sticky='ew')
        self.status_label = ttk.Label(progress_frame, text='Ready')
        self.status_label.grid(row=1, column=0, sticky='w')

        # --- Row 3: Compute button ------------------------------------
        self.compute_btn = ttk.Button(calc_frame, text='Compute',
                                      command=self.start_compute)
        self.compute_btn.grid(row=3, column=0, pady=5)
        ToolTip(self.compute_btn,
                "Run computation (enabled when exactly two variables are Unknown).")
        self.update_compute_button_state()

        # --- Row 4: Results table -------------------------------------
        result_frame = ttk.LabelFrame(calc_frame, text='Results')
        result_frame.grid(row=4, column=0, sticky='nsew', padx=5, pady=5)
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(0, weight=1)

        self.tree = ttk.Treeview(result_frame, show='headings')
        self.tree_scroll_y = ttk.Scrollbar(result_frame, orient='vertical',
                                           command=self.tree.yview)
        self.tree_scroll_x = ttk.Scrollbar(result_frame, orient='horizontal',
                                           command=self.tree.xview)
        self.tree.configure(yscrollcommand=self.tree_scroll_y.set,
                            xscrollcommand=self.tree_scroll_x.set)
        self.tree.grid(row=0, column=0, sticky='nsew')
        self.tree_scroll_y.grid(row=0, column=1, sticky='ns')
        self.tree_scroll_x.grid(row=1, column=0, sticky='ew')

        # ----- Tab 2: Statistical Query -----
        self.query_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.query_frame, text='Statistical Query')
        self.query_container = ttk.Frame(self.query_frame)
        self.query_container.pack(fill='both', expand=True, padx=10, pady=10)

        # ----- Tab 3: Export -----
        self.export_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.export_frame, text='Export')
        self.export_container = ttk.Frame(self.export_frame)
        self.export_container.pack(fill='both', expand=True, padx=10, pady=10)

        # ----- Tab 4: Help -----
        help_frame = ttk.Frame(self.notebook)
        self.notebook.add(help_frame, text='Help')
        self.create_help_tab(help_frame)

        self.query_built = False
        self.export_built = False

    # ------------------------------------------------------------------
    # Build input rows
    # ------------------------------------------------------------------

    def build_input_rows(self):
        for child in self.input_frame.winfo_children():
            child.destroy()

        self.mode_vars = {}
        self.unit_vars = {}
        self.entry_widgets = {}
        self.entry_frames = {}

        unit_options = {
            's': ['feet','meters','yards','miles'],
            'u': ['fps','mph','mps','kmph'],
            'v': ['fps','mph','mps','kmph'],
            't': ['seconds','minutes','hours'],
            'a': ['fps2','mps2','kmph2','g','-g']
        }

        for key, label in zip(self.variable_keys, self.variable_labels):
            self.create_variable_row(self.input_frame, label, key, unit_options[key])

        self.update_compute_button_state()

    def create_variable_row(self, parent, label_text, var_key, unit_options):
        frame = ttk.Frame(parent)
        frame.pack(fill='x', pady=2)

        lbl = ttk.Label(frame, text=label_text + ':', width=18)
        lbl.pack(side='left')
        ToolTip(lbl, f"Variable: {label_text}")

        mode_var = tk.StringVar(value='Single')
        mode_dd = ttk.Combobox(frame, textvariable=mode_var,
                               values=['Single', 'Comma list', 'Range', 'Linspace', 'Unknown'],
                               state='readonly', width=12)
        mode_dd.pack(side='left', padx=5)
        ToolTip(mode_dd, "Choose how to enter values, or 'Unknown' to compute this variable.")
        self.mode_vars[var_key] = mode_var

        entry_frame = ttk.Frame(frame)
        entry_frame.pack(side='left', fill='x', expand=True, padx=5)
        self.entry_frames[var_key] = entry_frame
        self.entry_widgets[var_key] = []

        def update_entries(*args):
            for w in entry_frame.winfo_children():
                w.destroy()
            self.entry_widgets[var_key].clear()

            mode = mode_var.get()
            if mode == 'Unknown':
                lbl2 = ttk.Label(entry_frame, text='(unknown)', foreground='gray')
                lbl2.pack(side='left')
                self.entry_widgets[var_key].append(lbl2)
            else:
                if mode == 'Single':
                    e = ttk.Entry(entry_frame, width=15)
                    e.pack(side='left')
                    e.insert(0, '0')
                    self.entry_widgets[var_key].append(e)
                elif mode == 'Comma list':
                    e = ttk.Entry(entry_frame, width=30)
                    e.pack(side='left')
                    e.insert(0, '0,1,2')
                    self.entry_widgets[var_key].append(e)
                elif mode == 'Range':
                    e1 = ttk.Entry(entry_frame, width=8)
                    e1.insert(0, '0'); e1.pack(side='left')
                    ttk.Label(entry_frame, text=' to ').pack(side='left')
                    e2 = ttk.Entry(entry_frame, width=8)
                    e2.insert(0, '10'); e2.pack(side='left')
                    ttk.Label(entry_frame, text=' step ').pack(side='left')
                    e3 = ttk.Entry(entry_frame, width=8)
                    e3.insert(0, '1'); e3.pack(side='left')
                    self.entry_widgets[var_key] = [e1, e2, e3]
                else:  # Linspace
                    e1 = ttk.Entry(entry_frame, width=8)
                    e1.insert(0, '0'); e1.pack(side='left')
                    ttk.Label(entry_frame, text=' to ').pack(side='left')
                    e2 = ttk.Entry(entry_frame, width=8)
                    e2.insert(0, '10'); e2.pack(side='left')
                    ttk.Label(entry_frame, text=' points ').pack(side='left')
                    e3 = ttk.Entry(entry_frame, width=8)
                    e3.insert(0, '5'); e3.pack(side='left')
                    self.entry_widgets[var_key] = [e1, e2, e3]
            self.update_compute_button_state()

        mode_var.trace_add('write', update_entries)
        update_entries()

        unit_var = tk.StringVar(value=unit_options[0] if unit_options else 'feet')
        unit_dd = ttk.Combobox(frame, textvariable=unit_var, values=unit_options,
                               state='readonly', width=10)
        unit_dd.pack(side='left', padx=5)
        ToolTip(unit_dd, "Select the unit for this input.")
        self.unit_vars[var_key] = unit_var

    # ------------------------------------------------------------------
    # Output unit row
    # ------------------------------------------------------------------

    def create_output_unit_row(self, parent):
        frame = ttk.Frame(parent)
        frame.pack(fill='x', padx=5, pady=2)

        ttk.Label(frame, text='Distance:').pack(side='left')
        dist_out = ttk.Combobox(frame, textvariable=self.out_dist_unit,
                                values=['feet','meters','yards','miles'],
                                state='readonly', width=8)
        dist_out.pack(side='left', padx=5)
        ToolTip(dist_out, "Output unit for displacement")

        ttk.Label(frame, text='Speed:').pack(side='left', padx=(10, 0))
        speed_out = ttk.Combobox(frame, textvariable=self.out_speed_unit,
                                 values=['fps','mph','mps','kmph'],
                                 state='readonly', width=8)
        speed_out.pack(side='left', padx=5)
        ToolTip(speed_out, "Output unit for velocities")

        ttk.Label(frame, text='Accel.:').pack(side='left', padx=(10, 0))
        accel_out = ttk.Combobox(frame, textvariable=self.out_accel_unit,
                                 values=['fps2','mps2','kmph2','g','-g'],
                                 state='readonly', width=8)
        accel_out.pack(side='left', padx=5)
        ToolTip(accel_out, "Output unit for acceleration")

        ttk.Label(frame, text='Time:').pack(side='left', padx=(10, 0))
        time_out = ttk.Combobox(frame, textvariable=self.out_time_unit,
                                values=['seconds','minutes','hours'],
                                state='readonly', width=8)
        time_out.pack(side='left', padx=5)
        ToolTip(time_out, "Output unit for time")

    # ------------------------------------------------------------------
    # Compute button state
    # ------------------------------------------------------------------

    def update_compute_button_state(self):
        if not hasattr(self, 'compute_btn'):
            return
        unknown_count = sum(1 for key in self.mode_vars
                            if self.mode_vars[key].get() == 'Unknown')
        if unknown_count == 2:
            self.compute_btn.config(state='normal')
            self.status_label.config(text='Ready to compute (2 unknowns)')
        else:
            self.compute_btn.config(state='disabled')
            self.status_label.config(text=f'{unknown_count} unknowns – need exactly 2')

    # ------------------------------------------------------------------
    # Parse values
    # ------------------------------------------------------------------

    def get_values_for_var(self, var_key):
        mode = self.mode_vars[var_key].get()
        if mode == 'Unknown':
            return [None]

        entries = self.entry_widgets[var_key]
        try:
            if mode == 'Single':
                val_str = entries[0].get().strip()
                if val_str == '':
                    return [None]
                return [float(val_str)]
            elif mode == 'Comma list':
                text = entries[0].get().strip()
                if text == '':
                    return [None]
                parts = [p.strip() for p in text.split(',') if p.strip() != '']
                if not parts:
                    return [None]
                return [float(p) for p in parts]
            elif mode == 'Range':
                start = float(entries[0].get().strip() or '0')
                stop  = float(entries[1].get().strip() or '10')
                step  = float(entries[2].get().strip() or '1')
                if step == 0:
                    return [start]
                return np.arange(start, stop + step, step).tolist()
            else:  # Linspace
                start = float(entries[0].get().strip() or '0')
                stop  = float(entries[1].get().strip() or '10')
                num   = int(entries[2].get().strip() or '5')
                if num <= 0:
                    return [start]
                return np.linspace(start, stop, num).tolist()
        except ValueError:
            return [None]

    # ------------------------------------------------------------------
    # Compute (threaded)
    # ------------------------------------------------------------------

    def start_compute(self):
        self.compute_btn.config(state='disabled')
        self.progress_var.set(0)
        self.status_label.config(text='Computing...')
        threading.Thread(target=self.compute, daemon=True).start()

    def compute(self):
        try:
            values_dict = {}
            for key in self.variable_keys:
                values_dict[key] = self.get_values_for_var(key)

            unknown_count = sum(1 for v in values_dict.values()
                                if len(v) == 1 and v[0] is None)
            if unknown_count != 2:
                raise ValueError(
                    f"Exactly two variables must be Unknown (you have {unknown_count}).")

            for key in self.variable_keys:
                unit = self.unit_vars[key].get()
                values_dict[key] = convert_to_feet_units(values_dict[key], unit)

            u, v, a, s, t = (values_dict['u'], values_dict['v'], values_dict['a'],
                             values_dict['s'], values_dict['t'])
            df = t_d_single(u_list=u, a_list=a, s_list=s, v_list=v, t_list=t)

            df['s'] = convert_from_feet_units(df['s'], self.out_dist_unit.get())
            df['u'] = convert_from_feet_units(df['u'], self.out_speed_unit.get())
            df['v'] = convert_from_feet_units(df['v'], self.out_speed_unit.get())
            df['t'] = convert_from_feet_units(df['t'], self.out_time_unit.get())
            df['a'] = convert_from_feet_units(df['a'], self.out_accel_unit.get())

            self.df = df
            self.root.after(0, self.finish_compute, df)

        except Exception as e:
            self.root.after(0, self.compute_error, str(e))

    def finish_compute(self, df):
        self.update_results_table(df)
        self.build_query_tab(df)
        self.build_export_tab(df)
        self.progress_var.set(100)
        self.status_label.config(text=f'Computed {len(df)} rows.')
        self.compute_btn.config(state='normal')

    def compute_error(self, err_msg):
        if "exactly three variables must be known" in err_msg or \
           "exactly two variables must be Unknown" in err_msg:
            msg = ("You must set exactly TWO variables to 'Unknown' "
                   "and provide values for the other three.")
        elif "unsupported unit" in err_msg.lower():
            msg = "One of the selected units is not supported. Please choose a valid unit."
        elif "could not convert" in err_msg.lower() or "invalid literal" in err_msg.lower():
            msg = "One of the input values is not a valid number. Please check your entries."
        else:
            msg = f"An error occurred:\n{err_msg}"
        messagebox.showerror("Computation Error", msg)
        self.status_label.config(text='Error')
        self.compute_btn.config(state='normal')
        self.progress_var.set(0)

    # ------------------------------------------------------------------
    # Results table
    # ------------------------------------------------------------------

    def update_results_table(self, df):
        for col in self.tree['columns']:
            self.tree.heading(col, text='')
            self.tree.column(col, width=0)
        self.tree['columns'] = tuple(df.columns)
        for col in df.columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=100, anchor='center')
        for row in self.tree.get_children():
            self.tree.delete(row)
        for _, row in df.iterrows():
            values = [f"{v:.4f}" if isinstance(v, (int, float)) else str(v)
                      for v in row]
            self.tree.insert('', 'end', values=values)

    # ------------------------------------------------------------------
    # Clear all
    # ------------------------------------------------------------------

    def clear_all(self):
        for row in self.tree.get_children():
            self.tree.delete(row)
        self.df = None
        self.progress_var.set(0)
        self.status_label.config(text='Cleared')
        for widget in self.query_container.winfo_children():
            widget.destroy()
        for widget in self.export_container.winfo_children():
            widget.destroy()
        self.query_built = False
        self.export_built = False

    # ------------------------------------------------------------------
    # Query tab
    # ------------------------------------------------------------------

    def build_query_tab(self, df):
        for widget in self.query_container.winfo_children():
            widget.destroy()
        if df is None or df.empty:
            ttk.Label(self.query_container, text='No data.').pack()
            return

        cols_frame = ttk.LabelFrame(self.query_container, text='Select columns')
        cols_frame.pack(fill='x', pady=5)

        self.query_col_vars = []
        for col in df.columns:
            var = tk.BooleanVar(value=False)
            ttk.Checkbutton(cols_frame, text=col, variable=var).pack(anchor='w')
            self.query_col_vars.append((col, var))

        opts_frame = ttk.Frame(self.query_container)
        opts_frame.pack(fill='x', pady=5)

        ttk.Label(opts_frame, text='Percentile:').pack(side='left')
        self.query_percentile = tk.DoubleVar(value=50.0)
        ttk.Spinbox(opts_frame, from_=0.0, to=100.0, increment=0.1,
                    textvariable=self.query_percentile, width=6).pack(side='left', padx=5)

        self.query_ci = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts_frame, text='95% CI', variable=self.query_ci).pack(side='left', padx=10)

        ttk.Button(self.query_container, text='Run Query',
                   command=self.run_query).pack(pady=5)

        self.query_output = tk.Text(self.query_container, height=12, wrap=tk.WORD)
        self.query_output.pack(fill='both', expand=True, pady=5)
        scroll = ttk.Scrollbar(self.query_output, orient='vertical',
                               command=self.query_output.yview)
        self.query_output.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')

        self.query_built = True

    def run_query(self):
        if self.df is None:
            messagebox.showwarning('No data', 'Compute results first.')
            return
        selected = [col for col, var in self.query_col_vars if var.get()]
        if not selected:
            messagebox.showwarning('No columns', 'Select at least one column.')
            return

        self.query_output.delete(1.0, tk.END)
        percentile = self.query_percentile.get()
        include_ci = self.query_ci.get()

        self.query_output.insert(tk.END, f"📊 Statistics (percentile = {percentile}%)\n\n")

        for col in selected:
            data = self.df[col].dropna()
            n = len(data)
            if not np.issubdtype(data.dtype, np.number):
                self.query_output.insert(tk.END, f"❌ '{col}' not numeric.\n\n")
                continue

            mean = data.mean(); median = data.median(); std = data.std()
            var = data.var(); data_range = data.max() - data.min()
            mode = data.mode().tolist()
            q25 = np.percentile(data, 25); q75 = np.percentile(data, 75)
            custom_q = np.percentile(data, percentile)

            self.query_output.insert(tk.END, f"📈 {col}\n")
            self.query_output.insert(tk.END, f"  n = {n}\n")
            self.query_output.insert(tk.END, f"  Mean = {mean:.4f}\n")
            self.query_output.insert(tk.END, f"  Median = {median:.4f}\n")
            self.query_output.insert(tk.END, f"  Std Dev = {std:.4f}\n")
            self.query_output.insert(tk.END, f"  Variance = {var:.4f}\n")
            self.query_output.insert(tk.END, f"  Range = {data_range:.4f}\n")
            self.query_output.insert(tk.END, f"  Mode = {mode}\n")
            self.query_output.insert(tk.END, f"  25th %ile = {q25:.4f}\n")
            self.query_output.insert(tk.END, f"  75th %ile = {q75:.4f}\n")
            self.query_output.insert(tk.END, f"  {percentile}th %ile = {custom_q:.4f}\n")

            if include_ci:
                if n < 10:
                    self.query_output.insert(tk.END, "  ⚠️ Too few samples for reliable CI.\n")
                else:
                    sem = stats.sem(data)
                    ci = stats.t.interval(0.95, df=n-1, loc=mean, scale=sem)
                    self.query_output.insert(tk.END,
                        f"  95% CI = [{ci[0]:.4f}, {ci[1]:.4f}]\n")

            self.query_output.insert(tk.END, "  🧭 Sample size advice: ")
            if n < 10:       self.query_output.insert(tk.END, "very small, interpret with caution.\n")
            elif n < 30:     self.query_output.insert(tk.END, "small, estimates may vary.\n")
            elif n < 100:    self.query_output.insert(tk.END, "moderate reliability.\n")
            else:            self.query_output.insert(tk.END, "large, statistically robust.\n")
            self.query_output.insert(tk.END, "-" * 50 + "\n\n")

    # ------------------------------------------------------------------
    # Export tab
    # ------------------------------------------------------------------

    def build_export_tab(self, df):
        for widget in self.export_container.winfo_children():
            widget.destroy()
        if df is None or df.empty:
            ttk.Label(self.export_container, text='No data.').pack()
            return

        cols_frame = ttk.LabelFrame(self.export_container, text='Select columns')
        cols_frame.pack(fill='x', pady=5)

        self.export_col_vars = []
        for col in df.columns:
            var = tk.BooleanVar(value=False)
            ttk.Checkbutton(cols_frame, text=col, variable=var).pack(anchor='w')
            self.export_col_vars.append((col, var))

        fmt_frame = ttk.LabelFrame(self.export_container, text='Export formats')
        fmt_frame.pack(fill='x', pady=5)

        self.export_csv  = tk.BooleanVar(value=False)
        self.export_hist = tk.BooleanVar(value=False)
        self.export_list = tk.BooleanVar(value=False)

        ttk.Checkbutton(fmt_frame, text='CSV', variable=self.export_csv).pack(anchor='w')
        ttk.Checkbutton(fmt_frame, text='Histogram (PNG + CSV data)',
                        variable=self.export_hist).pack(anchor='w')
        ttk.Checkbutton(fmt_frame, text='Comma-separated list',
                        variable=self.export_list).pack(anchor='w')

        bin_frame = ttk.Frame(self.export_container)
        bin_frame.pack(fill='x', pady=5)
        ttk.Label(bin_frame, text='Histogram bins:').pack(side='left')
        self.export_bins = tk.IntVar(value=10)
        ttk.Spinbox(bin_frame, from_=1, to=500, increment=5,
                    textvariable=self.export_bins, width=6).pack(side='left', padx=5)

        ttk.Button(self.export_container, text='Export',
                   command=self.run_export).pack(pady=5)

        self.export_output = tk.Text(self.export_container, height=8, wrap=tk.WORD)
        self.export_output.pack(fill='both', expand=True, pady=5)
        scroll = ttk.Scrollbar(self.export_output, orient='vertical',
                               command=self.export_output.yview)
        self.export_output.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')

        self.export_built = True

    def run_export(self):
        if self.df is None:
            messagebox.showwarning('No data', 'Compute results first.')
            return

        selected = [col for col, var in self.export_col_vars if var.get()]
        if not selected:
            messagebox.showwarning('No columns', 'Select at least one column.')
            return

        formats = []
        if self.export_csv.get():  formats.append('csv')
        if self.export_hist.get(): formats.append('hist')
        if self.export_list.get(): formats.append('list')
        if not formats:
            messagebox.showwarning('No format', 'Select at least one export format.')
            return

        self.export_output.delete(1.0, tk.END)
        bins = self.export_bins.get()
        if 'hist' in formats:
            os.makedirs('histograms', exist_ok=True)

        for col in selected:
            data = self.df[col].dropna()
            if not np.issubdtype(data.dtype, np.number):
                self.export_output.insert(tk.END, f"❌ '{col}' not numeric, skipped.\n")
                continue

            if 'csv' in formats:
                filename = f"{col}_export.csv"
                self.df[[col]].to_csv(filename, index=False)
                self.export_output.insert(tk.END, f"✅ CSV saved: {filename}\n")

            if 'list' in formats:
                vals = ', '.join(map(str, data.tolist()))
                self.export_output.insert(tk.END, f"{col}: {vals}\n")

            if 'hist' in formats:
                counts, edges = np.histogram(data, bins=bins)
                plt.figure()
                plt.hist(data, bins=bins, edgecolor='black')
                plt.title(f'Histogram of {col}')
                plt.xlabel(col); plt.ylabel('Frequency'); plt.grid(True)
                img_path = f"histograms/{col}_histogram.png"
                plt.savefig(img_path); plt.close()
                self.export_output.insert(tk.END, f"📊 Histogram image: {img_path}\n")
                hist_df = pd.DataFrame({'Bin Start': edges[:-1],
                                        'Bin End': edges[1:],
                                        'Count': counts})
                csv_path = f"histograms/{col}_histogram_data.csv"
                hist_df.to_csv(csv_path, index=False)
                self.export_output.insert(tk.END, f"   Histogram data: {csv_path}\n")

        self.export_output.insert(tk.END, "\nExport complete.\n")

    # ------------------------------------------------------------------
    # Help tab
    # ------------------------------------------------------------------

    def create_help_tab(self, parent):
        text_widget = tk.Text(parent, wrap=tk.WORD, padx=10, pady=10)
        scroll = ttk.Scrollbar(parent, orient='vertical', command=text_widget.yview)
        text_widget.configure(yscrollcommand=scroll.set)
        text_widget.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')

        help_content = """
OGOP's Time-Distance Calculator

This tool solves the SUVAT equations for any two unknowns given three known values.

FEATURES:
• Choose input mode per variable: Single, Comma list, Range, Linspace, or Unknown.
• Progress bar and status updates.
• Statistical queries (percentiles, confidence intervals, diagnostics).
• Export as CSV, histogram images, or comma lists.

HOW TO USE:
1. Set exactly TWO variables to "Unknown" – these will be computed.
2. For the other three variables, choose a data-entry mode and fill in the values.
3. Click Compute.
4. View results in the table. Switch to Query or Export tabs for further analysis.

SUVAT EQUATIONS (constant acceleration):
  v = u + a t
  s = (u + v)/2 * t
  s = u t + ½ a t²
  v² = u² + 2 a s
  s = v t - ½ a t²

Variables:
  s = displacement, u = initial velocity, v = final velocity,
  a = acceleration, t = time.

Units are fully convertible (feet/meters, fps/mph, etc.).
All internal calculations use consistent feet-based units.

If you encounter an error, check:
- Exactly two variables are set to "Unknown".
- All entered values are valid numbers.
- The units are appropriate for the variable type.
        """
        text_widget.insert(tk.END, help_content)
        text_widget.configure(state='disabled')

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

if __name__ == '__main__':
    root = tk.Tk()
    app = TimeDistanceApp(root)
    root.mainloop()