import customtkinter as ctk
from tkinter import filedialog, messagebox, simpledialog
import numpy as np
import math
import matplotlib.pyplot as plt
from test_fourier import test_dft_operation, test_idft_operation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")


# =========================================================
# SIGNAL FUNCTIONS (Requested Implementation)
# =========================================================

# READ SIGNAL
def read_signal(filename):
    indices = []
    samples = []

    with open(filename, "r") as file:
        # Skip the first 3 lines
        file.readline()
        file.readline()
        file.readline()

        for line in file:
            line = line.strip()
            if not line:
                continue
            index, value = line.split()
            indices.append(int(index))
            samples.append(float(value))

    return indices, samples


# ADD SIGNALS
def add_signals(*signals):
    result_indices = []
    result_samples = []

    # Get all indices from all signals
    all_indices = set()

    for indices, samples in signals:
        all_indices.update(indices)

    all_indices = sorted(all_indices)

    # Add the values at each index
    for index in all_indices:
        total = 0

        for indices, samples in signals:
            if index in indices:
                position = indices.index(index)
                total += samples[position]

        result_indices.append(index)
        result_samples.append(total)

    return result_indices, result_samples


# MULTIPLY SIGNAL
def multiply_signal(indices, samples, constant):
    result_indices = indices.copy()
    result_samples = []

    for sample in samples:
        result_samples.append(sample * constant)

    return result_indices, result_samples


# SUBTRACT SIGNALS
def subtract_signals(*signals):
    # Start with the first signal
    result_indices, result_samples = signals[0]

    # Subtract every signal after the first one
    for signal in signals[1:]:
        indices, samples = signal

        # Multiply the current signal by -1
        negative_indices, negative_samples = multiply_signal(
            indices,
            samples,
            -1
        )

        # Add the negative signal to the current result
        result_indices, result_samples = add_signals(
            (result_indices, result_samples),
            (negative_indices, negative_samples)
        )

    return result_indices, result_samples


# SHIFT SIGNAL
def shift_signal(indices, samples, k):
    result_indices = []

    for index in indices:
        result_indices.append(index - k)

    result_samples = samples.copy()

    return result_indices, result_samples


# FOLD SIGNAL
def fold_signal(indices, samples):
    result_indices = []

    for index in indices:
        result_indices.append(-index)

    result_indices.sort()

    result_samples = []

    for index in result_indices:
        original_index = -index
        position = indices.index(original_index)
        result_samples.append(samples[position])

    return result_indices, result_samples


# =========================================================
# APPLICATION SETUP
# =========================================================

root = ctk.CTk()
root.title("Signal Processing Framework")
root.geometry("1250x750")
root.minsize(1000, 650)

signals = []
# Generated signals are stored separately from signals loaded from files.
generated_signals = []

container = ctk.CTkFrame(root, fg_color="transparent")
container.pack(fill="both", expand=True)


def clear_page():
    for widget in container.winfo_children():
        widget.destroy()


def make_header(page_title, subtitle="Signal Processing Framework"):
    header = ctk.CTkFrame(container, height=90, corner_radius=0)
    header.pack(fill="x")
    header.pack_propagate(False)

    ctk.CTkLabel(
        header, text="∿", font=("Arial", 28, "bold"),
        text_color="#1f6aa5"
    ).pack(side="left", padx=(20, 10), pady=14)

    text_frame = ctk.CTkFrame(header, fg_color="transparent")
    text_frame.pack(side="left", pady=14)

    ctk.CTkLabel(
        text_frame, text=page_title, font=("Arial", 18, "bold")
    ).pack(anchor="w")

    ctk.CTkLabel(
        text_frame, text=subtitle, font=("Arial", 11),
        text_color="gray"
    ).pack(anchor="w", pady=(2, 0))


def make_button(parent, text, command, primary=True, width=None):
    kwargs = {"font": ("Arial", 11, "bold"), "height": 35}
    if width is not None:
        kwargs["width"] = width

    if primary:
        button = ctk.CTkButton(parent, text=text, command=command, **kwargs)
    else:
        button = ctk.CTkButton(parent, text=text, command=command, fg_color="transparent", border_width=1, **kwargs)
    return button


def make_card(parent, title, description):
    card = ctk.CTkFrame(parent, corner_radius=10)

    ctk.CTkLabel(card, text=title, font=("Arial", 14, "bold")).pack(anchor="w", padx=15, pady=(15, 5))
    ctk.CTkLabel(card, text=description, font=("Arial", 11), text_color="gray", justify="left", wraplength=260).pack(
        anchor="w", padx=15, pady=(0, 15)
    )
    return card


def show_home():
    clear_page()
    make_header("Signal Processing Framework", "Analyze, generate and visualize signals")

    content = ctk.CTkFrame(container, fg_color="transparent")
    content.pack(fill="both", expand=True, padx=35, pady=30)

    ctk.CTkLabel(content, text="Welcome", font=("Arial", 22, "bold")).pack(anchor="w")
    ctk.CTkLabel(
        content, text="Choose a workspace to get started.",
        font=("Arial", 11), text_color="gray"
    ).pack(anchor="w", pady=(5, 20))

    cards = ctk.CTkFrame(content, fg_color="transparent")
    cards.pack(fill="x")

    operations_card = make_card(
        cards, "Signal Operations",
        "Load signals and perform addition, subtraction, multiplication, shifting and folding."
    )
    operations_card.grid(row=0, column=0, padx=(0, 10), sticky="nsew")
    make_button(operations_card, "Open Operations →", show_operations).pack(
        anchor="w", padx=15, pady=(0, 15), fill="x"
    )

    generation_card = make_card(
        cards, "Signal Generation",
        "Create sinusoidal signals by choosing sine or cosine, amplitude, phase and frequencies."
    )
    generation_card.grid(row=0, column=1, padx=5, sticky="nsew")
    make_button(generation_card, "Open Generation →", show_generation).pack(
        anchor="w", padx=15, pady=(0, 15), fill="x"
    )

    display_card = make_card(
        cards, "Signal Display",
        "Display loaded or generated signals as continuous curves, discrete samples, or both."
    )
    display_card.grid(row=0, column=2, padx=(10, 0), sticky="nsew")
    make_button(display_card, "Open Display →", show_display).pack(
        anchor="w", padx=15, pady=(0, 15), fill="x"
    )

    quantization_card = make_card(
        cards, "Quantization (Task 3)",
        "Quantize a loaded signal using a chosen number of bits or levels, and view encoded values, quantized samples and quantization error."
    )
    quantization_card.grid(row=1, column=0, padx=(0, 10), pady=12, sticky="nsew")
    make_button(quantization_card, "Open Quantization →", show_quantization).pack(
        anchor="w", padx=15, pady=(0, 15), fill="x"
    )

    # Task 4 is an independent page; previous cards and features remain unchanged.
    task4_card = make_card(
        cards, "Task 4 - Signal Filtering",
        "Moving average, first/second derivative, convolution and output plots."
    )
    task4_card.grid(row=1, column=1, padx=5, pady=12, sticky="nsew")
    make_button(task4_card, "Open Task 4 →", show_task4).pack(
        anchor="w", padx=15, pady=(0, 15), fill="x"
    )

    fourier_card = make_card(
        cards, "Task 5 - Fourier Transform",
        "Apply DFT, view frequency-amplitude and frequency-phase plots, and reconstruct signals using IDFT."
    )
    fourier_card.grid(row=1, column=2, padx=(10, 0), pady=12, sticky="nsew")
    make_button(fourier_card, "Open Fourier →", show_fourier).pack(
        anchor="w", padx=15, pady=(0, 15), fill="x"
    )

    for column in range(3):
        cards.grid_columnconfigure(column, weight=1, uniform="cards")


# =========================================================
# PROFESSIONAL EMBEDDED PLOTTING HELPER
# =========================================================

def apply_modern_plot_style(fig, ax):
    is_dark = ctk.get_appearance_mode() == "Dark"

    bg_color = "#2b2b2b" if is_dark else "#ffffff"
    text_color = "#dce4ee" if is_dark else "#222222"
    grid_color = "#404040" if is_dark else "#e0e0e0"

    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    ax.tick_params(colors=text_color, labelsize=9)
    ax.xaxis.label.set_color(text_color)
    ax.yaxis.label.set_color(text_color)
    ax.title.set_color(text_color)

    for spine in ax.spines.values():
        spine.set_color(grid_color)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.4, color=grid_color)


def embed_figure_in_frame(fig, parent_frame):
    for widget in parent_frame.winfo_children():
        widget.destroy()
    canvas = FigureCanvasTkAgg(fig, master=parent_frame)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)
    plt.close(fig)


def plot_file_signal(
        indices,
        samples,
        title,
        parent_frame,
        representation="discrete"
):
    fig, ax = plt.subplots(figsize=(5, 4))

    if representation == "continuous":
        ax.plot(
            indices,
            samples,
            color="#1f6aa5",
            linewidth=2
        )
    else:
        markerline, stemlines, baseline = ax.stem(
            indices,
            samples
        )
        plt.setp(markerline, markersize=4, color="#1f6aa5")
        plt.setp(stemlines, linewidth=1.5, color="#1f6aa5")
        plt.setp(baseline, linewidth=1, color="gray")

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Index / Time", fontsize=9)
    ax.set_ylabel("Amplitude", fontsize=9)

    apply_modern_plot_style(fig, ax)
    fig.tight_layout()
    embed_figure_in_frame(fig, parent_frame)


# =========================================================
# OPERATIONS PAGE
# =========================================================

loaded_plot_frame = None
result_plot_frame = None
selected_loaded_signal_var = None
loaded_menu = None


def load_signals():
    global signals
    files = filedialog.askopenfilenames(
        title="Select Signal Text Files",
        filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
    )
    if not files:
        return

    loaded = []
    try:
        for filename in files:
            loaded.append(read_signal(filename))
    except Exception as error:
        messagebox.showerror("File Error", f"Could not load signals:\n{error}")
        return

    signals = loaded
    messagebox.showinfo("Success", f"{len(signals)} signal(s) loaded.")
    update_loaded_count()
    update_loaded_menu()


def update_loaded_count():
    if "loaded_count_label" in globals() and loaded_count_label.winfo_exists():
        loaded_count_label.configure(
            text=f"Loaded signals: {len(signals)}"
        )


def update_loaded_menu():
    global loaded_menu, selected_loaded_signal_var
    if signals:
        choices = [f"Signal {i + 1}" for i in range(len(signals))]
        selected_loaded_signal_var.set(choices[0])
        loaded_menu.configure(values=choices)
    else:
        selected_loaded_signal_var.set("No signals loaded")
        loaded_menu.configure(values=["No signals loaded"])


def display_selected_loaded_signal():
    if not signals:
        messagebox.showwarning("No signals", "Please load signals first.")
        return

    choice = selected_loaded_signal_var.get()
    if "Signal" not in choice:
        return

    idx = int(choice.split(" ")[1]) - 1
    indices, samples = signals[idx]
    plot_file_signal(indices, samples, f"Loaded: Signal {idx + 1}", loaded_plot_frame)


def choose_loaded_signal_for_op():
    if not signals:
        messagebox.showwarning("No signals", "Please load signals first.")
        return None

    choice = selected_loaded_signal_var.get()
    if "Signal" in choice:
        idx = int(choice.split(" ")[1]) - 1
        return signals[idx]
    return signals[0]


def add_button():
    if len(signals) < 2:
        messagebox.showwarning("Not enough signals", "Load at least two signals.")
        return
    indices, samples = add_signals(*signals)
    plot_file_signal(indices, samples, "Addition Result", result_plot_frame)


def subtract_button():
    if len(signals) < 2:
        messagebox.showwarning("Not enough signals", "Load at least two signals.")
        return
    indices, samples = subtract_signals(*signals)
    plot_file_signal(indices, samples, "Subtraction Result", result_plot_frame)


def multiply_button():
    signal = choose_loaded_signal_for_op()
    if signal is None:
        return
    constant = simpledialog.askfloat("Multiply Signal", "Enter the constant:")
    if constant is None:
        return
    indices, samples = multiply_signal(signal[0], signal[1], constant)
    plot_file_signal(indices, samples, f"Multiplication Result × {constant:g}", result_plot_frame)


def shift_button():
    signal = choose_loaded_signal_for_op()
    if signal is None:
        return
    k = simpledialog.askinteger("Shift Signal", "Enter k (positive or negative):")
    if k is None:
        return
    indices, samples = shift_signal(signal[0], signal[1], k)
    plot_file_signal(indices, samples, f"Shift Result (k = {k})", result_plot_frame)


def fold_button():
    signal = choose_loaded_signal_for_op()
    if signal is None:
        return
    indices, samples = fold_signal(signal[0], signal[1])
    plot_file_signal(indices, samples, "Folding Result", result_plot_frame)


def show_operations():
    global loaded_plot_frame, result_plot_frame, loaded_count_label, selected_loaded_signal_var, loaded_menu
    clear_page()
    make_header("Signal Operations", "Load signals, select one to preview, and view results")

    content = ctk.CTkFrame(container, fg_color="transparent")
    content.pack(fill="both", expand=True, padx=15, pady=10)

    top = ctk.CTkFrame(content, fg_color="transparent")
    top.pack(fill="x", pady=(0, 5))
    make_button(top, "← Back to Home", show_home, primary=False, width=130).pack(side="left")
    loaded_count_label = ctk.CTkLabel(
        top, text=f"Loaded signals: {len(signals)}",
        font=("Arial", 11, "bold")
    )
    loaded_count_label.pack(side="right")

    main_split = ctk.CTkFrame(content, fg_color="transparent")
    main_split.pack(fill="both", expand=True)

    left_panel = ctk.CTkFrame(main_split, fg_color="transparent", width=280)
    left_panel.pack(side="left", fill="y", padx=(0, 8))

    preview_card = ctk.CTkFrame(left_panel, corner_radius=8)
    preview_card.pack(fill="x", pady=(0, 8))
    ctk.CTkLabel(preview_card, text="Loaded Signals Viewer", font=("Arial", 11, "bold")).pack(anchor="w", padx=10,
                                                                                              pady=(8, 4))

    selected_loaded_signal_var = ctk.StringVar(value="No signals loaded" if not signals else f"Signal 1")
    choices = [f"Signal {i + 1}" for i in range(len(signals))] if signals else ["No signals loaded"]
    loaded_menu = ctk.CTkOptionMenu(preview_card, variable=selected_loaded_signal_var, values=choices)
    loaded_menu.pack(fill="x", padx=10, pady=4)
    make_button(preview_card, "Show Selected Signal", display_selected_loaded_signal, width=220).pack(padx=10,
                                                                                                      pady=(4, 10))

    ops_card = ctk.CTkFrame(left_panel, corner_radius=8)
    ops_card.pack(fill="x")
    ctk.CTkLabel(ops_card, text="Operations", font=("Arial", 11, "bold")).pack(anchor="w", padx=10, pady=(8, 4))

    grid = ctk.CTkFrame(ops_card, fg_color="transparent")
    grid.pack(fill="x", padx=6, pady=(0, 8))

    actions = [
        ("Load Files", load_signals),
        ("Add Signals", add_button),
        ("Subtract", subtract_button),
        ("Multiply", multiply_button),
        ("Shift", shift_button),
        ("Fold", fold_button),
    ]

    for i, (label, command) in enumerate(actions):
        row, column = divmod(i, 2)
        btn = make_button(grid, label, command, width=115)
        btn.grid(row=row, column=column, padx=3, pady=3, sticky="nsew")
    for column in range(2):
        grid.grid_columnconfigure(column, weight=1)

    loaded_plot_frame = ctk.CTkFrame(main_split, corner_radius=10)
    loaded_plot_frame.pack(side="left", fill="both", expand=True, padx=(0, 8))

    result_plot_frame = ctk.CTkFrame(main_split, corner_radius=10)
    result_plot_frame.pack(side="right", fill="both", expand=True)


# =========================================================
# SIGNAL GENERATION PAGE
# =========================================================

def generate_sinusoidal_signal(duration, A, theta, F, Fs, wave_type):
    """
    Generate a sine or cosine signal for the requested duration.
    theta is entered in radians. Fs determines samples per second.
    """
    if duration <= 0:
        raise ValueError("Duration must be greater than 0 seconds.")
    if F <= 0 or Fs <= 0:
        raise ValueError("Analog frequency F and sampling frequency Fs must be positive.")
    if Fs < 2 * F:
        raise ValueError(
            f"Sampling theorem not satisfied: Fs must be at least 2F. "
            f"For F={F:g} Hz, choose Fs >= {2 * F:g} Hz."
        )

    sample_count = int(Fs * duration)
    if sample_count < 2:
        raise ValueError("Duration and Fs must produce at least 2 samples.")

    indices = np.arange(sample_count)
    t = indices / Fs

    if wave_type.lower() == "sine wave":
        samples = A * np.sin(2 * np.pi * F * t + theta)
    elif wave_type.lower() == "cosine wave":
        samples = A * np.cos(2 * np.pi * F * t + theta)
    else:
        raise ValueError("Choose sine wave or cosine wave.")

    return indices, samples


def plot_generated_signal(indices, samples, title, parent_frame, representation="discrete"):
    fig, ax = plt.subplots(figsize=(7, 4))

    if representation.lower() == "continuous":
        # The generated values are samples; draw them connected for visual display.
        ax.plot(indices, samples, color="#1f6aa5", linewidth=2, marker="o", markersize=3)
    else:
        markerline, stemlines, baseline = ax.stem(indices, samples)
        plt.setp(markerline, markersize=4, color="#1f6aa5")
        plt.setp(stemlines, linewidth=1.5, color="#1f6aa5")
        plt.setp(baseline, linewidth=1, color="gray")

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Sample Index (n)", fontsize=9)
    ax.set_ylabel("Amplitude", fontsize=9)
    apply_modern_plot_style(fig, ax)
    fig.tight_layout()
    embed_figure_in_frame(fig, parent_frame)


def show_generation():
    clear_page()
    make_header(
        "Signal Generation",
        "Generate sine or cosine signals with the required parameters"
    )

    content = ctk.CTkFrame(container, fg_color="transparent")
    content.pack(fill="both", expand=True, padx=20, pady=12)

    top = ctk.CTkFrame(content, fg_color="transparent")
    top.pack(fill="x", pady=(0, 10))
    make_button(top, "← Back to Home", show_home, primary=False, width=130).pack(side="left")

    form = ctk.CTkFrame(content, corner_radius=10)
    form.pack(side="left", fill="y", padx=(0, 12), pady=5)

    ctk.CTkLabel(form, text="Signal Parameters", font=("Arial", 15, "bold")).pack(
        anchor="w", padx=15, pady=(15, 10)
    )

    wave_var = ctk.StringVar(value="sine wave")
    ctk.CTkLabel(form, text="Signal type").pack(anchor="w", padx=15, pady=(4, 2))
    wave_menu = ctk.CTkOptionMenu(
        form, variable=wave_var, values=["sine wave", "cosine wave"], width=220
    )
    wave_menu.pack(padx=15, pady=(0, 8))

    # Keep labels visible above the text boxes instead of using placeholders.
    ctk.CTkLabel(form, text="Amplitude (A)").pack(anchor="w", padx=15, pady=(4, 0))
    amplitude_entry = ctk.CTkEntry(form, width=220)
    amplitude_entry.pack(padx=15, pady=(2, 6))
    amplitude_entry.insert(0, "2")

    ctk.CTkLabel(form, text="Phase shift (theta, radians)").pack(anchor="w", padx=15, pady=(4, 0))
    phase_entry = ctk.CTkEntry(form, width=220)
    phase_entry.pack(padx=15, pady=(2, 6))
    phase_entry.insert(0, "0")

    ctk.CTkLabel(form, text="Analog frequency (F, Hz)").pack(anchor="w", padx=15, pady=(4, 0))
    frequency_entry = ctk.CTkEntry(form, width=220)
    frequency_entry.pack(padx=15, pady=(2, 6))
    frequency_entry.insert(0, "5")

    ctk.CTkLabel(form, text="Sampling frequency (Fs, Hz)").pack(anchor="w", padx=15, pady=(4, 0))
    sampling_entry = ctk.CTkEntry(form, width=220)
    sampling_entry.pack(padx=15, pady=(2, 6))
    sampling_entry.insert(0, "20")

    ctk.CTkLabel(form, text="Duration (seconds)").pack(anchor="w", padx=15, pady=(4, 0))
    duration_entry = ctk.CTkEntry(form, width=220)
    duration_entry.pack(padx=15, pady=(2, 6))
    duration_entry.insert(0, "5")

    representation_var = ctk.StringVar(value="Discrete")
    ctk.CTkLabel(form, text="Representation").pack(anchor="w", padx=15, pady=(8, 2))
    ctk.CTkOptionMenu(
        form, variable=representation_var, values=["Discrete", "Continuous"], width=220
    ).pack(padx=15, pady=(0, 10))

    plot_frame = ctk.CTkFrame(content, corner_radius=10)
    plot_frame.pack(side="left", fill="both", expand=True, pady=5)

    def create_signal():
        global generated_signals
        try:
            A = float(amplitude_entry.get())
            theta = float(phase_entry.get())
            F = float(frequency_entry.get())
            Fs = float(sampling_entry.get())
            duration = float(duration_entry.get())

            indices, samples = generate_sinusoidal_signal(
                duration, A, theta, F, Fs, wave_var.get()
            )
            label = f"Generated {wave_var.get().title()} #{len(generated_signals) + 1}"
            generated_signals.append({
                "indices": indices,
                "samples": samples,
                "label": label,
                "wave_type": wave_var.get(),
                "A": A,
                "theta": theta,
                "F": F,
                "Fs": Fs,
                "duration": duration,
            })

            plot_generated_signal(
                indices, samples, label, plot_frame, representation_var.get()
            )
            messagebox.showinfo(
                "Signal Generated",
                f"{label} created successfully and saved for the Signal Display page."
            )
        except ValueError as error:
            messagebox.showerror("Invalid Parameters", str(error))
        except Exception as error:
            messagebox.showerror("Generation Error", f"Could not generate signal:\n{error}")

    make_button(form, "Generate Signal", create_signal).pack(
        fill="x", padx=15, pady=(5, 15)
    )


# =========================================================
# SIGNAL DISPLAY PAGE
# =========================================================

def show_display():
    clear_page()
    make_header(
        "Signal Display",
        "Display two loaded or generated signals together"
    )

    content = ctk.CTkFrame(container, fg_color="transparent")
    content.pack(fill="both", expand=True, padx=20, pady=12)

    make_button(
        content, "← Back to Home", show_home, primary=False, width=130
    ).pack(anchor="w", pady=(0, 12))

    # Build a list that can contain both file signals and generated signals.
    available_signals = []
    for i, (indices, samples) in enumerate(signals):
        available_signals.append({
            "label": f"Loaded Signal {i + 1}",
            "indices": np.asarray(indices),
            "samples": np.asarray(samples),
        })

    for item in generated_signals:
        available_signals.append({
            "label": item["label"],
            "indices": np.asarray(item["indices"]),
            "samples": np.asarray(item["samples"]),
        })

    if not available_signals:
        ctk.CTkLabel(
            content,
            text="No signals available. Load a text file in Signal Operations or generate a signal first.",
            text_color="gray",
            font=("Arial", 12),
            wraplength=700,
        ).pack(anchor="w", pady=10)
        return

    controls = ctk.CTkFrame(content, corner_radius=10)
    controls.pack(fill="x", pady=(0, 12))

    labels = [item["label"] for item in available_signals]
    first_var = ctk.StringVar(value=labels[0])
    second_var = ctk.StringVar(value=labels[1] if len(labels) > 1 else labels[0])
    mode_var = ctk.StringVar(value="Discrete")

    ctk.CTkLabel(controls, text="Signal 1:").grid(row=0, column=0, padx=(12, 5), pady=12)
    ctk.CTkOptionMenu(
        controls, variable=first_var, values=labels, width=190
    ).grid(row=0, column=1, padx=5, pady=12)

    ctk.CTkLabel(controls, text="Signal 2:").grid(row=0, column=2, padx=(12, 5), pady=12)
    ctk.CTkOptionMenu(
        controls, variable=second_var, values=labels, width=190
    ).grid(row=0, column=3, padx=5, pady=12)

    ctk.CTkLabel(controls, text="Representation:").grid(
        row=0, column=4, padx=(12, 5), pady=12
    )
    ctk.CTkOptionMenu(
        controls, variable=mode_var, values=["Discrete", "Continuous"], width=130
    ).grid(row=0, column=5, padx=5, pady=12)

    plot_frame = ctk.CTkFrame(content, corner_radius=10)
    plot_frame.pack(fill="both", expand=True)

    def display_two_signals():
        first = next(item for item in available_signals if item["label"] == first_var.get())
        second = next(item for item in available_signals if item["label"] == second_var.get())

        fig, ax = plt.subplots(figsize=(8, 5))
        representation = mode_var.get().lower()

        if representation == "discrete":
            ax.stem(
                first["indices"], first["samples"],
                linefmt="C0-", markerfmt="C0o", basefmt=" ",
            )
            ax.stem(
                second["indices"], second["samples"],
                linefmt="C1-", markerfmt="C1s", basefmt=" ",
            )
        else:
            ax.plot(
                first["indices"], first["samples"],
                color="C0", marker="o", markersize=3, linewidth=1.8,
            )
            ax.plot(
                second["indices"], second["samples"],
                color="C1", marker="s", markersize=3, linewidth=1.8,
            )

        from matplotlib.lines import Line2D
        ax.legend(handles=[
            Line2D([0], [0], color="C0", marker="o", label=first["label"]),
            Line2D([0], [0], color="C1", marker="s", label=second["label"]),
        ])
        ax.set_title(f"Two Signals - {mode_var.get()} Representation", fontsize=11, fontweight="bold")
        ax.set_xlabel("Sample Index (n)", fontsize=9)
        ax.set_ylabel("Amplitude", fontsize=9)
        apply_modern_plot_style(fig, ax)
        fig.tight_layout()
        embed_figure_in_frame(fig, plot_frame)

    make_button(
        controls, "Display Both", display_two_signals
    ).grid(row=0, column=6, padx=12, pady=10)


# =========================================================
# TASK 3: QUANTIZATION
# =========================================================

def quantize_signal(samples, levels):
    samples = np.array(samples)
    # Calculate min max delta
    x_min = min(samples)
    x_max = max(samples)
    delta = (x_max - x_min) / levels
    # Calculate intervals and midpoints
    intervals = []
    midpoints = []

    for i in range(levels):
        start = x_min + i * delta
        end = x_min + (i + 1) * delta
        intervals.append((start, end))
        midpoints.append((start + end) / 2)

    # Quantize each sample
    indices = []
    encoded = []
    quantized = []
    errors = []
    bits = int(np.ceil(np.log2(levels)))

    for sample in samples:
        for i in range(levels):
            start, end = intervals[i]
            if start <= sample < end or i == levels - 1:
                indices.append(i + 1)
                encoded.append(format(i, f"0{bits}b"))
                quantized.append(midpoints[i])
                errors.append(midpoints[i] - sample)
                break

    # Calculate average error power
    error_power = np.mean(np.array(errors) ** 2)
    return indices, encoded, quantized, errors, error_power


def show_quantization():
    clear_page()
    make_header(
        "Quantization - Task 3",
        "Quantize signals (Loaded & Generated combined), view encoded values, samples, and error (eq)"
    )

    content = ctk.CTkFrame(container, fg_color="transparent")
    content.pack(fill="both", expand=True, padx=18, pady=12)

    top_bar = ctk.CTkFrame(content, fg_color="transparent")
    top_bar.pack(fill="x", pady=(0, 10))
    make_button(top_bar, "← Back to Home", show_home, primary=False, width=130).pack(side="left")

    main_split = ctk.CTkFrame(content, fg_color="transparent")
    main_split.pack(fill="both", expand=True)

    # Left Side Panel (Controls + Results text box on the side)
    left_panel = ctk.CTkFrame(main_split, fg_color="transparent", width=380)
    left_panel.pack(side="left", fill="y", padx=(0, 12))
    left_panel.pack_propagate(False)

    controls_card = ctk.CTkFrame(left_panel, corner_radius=10)
    controls_card.pack(fill="x", pady=(0, 10))

    ctk.CTkLabel(controls_card, text="Quantization Settings", font=("Arial", 14, "bold")).pack(
        anchor="w", padx=15, pady=(15, 10)
    )

    # Signal selection (Loaded & Generated combined)
    ctk.CTkLabel(controls_card, text="Select Signal").pack(anchor="w", padx=15, pady=(4, 2))

    def get_all_available_signals():
        avail = []
        for i, (idx, samps) in enumerate(signals):
            avail.append({
                "label": f"Loaded Signal {i + 1}",
                "indices": list(idx),
                "samples": list(samps),
            })
        for item in generated_signals:
            avail.append({
                "label": item["label"],
                "indices": list(item["indices"]),
                "samples": list(item["samples"]),
            })
        return avail

    avail_sigs = get_all_available_signals()
    labels = [item["label"] for item in avail_sigs] if avail_sigs else ["No signals available"]
    signal_var = ctk.StringVar(value=labels[0] if labels else "No signals available")

    signal_menu = ctk.CTkOptionMenu(controls_card, variable=signal_var, values=labels, width=240)
    signal_menu.pack(padx=15, pady=(0, 8))

    def load_signal_file():
        files = filedialog.askopenfilenames(
            title="Select Signal Text Files",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        if not files:
            return
        try:
            for filename in files:
                idx, samps = read_signal(filename)
                signals.append((idx, samps))
            update_signal_menu()
            messagebox.showinfo("Success", f"{len(files)} signal(s) loaded successfully.")
        except Exception as error:
            messagebox.showerror("File Error", f"Could not load signal:\n{error}")

    def update_signal_menu():
        avail = get_all_available_signals()
        lbls = [item["label"] for item in avail] if avail else ["No signals available"]
        signal_menu.configure(values=lbls)
        if lbls and signal_var.get() not in lbls:
            signal_var.set(lbls[0])

    update_signal_menu()

    make_button(controls_card, "Load Signal File...", load_signal_file, primary=False, width=240).pack(padx=15,
                                                                                                       pady=(0, 12))

    # Input Type (Bits / Levels)
    ctk.CTkLabel(controls_card, text="Input Type").pack(anchor="w", padx=15, pady=(4, 2))
    mode_var = ctk.StringVar(value="Bits")
    ctk.CTkOptionMenu(controls_card, variable=mode_var, values=["Bits", "Levels"], width=240).pack(padx=15, pady=(0, 8))

    # Value entry
    ctk.CTkLabel(controls_card, text="Number of bits / levels").pack(anchor="w", padx=15, pady=(4, 0))
    amount_entry = ctk.CTkEntry(controls_card, width=240)
    amount_entry.pack(padx=15, pady=(2, 8))
    amount_entry.insert(0, "3")

    # Representation
    ctk.CTkLabel(controls_card, text="Signal representation").pack(anchor="w", padx=15, pady=(4, 2))
    representation_var = ctk.StringVar(value="Discrete")
    ctk.CTkOptionMenu(controls_card, variable=representation_var, values=["Discrete", "Continuous"], width=240).pack(
        padx=15, pady=(0, 15))

    # Right Side Panel (Plot Frame taking up the rest of the page)
    plot_frame = ctk.CTkFrame(main_split, corner_radius=10)
    plot_frame.pack(side="right", fill="both", expand=True)

    # Results Text Box on the side (in left_panel) displaying stats, max, min, delta, power error and eq
    results_card = ctk.CTkFrame(left_panel, corner_radius=10)
    results_card.pack(fill="both", expand=True)

    ctk.CTkLabel(results_card, text="Quantization Stats & Error (eq)", font=("Arial", 12, "bold")).pack(anchor="w",
                                                                                                        padx=12,
                                                                                                        pady=(10, 4))
    output_text = ctk.CTkTextbox(results_card, font=("Consolas", 10))
    output_text.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    def get_selected_signal():
        update_signal_menu()
        avail = get_all_available_signals()
        selected_label = signal_var.get()
        selected_item = next((item for item in avail if item["label"] == selected_label), None)
        if selected_item is None:
            raise ValueError("Please load or generate a signal first.")
        return selected_item["indices"], selected_item["samples"], selected_item["label"]

    def preview_original_signal():
        try:
            update_signal_menu()
            indices, samples, signal_description = get_selected_signal()
            output_text.configure(state="normal")
            output_text.delete("1.0", "end")
            output_text.insert("1.0", f"Original signal preview: {signal_description}\n"
                                      f"Number of samples: {len(samples)}\n"
                                      "Press 'Quantize Signal' to display results.")

            fig, ax = plt.subplots(figsize=(7, 5))
            if representation_var.get() == "Discrete":
                markerline, stemlines, baseline = ax.stem(
                    indices, samples, linefmt="C0-", markerfmt="C0o", basefmt=" "
                )
                plt.setp(markerline, markersize=4)
                plt.setp(stemlines, linewidth=1.5)
            else:
                ax.plot(indices, samples, color="C0", marker="o", markersize=3, linewidth=1.8)
            ax.set_title(f"Original Signal - {signal_description} ({representation_var.get()})")
            ax.set_xlabel("Sample Index (n)")
            ax.set_ylabel("Amplitude")
            apply_modern_plot_style(fig, ax)
            fig.tight_layout()
            embed_figure_in_frame(fig, plot_frame)
        except (ValueError, OSError) as error:
            messagebox.showwarning("Cannot Preview Signal", str(error))
        except Exception as error:
            messagebox.showerror("Preview Error", f"Could not preview signal:\n{error}")

    def run_quantization():
        try:
            update_signal_menu()
            indices, samples, signal_description = get_selected_signal()
            amount = int(amount_entry.get())
            if amount <= 0:
                raise ValueError("Enter a positive integer.")
            if mode_var.get() == "Bits":
                if amount > 16:
                    raise ValueError("Please choose 16 bits or fewer to keep the output manageable.")
                levels = 2 ** amount
            else:
                levels = amount

            samples_arr = np.array(samples, dtype=float)
            x_min = float(np.min(samples_arr))
            x_max = float(np.max(samples_arr))
            delta = (x_max - x_min) / levels

            interval_ids, encoded, quantized, errors, avg_power_error = quantize_signal(samples, levels)
            bits = int(np.ceil(np.log2(levels)))

            lines = [
                f"Signal: {signal_description}",
                f"Levels: {levels} | Bits: {bits}",
                f"Min (X_min): {x_min:.4f}",
                f"Max (X_max): {x_max:.4f}",
                f"Delta (Δ): {delta:.4f}",
                f"Power Error: {avg_power_error:.6f}",
                "-" * 42,
                ""
            ]

            if mode_var.get() == "Levels":
                lines.extend(["Sample | Interval | Code | Quantized | Error (eq)", "-" * 55])
                for sample_index, interval_id, code, q, err in zip(indices, interval_ids, encoded, quantized, errors):
                    lines.append(f"{sample_index:6d} | {interval_id:8d} | {code:4s} | {q:9.4f} | {err: .4f}")
            else:
                lines.extend(["Sample | Code | Quantized | Error (eq)", "-" * 42])
                for sample_index, code, q, err in zip(indices, encoded, quantized, errors):
                    lines.append(f"{sample_index:6d} | {code:4s} | {q:9.4f} | {err: .4f}")

            output_text.configure(state="normal")
            output_text.delete("1.0", "end")
            output_text.insert("1.0", "\n".join(lines))

            fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
            if representation_var.get() == "Discrete":
                axes[0].stem(
                    indices, samples, linefmt="C0-", markerfmt="C0o",
                    basefmt=" ", label="Original"
                )
                axes[0].step(
                    indices, quantized, where="mid", color="C1",
                    linewidth=1.8, label="Quantized"
                )
                axes[1].stem(indices, errors, linefmt="C2-", markerfmt="C2o", basefmt=" ")
            else:
                axes[0].plot(
                    indices, samples, color="C0", marker="o", markersize=3,
                    linewidth=1.8, label="Original"
                )
                axes[0].step(
                    indices, quantized, where="mid", color="C1",
                    linewidth=1.8, label="Quantized"
                )
                axes[1].plot(indices, errors, color="C2", marker="o", markersize=3, linewidth=1.5)
            axes[0].set_title(f"Original and Quantized Signal ({representation_var.get()})")
            axes[0].set_ylabel("Amplitude")
            axes[0].legend()
            axes[1].axhline(0, color="gray", linewidth=1)
            axes[1].set_title("Quantization Error (eq = quantized - original)")
            axes[1].set_xlabel("Sample Index (n)")
            axes[1].set_ylabel("Error (eq)")
            for ax in axes:
                apply_modern_plot_style(fig, ax)
            fig.tight_layout()
            embed_figure_in_frame(fig, plot_frame)
        except (ValueError, OSError) as error:
            messagebox.showerror("Quantization Error", str(error))
        except Exception as error:
            messagebox.showerror("Error", f"Could not quantize signal:\n{error}")

    # Action buttons at the bottom of controls card
    btn_frame = ctk.CTkFrame(controls_card, fg_color="transparent")
    btn_frame.pack(fill="x", padx=15, pady=(5, 15))
    make_button(btn_frame, "Preview Original", preview_original_signal, primary=False, width=110).pack(side="left",
                                                                                                       padx=(0, 5))
    make_button(btn_frame, "Quantize", run_quantization, width=110).pack(side="right", padx=(5, 0))


# =========================================================
# TASK 4: MOVING AVERAGE, DERIVATIVES AND CONVOLUTION
# Added independently; all older code is unchanged.
# =========================================================

def task4_validate_signal(indices, samples):
    if not samples or len(indices) != len(samples):
        raise ValueError("The signal must contain matching indices and samples.")
    if any(indices[i + 1] - indices[i] != 1 for i in range(len(indices) - 1)):
        raise ValueError("Task 4 needs consecutive integer sample indices.")


def task4_moving_average(indices, samples, window_size):
    task4_validate_signal(indices, samples)
    if not 1 <= window_size <= len(samples):
        raise ValueError("Window size must be between 1 and the signal length.")
    output = []
    for i in range(len(samples) - window_size + 1):
        window = samples[i:i + window_size]
        output.append(sum(window) / window_size)
    return list(indices[:len(output)]), output


def task4_first_derivative(indices, samples):
    task4_validate_signal(indices, samples)
    if len(samples) < 2:
        raise ValueError("First derivative requires at least two samples.")
    # Formula: y[n] = x[n] - x[n-1]; output positions are indexed from 0 for the reference tests.
    return list(range(len(samples) - 1)), [samples[i] - samples[i - 1] for i in range(1, len(samples))]


def task4_second_derivative(indices, samples):
    task4_validate_signal(indices, samples)
    if len(samples) < 3:
        raise ValueError("Second derivative requires at least three samples.")
    # Formula: y[n] = x[n+1] - 2*x[n] + x[n-1]; output positions start from 0.
    return list(range(len(samples) - 2)), [
        samples[i + 1] - 2 * samples[i] + samples[i - 1]
        for i in range(1, len(samples) - 1)
    ]


def task4_convolution(first_indices, first_samples, second_indices, second_samples):
    task4_validate_signal(first_indices, first_samples)
    task4_validate_signal(second_indices, second_samples)
    result = [0.0] * (len(first_samples) + len(second_samples) - 1)
    for i in range(len(first_samples)):
        for j in range(len(second_samples)):
            result[i + j] += first_samples[i] * second_samples[j]
    start = first_indices[0] + second_indices[0]
    return list(range(start, start + len(result))), result


def show_task4():
    clear_page()
    make_header("Task 4 - Signal Filtering", "Moving Average | Sharpening | Convolution")
    content = ctk.CTkFrame(container, fg_color="transparent")
    content.pack(fill="both", expand=True, padx=15, pady=10)
    make_button(content, "← Back to Home", show_home, primary=False, width=130).pack(anchor="w", pady=(0, 8))

    main = ctk.CTkFrame(content, fg_color="transparent")
    main.pack(fill="both", expand=True)
    left = ctk.CTkScrollableFrame(main, width=325)
    left.pack(side="left", fill="y", padx=(0, 10))
    right = ctk.CTkFrame(main, fg_color="transparent")
    right.pack(side="left", fill="both", expand=True)

    local_signals = []
    output_state = {"indices": None, "samples": None}
    operation_var = ctk.StringVar(value="Moving Average")
    first_var = ctk.StringVar(value="No signals available")
    second_var = ctk.StringVar(value="No signals available")
    window_var = ctk.StringVar(value="3")

    def available_signals():
        available = []
        for i, (idx, vals) in enumerate(signals):
            available.append((f"Loaded Signal {i + 1}", list(idx), list(vals)))
        for item in generated_signals:
            available.append((item["label"], list(item["indices"]), list(item["samples"])))
        available.extend(local_signals)
        return available

    ctk.CTkLabel(left, text="Task 4 Settings", font=("Arial", 15, "bold")).pack(anchor="w", pady=(8, 10))
    ctk.CTkLabel(left, text="Operation").pack(anchor="w", pady=(4, 2))
    ctk.CTkOptionMenu(left, variable=operation_var, values=[
        "Moving Average", "First Derivative", "Second Derivative", "Convolution"
    ]).pack(fill="x", pady=(0, 8))

    ctk.CTkLabel(left, text="First / Input Signal").pack(anchor="w")
    first_menu = ctk.CTkOptionMenu(left, variable=first_var, values=["No signals available"])
    first_menu.pack(fill="x", pady=(2, 8))
    ctk.CTkLabel(left, text="Second Signal (Convolution only)").pack(anchor="w")
    second_menu = ctk.CTkOptionMenu(left, variable=second_var, values=["No signals available"])
    second_menu.pack(fill="x", pady=(2, 8))
    ctk.CTkLabel(left, text="Window Size (Moving Average only)").pack(anchor="w")
    ctk.CTkEntry(left, textvariable=window_var).pack(fill="x", pady=(2, 8))

    def refresh_menus():
        choices = [name for name, _, _ in available_signals()]
        if not choices:
            choices = ["No signals available"]
        first_menu.configure(values=choices)
        second_menu.configure(values=choices)
        if first_var.get() not in choices:
            first_var.set(choices[0])
        if second_var.get() not in choices:
            second_var.set(choices[1] if len(choices) > 1 else choices[0])

    def load_for_task4():
        filenames = filedialog.askopenfilenames(title="Load Task 4 Signals", filetypes=[("Text files", "*.txt")])
        for name in filenames:
            try:
                idx, vals = read_signal(name)
                local_signals.append(
                    (f"Task 4 File {len(local_signals) + 1}: {__import__('os').path.basename(name)}", idx, vals))
            except Exception as error:
                messagebox.showerror("Input File Error", f"{name}\n{error}")
        refresh_menus()

    make_button(left, "Load Signal File(s)", load_for_task4, primary=False).pack(fill="x", pady=(0, 8))
    refresh_menus()

    first_plot = ctk.CTkFrame(right, corner_radius=10)
    first_plot.pack(side="left", fill="both", expand=True, padx=(0, 5))
    output_plot = ctk.CTkFrame(right, corner_radius=10)
    output_plot.pack(side="left", fill="both", expand=True, padx=(5, 0))

    ctk.CTkLabel(left, text="Output Signal", font=("Arial", 12, "bold")).pack(anchor="w", pady=(8, 3))
    report = ctk.CTkTextbox(left, height=150, font=("Consolas", 11))
    report.pack(fill="x", pady=(0, 8))

    def write_report(message):
        report.configure(state="normal")
        report.delete("1.0", "end")
        report.insert("1.0", message)

    def selected(name):
        return next((s for s in available_signals() if s[0] == name), None)

    def calculate():
        item = selected(first_var.get())
        if item is None:
            messagebox.showwarning("No signal", "Load or generate a signal first.")
            return
        name, indices, samples = item
        op = operation_var.get()
        window_size = None
        other = None
        try:
            if op == "Moving Average":
                window_size = int(window_var.get())
                out_idx, out_vals = task4_moving_average(indices, samples, window_size)
            elif op == "First Derivative":
                out_idx, out_vals = task4_first_derivative(indices, samples)
            elif op == "Second Derivative":
                out_idx, out_vals = task4_second_derivative(indices, samples)
            else:
                other = selected(second_var.get())
                if other is None:
                    raise ValueError("Load a second signal for convolution.")
                out_idx, out_vals = task4_convolution(indices, samples, other[1], other[2])
            output_state["indices"] = out_idx
            output_state["samples"] = out_vals
            plot_file_signal(indices, samples, f"Input: {name}", first_plot)
            plot_file_signal(out_idx, out_vals, f"{op} Output", output_plot)
            write_report("Operation: " + op + "\nIndices: " + str(out_idx)
                         + "\nSamples: " + str([round(v, 8) for v in out_vals]))
            # Print the static-reference test result in the console, not the GUI.
            try:
                from test_task4 import check_task4_output
                check_task4_output(
                    op, indices, samples, out_idx, out_vals,
                    window_size=window_size,
                    second_indices=other[1] if other is not None else None,
                    second_samples=other[2] if other is not None else None,
                )
            except Exception as test_error:
                print(f"[Task 4 Test] TEST ERROR: {test_error}", flush=True)
        except Exception as error:
            messagebox.showerror("Task 4 Error", str(error))

    make_button(left, "Compute & Display Output", calculate).pack(fill="x", pady=(0, 12))


# =========================================================
# TASK 5: FOURIER TRANSFORM (DFT) AND IDFT
# =========================================================

import cmath


def fourier_transform(values, inverse=False):
    """


    DFT:
        X[k] = sum(x[n] * exp(-j*2*pi*k*n/N))

    IDFT:
        x[n] = (1/N) * sum(X[k] * exp(+j*2*pi*k*n/N))

    inverse=False -> DFT
    inverse=True  -> IDFT
    """
    values = list(values)
    N = len(values)

    if N == 0:
        raise ValueError("The signal cannot be empty.")

    result = []
    for k in range(N):
        total = 0j
        for n in range(N):
            angle = 2 * math.pi * k * n / N
            if inverse:
                total += values[n] * cmath.exp(1j * angle) #idft
            else:
                total += values[n] * cmath.exp(-1j * angle) #dft

        if inverse:
            total /= N

        result.append(total)

    return result


def fourier_amplitude_phase(coefficients):
    """Return magnitude and phase (radians) for each complex DFT coefficient."""
    amplitudes = [abs(value) for value in coefficients]
    phases = [cmath.phase(value) for value in coefficients]
    return amplitudes, phases


def fourier_frequency_axis(number_of_samples, sampling_frequency):
    """Frequency bins in Hz: f[k] = k * Fs / N."""
    if number_of_samples <= 0:
        raise ValueError("Number of samples must be positive.")
    if sampling_frequency <= 0:
        raise ValueError("Sampling frequency must be greater than zero.")
    return [
        k * sampling_frequency / number_of_samples
        for k in range(number_of_samples)
    ]


def show_fourier():
    clear_page()
    make_header(
        "Task 5 - Fourier Transform",
        "DFT spectrum: Frequency vs Amplitude / Phase | IDFT reconstruction"
    )

    content = ctk.CTkFrame(container, fg_color="transparent")
    content.pack(fill="both", expand=True, padx=15, pady=10)
    make_button(
        content, "← Back to Home", show_home, primary=False, width=130
    ).pack(anchor="w", pady=(0, 8))

    main = ctk.CTkFrame(content, fg_color="transparent")
    main.pack(fill="both", expand=True)

    left = ctk.CTkScrollableFrame(main, width=300)
    left.pack(side="left", fill="y", padx=(0, 10))
    right = ctk.CTkFrame(main, fg_color="transparent")
    right.pack(side="left", fill="both", expand=True)

    local_signals = []
    state = {
        "selected_signal": None,
        "dft": None,
        "amplitudes": None,
        "phases": None,
        "frequencies": None,
        "reconstructed": None,
        "idft_coefficients": None,
        "idft_source": None,
    }

    def available_signals():
        items = []
        for i, (idx, vals) in enumerate(signals):
            items.append((f"Loaded Signal {i + 1}", list(idx), list(vals)))
        for item in generated_signals:
            items.append((
                item["label"],
                list(item["indices"]),
                list(item["samples"])
            ))
        items.extend(local_signals)
        return items

    ctk.CTkLabel(
        left, text="Fourier Settings", font=("Arial", 15, "bold")
    ).pack(anchor="w", pady=(8, 10))

    ctk.CTkLabel(left, text="Select Input Signal").pack(anchor="w")
    signal_var = ctk.StringVar(value="No signals available")
    signal_menu = ctk.CTkOptionMenu(
        left, variable=signal_var, values=["No signals available"]
    )
    signal_menu.pack(fill="x", pady=(2, 8))

    ctk.CTkLabel(left, text="Sampling Frequency (Fs, Hz)").pack(anchor="w")
    fs_entry = ctk.CTkEntry(left, placeholder_text="Enter Fs in Hz")
    fs_entry.pack(fill="x", pady=(2, 8))
    fs_entry.insert(0, "8")

    def refresh_signal_menu():
        choices = [item[0] for item in available_signals()]
        if not choices:
            choices = ["No signals available"]
        signal_menu.configure(values=choices)
        if signal_var.get() not in choices:
            signal_var.set(choices[0])

    def load_fourier_signal():
        filenames = filedialog.askopenfilenames(
            title="Load Fourier Input Signal",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        for filename in filenames:
            try:
                idx, vals = read_signal(filename)
                label = (
                    f"Fourier File {len(local_signals) + 1}: "
                    f"{__import__('os').path.basename(filename)}"
                )
                local_signals.append((label, idx, vals))
            except Exception as error:
                messagebox.showerror(
                    "Input File Error", f"{filename}\n{error}"
                )
        refresh_signal_menu()

    make_button(
        left, "Load Signal File", load_fourier_signal, primary=False
    ).pack(fill="x", pady=(0, 10))

    # Two spectrum plots, each embedded in the existing application window.
    plots = ctk.CTkFrame(right, fg_color="transparent")
    plots.pack(fill="both", expand=True)
    amplitude_frame = ctk.CTkFrame(plots, corner_radius=10)
    amplitude_frame.pack(fill="both", expand=True, pady=(0, 5))
    phase_frame = ctk.CTkFrame(plots, corner_radius=10)
    phase_frame.pack(fill="both", expand=True, pady=(5, 5))
    reconstruction_frame = ctk.CTkFrame(plots, corner_radius=10)
    reconstruction_frame.pack(fill="both", expand=True, pady=(5, 0))

    def load_amplitude_phase_file():
        filename = filedialog.askopenfilename(
            title="Load IDFT Amplitude and Phase",
            filetypes=[("Text or Word files", "*.txt *.docx"), ("All files", "*.*")]
        )
        if not filename:
            return
        try:
            rows = []
            if filename.lower().endswith(".docx"):
                from docx import Document
                document = Document(filename)
                raw_lines = [p.text for p in document.paragraphs if p.text.strip()]
                for table in document.tables:
                    for row in table.rows:
                        raw_lines.append(" ".join(cell.text for cell in row.cells))
            else:
                with open(filename, "r", encoding="utf-8") as file:
                    raw_lines = file.readlines()

            for line in raw_lines:
                cleaned = line.replace("f", " ").replace(",", " ").strip()
                parts = cleaned.split()
                if len(parts) < 2:
                    continue
                try:
                    amplitude = float(parts[0])
                    phase = float(parts[1])
                    rows.append((amplitude, phase))
                except ValueError:
                    continue

            if not rows:
                raise ValueError("No valid Amplitude / Phase pairs were found.")

            coefficients = [
                amplitude * cmath.exp(1j * phase)
                for amplitude, phase in rows
            ]
            state["idft_coefficients"] = coefficients
            state["idft_source"] = __import__("os").path.basename(filename)
            write_fourier_report(
                f"IDFT input loaded: {state['idft_source']}\n"
                f"Number of frequency components: {len(coefficients)}\n\n"
                "k | Amplitude | Phase(rad)\n" + "-" * 35 + "\n" +
                "\n".join(
                    f"{k} | {amp:.8f} | {phase:.8f}"
                    for k, (amp, phase) in enumerate(rows)
                )
            )
            messagebox.showinfo("IDFT Input Loaded", "Amplitude and Phase data loaded successfully.")
        except Exception as error:
            messagebox.showerror("IDFT Input Error", str(error))

    make_button(
        left, "Load Amplitude & Phase for IDFT", load_amplitude_phase_file,
        primary=False
    ).pack(fill="x", pady=(0, 10))

    report = ctk.CTkTextbox(left, height=230, font=("Consolas", 10))
    report.pack(fill="both", expand=True, pady=(8, 8))

    def write_fourier_report(message):
        report.configure(state="normal")
        report.delete("1.0", "end")
        report.insert("1.0", message)

    def selected_signal():
        item = next(
            (s for s in available_signals() if s[0] == signal_var.get()),
            None
        )
        if item is None:
            raise ValueError("Please load or generate a signal first.")
        return item

    def compute_dft():
        try:
            item = selected_signal()
            name, input_indices, input_samples = item
            fs = float(fs_entry.get())

            if fs <= 0:
                raise ValueError("Sampling frequency must be greater than zero.")
            if not input_samples:
                raise ValueError("The selected signal is empty.")

            coefficients = fourier_transform(input_samples, inverse=False)
            amplitudes, phases = fourier_amplitude_phase(coefficients)
            frequencies = fourier_frequency_axis(len(input_samples), fs)

            state["selected_signal"] = item
            state["dft"] = coefficients
            state["idft_coefficients"] = coefficients
            state["idft_source"] = "Current DFT result"
            state["amplitudes"] = amplitudes
            state["phases"] = phases
            state["frequencies"] = frequencies
            state["reconstructed"] = None

            # Frequency vs Amplitude plot.
            fig_a, ax_a = plt.subplots(figsize=(6, 3.2))
            markerline, stemlines, baseline = ax_a.stem(
                frequencies, amplitudes
            )
            plt.setp(markerline, markersize=4, color="#1f6aa5")
            plt.setp(stemlines, linewidth=1.5, color="#1f6aa5")
            plt.setp(baseline, linewidth=1, color="gray")
            ax_a.set_title("DFT: Frequency vs Amplitude")
            ax_a.set_xlabel("Frequency (Hz)")
            ax_a.set_ylabel("Amplitude")
            apply_modern_plot_style(fig_a, ax_a)
            fig_a.tight_layout()
            embed_figure_in_frame(fig_a, amplitude_frame)

            # Frequency vs Phase plot.
            fig_p, ax_p = plt.subplots(figsize=(6, 3.2))
            markerline, stemlines, baseline = ax_p.stem(
                frequencies, phases
            )
            plt.setp(markerline, markersize=4, color="#1f6aa5")
            plt.setp(stemlines, linewidth=1.5, color="#1f6aa5")
            plt.setp(baseline, linewidth=1, color="gray")
            ax_p.set_title("DFT: Frequency vs Phase")
            ax_p.set_xlabel("Frequency (Hz)")
            ax_p.set_ylabel("Phase (radians)")
            apply_modern_plot_style(fig_p, ax_p)
            fig_p.tight_layout()
            embed_figure_in_frame(fig_p, phase_frame)

            lines = [
                f"Input signal: {name}",
                f"Number of samples: {len(input_samples)}",
                f"Sampling frequency: {fs:g} Hz",
                "",
                "k | Frequency | Amplitude | Phase(rad)",
                "-" * 43,
            ]
            for k, (freq, amp, phase) in enumerate(
                    zip(frequencies, amplitudes, phases)
            ):
                lines.append(
                    f"{k:1d} | {freq:9.4f} | {amp:9.4f} | {phase:9.4f}"
                )
            write_fourier_report("\n".join(lines))

            # The test logic lives in test_fourier_compare.py (separate from this Main file).
            test_dft_operation(
                input_samples, coefficients, fourier_transform,
                actual_amplitudes=amplitudes, actual_phases=phases
            )
        except Exception as error:
            messagebox.showerror("DFT Error", str(error))
            print(f"DFT operation failed: {error}", flush=True)

    def reconstruct_idft():
        try:
            if state["idft_coefficients"] is None:
                raise ValueError(
                    "First compute DFT or load an Amplitude/Phase file for IDFT."
                )

            reconstructed = fourier_transform(
                state["idft_coefficients"], inverse=True
            )
            real_samples = [value.real for value in reconstructed]
            max_imaginary = max(abs(value.imag) for value in reconstructed)

            state["reconstructed"] = real_samples
            original_item = state["selected_signal"]
            imported_idft = state["idft_source"] not in (None, "Current DFT result")

            fig, ax = plt.subplots(figsize=(7, 4))
            if not imported_idft and original_item is not None:
                original_name, original_indices, original_samples = original_item
                max_error = max(
                    abs(a - b) for a, b in zip(real_samples, original_samples)
                )
                plot_indices = original_indices
                ax.plot(
                    original_indices, original_samples,
                    marker="o", linewidth=1.8, label="Original Signal"
                )
                original_description = original_name
            else:
                max_error = None
                plot_indices = list(range(len(real_samples)))
                original_description = state["idft_source"]
            ax.plot(
                plot_indices, real_samples,
                marker="x", linestyle="--", linewidth=1.5,
                label="Reconstructed Signal (IDFT)"
            )
            ax.set_title("IDFT: Original vs Reconstructed Signal")
            ax.set_xlabel("Sample Index (n)")
            ax.set_ylabel("Amplitude")
            ax.legend()
            apply_modern_plot_style(fig, ax)
            fig.tight_layout()
            embed_figure_in_frame(fig, reconstruction_frame)

            error_line = (
                f"Maximum absolute error: {max_error:.12g}\n"
                if max_error is not None else
                "Maximum absolute error: not available (independent IDFT input)\n"
            )
            write_fourier_report(
                f"IDFT Reconstruction\n"
                f"IDFT input: {original_description}\n"
                f"Number of samples: {len(real_samples)}\n"
                f"{error_line}"
                f"Maximum imaginary residue: {max_imaginary:.12g}\n\n"
                "Reconstructed samples:\n"
                + "\n".join(
                    f"x[{i}] = {value:.8f}"
                    for i, value in enumerate(real_samples)
                )
            )

            # The test logic lives in test_fourier_compare.py (separate from this Main file).
            expected_samples = (
                original_item[2]
                if not imported_idft and original_item is not None
                else None
            )
            test_idft_operation(
                reconstructed, state["idft_coefficients"], fourier_transform,
                expected_samples=expected_samples
            )

            if max_imaginary < 1e-8 and (max_error is None or max_error < 1e-8):
                messagebox.showinfo(
                    "IDFT Successful",
                    "IDFT reconstruction completed successfully."
                )
            else:
                messagebox.showwarning(
                    "IDFT Result",
                    "IDFT completed. Check the reported reconstruction error."
                )
        except Exception as error:
            messagebox.showerror("IDFT Error", str(error))

    make_button(
        left, "Apply DFT & Display Spectrum", compute_dft
    ).pack(fill="x", pady=(0, 8))
    make_button(
        left, "Reconstruct Signal using IDFT", reconstruct_idft,
        primary=False
    ).pack(fill="x", pady=(0, 8))

    refresh_signal_menu()


# Start on the home page
show_home()
root.mainloop()