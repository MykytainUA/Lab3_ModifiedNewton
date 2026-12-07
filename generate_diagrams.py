import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.join("Lab3_ModifiedNewton", "diagrams")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_terminal(ax, cx, cy, w, h, text, fontsize=9):
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={h/2}",
        facecolor="white", edgecolor="black", linewidth=1.2, zorder=3
    )
    ax.add_patch(box)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", zorder=4)


def draw_rect(ax, cx, cy, w, h, text, fontsize=8.2, facecolor="white"):
    box = patches.Rectangle(
        (cx - w / 2, cy - h / 2), w, h,
        facecolor=facecolor, edgecolor="black", linewidth=1.2, zorder=3
    )
    ax.add_patch(box)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, linespacing=1.25, zorder=4)


def draw_io(ax, cx, cy, w, h, text, fontsize=8.2):
    skew = 0.25
    pts = [
        (cx - w / 2 + skew, cy + h / 2),
        (cx + w / 2 + skew, cy + h / 2),
        (cx + w / 2 - skew, cy - h / 2),
        (cx - w / 2 - skew, cy - h / 2),
    ]
    poly = Polygon(pts, closed=True, facecolor="white", edgecolor="black", linewidth=1.2, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, linespacing=1.25, zorder=4)


def draw_diamond(ax, cx, cy, w, h, text, fontsize=8.1):
    pts = [
        (cx, cy + h / 2),
        (cx + w / 2, cy),
        (cx, cy - h / 2),
        (cx - w / 2, cy),
    ]
    poly = Polygon(pts, closed=True, facecolor="white", edgecolor="black", linewidth=1.2, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, linespacing=1.2, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, mutation_scale=11, shrinkA=0, shrinkB=0),
        zorder=2
    )


def draw_polyline_arrow(ax, points):
    for i in range(len(points) - 2):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        ax.plot([x1, x2], [y1, y2], color="black", lw=1.1, zorder=2)
    draw_arrow(ax, points[-2][0], points[-2][1], points[-1][0], points[-1][1])


def create_seq_flowchart():
    fig, ax = plt.subplots(figsize=(9.2, 13.2), dpi=300)
    ax.set_xlim(-0.7, 10.6)
    ax.set_ylim(-0.3, 16.2)
    ax.axis("off")

    cx = 5.1

    draw_terminal(ax, cx, 15.6, 2.6, 0.56, "Початок")
    draw_arrow(ax, cx, 15.32, cx, 14.88)

    draw_io(ax, cx, 14.32, 6.6, 1.12,
            "Зчитування матриці A (N×N або CSR) і вектора B (N)\n"
            "із синього каналу зображення у NativeArray / Span;\n"
            "задання γ = 0.5, X⁽⁰⁾ = 0, точності ε та ліміту maxOuter")
    draw_arrow(ax, cx, 13.76, cx, 13.32)

    draw_rect(ax, cx, 12.68, 6.6, 1.28,
              "Етап 1 (одноразово при m = 0): формування матриці Якобі W₀ = W(X⁽⁰⁾):\n"
              "W₀[i, j] = A[i, j] (i ≠ j);\n"
              "W₀[i, i] = A[i, i] + γ·(cos(xᵢ⁽⁰⁾) + 0.75·(xᵢ⁽⁰⁾)²)")
    draw_arrow(ax, cx, 12.04, cx, 11.58)

    draw_diamond(ax, cx, 10.9, 4.6, 1.36,
                 "Матриця Якобі W₀\nневироджена (|pivot| ≥ 10⁻¹⁵)?")
    draw_arrow(ax, cx + 2.3, 10.9, 8.6, 10.9)
    ax.text(7.95, 11.08, "Ні", fontsize=8.5, fontweight="bold")
    draw_rect(ax, 9.45, 10.9, 1.65, 0.92, "Виключення:\nвироджена\nматриця W₀", fontsize=7.6)

    draw_arrow(ax, cx, 10.22, cx, 9.76)
    ax.text(cx + 0.15, 9.95, "Так", fontsize=8.5, fontweight="bold")

    draw_rect(ax, cx, 9.1, 6.6, 1.32,
              "Етап 2 (одноразова підготовка лінійного оператора):\n"
              "• Пряма схема (щільна): обернення W₀⁻¹ методом Гауса–Жордана\n"
              "• Комбінована схема (щільна / CSR): invDiag[i] = 1 / W₀[i, i];\n"
              "m = 1",
              facecolor="#F9FAFB")
    draw_arrow(ax, cx, 8.44, cx, 7.98)

    draw_diamond(ax, cx, 7.38, 4.2, 1.2, "m ≤ maxOuter?")
    draw_arrow(ax, cx, 6.78, cx, 6.32)
    ax.text(cx + 0.15, 6.5, "Так", fontsize=8.5, fontweight="bold")

    draw_rect(ax, cx, 5.7, 6.6, 1.24,
              "Обчислення вектора нелінійних функцій F(X⁽ᵐ⁻¹⁾):\n"
              "F[i] = Σ A[i, j]·xⱼ + γ·(sin(xᵢ) + 0.25·xᵢ³) - B[i]\n"
              "для всіх i = 0 .. N-1 (SIMD Vector<double>)")
    draw_arrow(ax, cx, 5.08, cx, 4.62)

    draw_rect(ax, cx, 3.92, 6.6, 1.4,
              "Знаходження вектора поправок ΔX:\n"
              "• Пряма схема: ΔX = -W₀⁻¹ · F(X⁽ᵐ⁻¹⁾)\n"
              "• Комбінована схема: розв’язання W₀ · ΔX = -F(X⁽ᵐ⁻¹⁾)\n"
              "  методом Якобі до ||ΔX⁽ᵏ⁺¹⁾ - ΔX⁽ᵏ⁾||∞ < ε_inner")
    draw_arrow(ax, cx, 3.22, cx, 2.78)

    draw_rect(ax, cx, 2.32, 6.4, 0.92,
              "Оновлення наближення та обчислення норми кроку:\n"
              "xᵢ⁽ᵐ⁾ = xᵢ⁽ᵐ⁻¹⁾ + ΔX[i];   maxStep = max_i |ΔX[i]|")
    draw_arrow(ax, cx, 1.86, cx, 1.48)

    draw_diamond(ax, cx, 0.9, 4.4, 1.16, "Критерій зупинки:\nmaxStep < ε?")

    # Loop back (No)
    draw_polyline_arrow(ax, [
        (cx - 2.2, 0.9), (0.35, 0.9), (0.35, 7.38), (cx - 2.1, 7.38)
    ])
    ax.text(1.75, 1.06, "Ні", fontsize=8.5, fontweight="bold")
    draw_rect(ax, 0.35, 4.6, 1.45, 0.6, "m = m + 1", fontsize=8.2)

    # Yes -> Output
    draw_arrow(ax, cx + 2.2, 0.9, 7.9, 0.9)
    ax.text(7.45, 1.06, "Так", fontsize=8.5, fontweight="bold")

    # Max outer exceeded
    draw_polyline_arrow(ax, [
        (cx + 2.1, 7.38), (9.95, 7.38), (9.95, 0.9), (9.8, 0.9)
    ])
    ax.text(7.65, 7.55, "Ні (ліміт)", fontsize=8.0, fontweight="bold")

    draw_rect(ax, 8.85, 0.9, 1.9, 1.02,
              "Фіксація X, T₁\nта перевірка\n||F(X)||∞", fontsize=7.9)
    draw_arrow(ax, 8.85, 0.39, 8.85, 0.18)
    draw_terminal(ax, 8.85, -0.04, 1.75, 0.44, "Кінець", fontsize=8.5)

    # Error to End
    draw_polyline_arrow(ax, [(9.45, 10.44), (10.3, 10.44), (10.3, -0.04), (9.725, -0.04)])

    plt.tight_layout(pad=0.3)
    path = os.path.join(OUT_DIR, "fig1_seq_mod_newton_flowchart.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", path)


def create_par_flowchart():
    fig, ax = plt.subplots(figsize=(10.8, 14.2), dpi=300)
    ax.set_xlim(-0.2, 12.2)
    ax.set_ylim(-0.35, 16.9)
    ax.axis("off")

    cx = 6.0

    draw_terminal(ax, cx, 16.45, 2.8, 0.54, "Початок")
    draw_arrow(ax, cx, 16.18, cx, 15.72)

    draw_io(ax, cx, 15.18, 8.8, 1.08,
            "Зчитування A (N×N або CSR) і B (N) із синього каналу зображення у NativeArray / Span;\n"
            "створення пулу з p = 16 потоків (Worker 0 + 15 фонових) та кеш-вирівняного PaddedDouble[p];\n"
            "великоблочний розподіл рядків [startᵣ .. endᵣ) та ініціалізація X⁽⁰⁾ = 0")
    draw_arrow(ax, cx, 14.64, cx, 14.2)

    draw_rect(ax, cx, 13.5, 9.2, 1.4,
              "Етап 1 (паралельно, одноразово при m = 0): побудова фіксованої матриці Якобі W₀ = W(X⁽⁰⁾)\n"
              "• Кожен потік r формує свій блок рядків [startᵣ .. endᵣ) матриці W₀\n"
              "• Пряма схема: паралельне обернення W₀ → W₀⁻¹ (Гаус–Жордан, N бар’єрів, SIMD-виключення рядків)\n"
              "• Комбінована схема (щільна / CSR): паралельний розрахунок invDiag[i] = 1 / W₀[i, i]",
              fontsize=8.0, facecolor="#F3F4F6")
    draw_arrow(ax, cx, 12.8, cx, 12.35)

    # Dashed frame for parallel outer iteration
    layer_box = patches.Rectangle(
        (0.45, 6.25), 11.1, 5.95,
        facecolor="#F9FAFB", edgecolor="#555555", linewidth=1.0, linestyle="--", zorder=0
    )
    ax.add_patch(layer_box)
    ax.text(6.0, 12.32, "Зовнішня ітерація m модифікованого методу Ньютона (p = 16 потоків працюють паралельно)",
            ha="center", va="bottom", fontsize=8.3, style="italic", color="#222222",
            bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"), zorder=5)

    # Split bar
    ax.plot([2.2, 9.8], [11.88, 11.88], color="black", lw=1.4, zorder=2)
    draw_arrow(ax, cx, 12.35, cx, 11.88)
    draw_arrow(ax, 2.2, 11.88, 2.2, 11.42)
    draw_arrow(ax, 6.0, 11.88, 6.0, 11.42)
    draw_arrow(ax, 9.8, 11.88, 9.8, 11.42)

    # Phase A: F(X) in parallel
    for px, title in [(2.2, "Потік 0: [start₀..end₀)"), (6.0, "Потік r: [startᵣ..endᵣ)"), (9.8, "Потік 15: [start₁₅..N)")]:
        draw_rect(ax, px, 10.65, 3.1, 1.54,
                  f"{title}\n\n"
                  "Обчислення F[i] для свого блоку:\n"
                  "F[i] = (A·X)[i] + γ(sin xᵢ + 0.25xᵢ³) - B[i]",
                  fontsize=7.45)

    draw_arrow(ax, 2.2, 9.88, 2.2, 9.48)
    draw_arrow(ax, 6.0, 9.88, 6.0, 9.48)
    draw_arrow(ax, 9.8, 9.88, 9.8, 9.48)
    ax.plot([2.2, 9.8], [9.48, 9.48], color="black", lw=1.3, zorder=2)
    draw_arrow(ax, cx, 9.48, cx, 9.15)

    draw_rect(ax, cx, 8.82, 8.6, 0.66,
              "Монотонний Spin-бар’єр (BarrierWait): синхронізація вектора F(X⁽ᵐ⁻¹⁾)",
              fontsize=8.0, facecolor="#F3F4F6")

    draw_arrow(ax, cx, 8.49, cx, 8.2)
    ax.plot([2.2, 9.8], [8.2, 8.2], color="black", lw=1.3, zorder=2)
    draw_arrow(ax, 2.2, 8.2, 2.2, 7.9)
    draw_arrow(ax, 6.0, 8.2, 6.0, 7.9)
    draw_arrow(ax, 9.8, 8.2, 9.8, 7.9)

    # Phase B: dX & update in parallel
    for px, idx in [(2.2, "0"), (6.0, "r"), (9.8, "15")]:
        draw_rect(ax, px, 7.15, 3.1, 1.5,
                  f"Потік {idx}: пошук ΔX та X += ΔX\n"
                  "• Пряма: ΔX = -W₀⁻¹·F\n"
                  "• Комбін.: паралельний Якобі\n"
                  f"localMax[{idx}] = max |ΔX[i]|",
                  fontsize=7.45)

    draw_arrow(ax, 2.2, 6.4, 2.2, 5.95)
    draw_arrow(ax, 6.0, 6.4, 6.0, 5.95)
    draw_arrow(ax, 9.8, 6.4, 9.8, 5.95)
    ax.plot([2.2, 9.8], [5.95, 5.95], color="black", lw=1.4, zorder=2)
    draw_arrow(ax, cx, 5.95, cx, 5.5)

    draw_rect(ax, cx, 4.7, 8.8, 1.6,
              "Фінальний Spin-бар’єр зовнішньої ітерації (послідовна фаза O(p)):\n"
              "1) Редукція норми кроку: globalMax = max (0 ≤ r < p) localMax[r]\n"
              "2) Інкремент лічильника m = m + 1 та перевірка умови зупинки\n"
              "3) Оновлення _barrierEpoch — одночасний вихід усіх 16 потоків",
              fontsize=8.05, facecolor="#F3F4F6")
    draw_arrow(ax, cx, 3.9, cx, 3.42)

    draw_diamond(ax, cx, 2.8, 5.2, 1.24,
                 "globalMax < ε  або\nm ≥ maxOuter?")

    # No -> loop back
    draw_polyline_arrow(ax, [
        (cx - 2.6, 2.8), (0.12, 2.8), (0.12, 11.88), (2.2, 11.88)
    ])
    ax.text(1.4, 2.98, "Ні (ітерація m + 1)", fontsize=8.3, fontweight="bold")

    # Yes -> Finish
    draw_arrow(ax, cx, 2.18, cx, 1.72)
    ax.text(cx + 0.15, 1.9, "Так", fontsize=8.5, fontweight="bold")

    draw_rect(ax, cx, 1.2, 8.8, 1.02,
              "Фіксація часу T₁₆, перевірка нев’язки ||F(X)||∞ та обчислення показників:\n"
              "S = T₁ / T₁₆,  g = (1/S - 1/p)/(1 - 1/p),  Sₚ = g + (1 - g)p,  E₁₆ = (S / 16) · 100%,  Δmax",
              fontsize=8.0)
    draw_arrow(ax, cx, 0.69, cx, 0.42)
    draw_terminal(ax, cx, 0.16, 2.6, 0.48, "Кінець", fontsize=8.8)

    plt.tight_layout(pad=0.3)
    path = os.path.join(OUT_DIR, "fig2_par_mod_newton_flowchart.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", path)


def create_charts():
    with open(os.path.join("Lab3_ModifiedNewton", "results", "newton_benchmark_results.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    direct = [d for d in data if d["Variant"] == "Dense_DirectInv"]
    dense_comb = [d for d in data if d["Variant"] == "Dense_NewtonJacobi"]
    sparse_comb = [d for d in data if d["Variant"] == "Sparse_k3_NewtonJacobi"]

    # Fig 3: Dense Direct W0^-1 Time & Speedup
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=300)

    n_dir = [d["Size"] for d in direct]
    ax1.plot(n_dir, [d["SeqTimeMs"] for d in direct], marker="o", lw=2.1, color="#2563EB", label="Послідовний T₁ (мс)")
    ax1.plot(n_dir, [d["ParTimeMs"] for d in direct], marker="s", lw=2.1, color="#16A34A", label="Паралельний T₁₆ (мс)")
    ax1.set_title("Час виконання (пряма схема W₀⁻¹, щільна СНАР)", fontsize=10)
    ax1.set_xlabel("Розмірність системи N", fontsize=9.5)
    ax1.set_ylabel("Час виконання, мс", fontsize=9.5)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.5)

    valid_dir = [d for d in direct if d["Speedup"] >= 1.0]
    ax2.plot(n_dir, [d["Speedup"] for d in direct], marker="o", lw=2.1, color="#2563EB", label="Експериментальне S (p = 16)")
    ax2.plot([d["Size"] for d in valid_dir], [d["GustafsonSpeedup"] for d in valid_dir],
             marker="^", lw=1.9, ls="--", color="#EA580C", label="За законом Густавсона–Барсіса")
    ax2.axhline(1.0, color="#6B7280", ls=":", lw=1.2, label="Межа доцільності (S = 1)")
    for d in direct:
        if d["Size"] in (200, 300, 500, 1000):
            ax2.annotate(f"{d['Speedup']:.2f}", (d["Size"], d["Speedup"]),
                         textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.3, fontweight="bold", color="#1E3A8A")
    ax2.set_title("Прискорення (пряма схема W₀⁻¹, p = 16)", fontsize=10)
    ax2.set_xlabel("Розмірність системи N", fontsize=9.5)
    ax2.set_ylabel("Коефіцієнт прискорення S", fontsize=9.5)
    ax2.set_ylim(0, 16.5)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.2)

    plt.tight_layout()
    p3 = os.path.join(OUT_DIR, "fig3_dense_direct_time_speedup.png")
    fig.savefig(p3, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved:", p3)

    # Fig 4: Direct W0^-1 vs Combined Newton+Jacobi on Dense Matrix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=300)

    common_n = [50, 100, 150, 200, 250, 300, 500, 1000]
    dir_map = {d["Size"]: d for d in direct}
    comb_map = {d["Size"]: d for d in dense_comb}

    ax1.semilogy(common_n, [dir_map[n]["ParTimeMs"] for n in common_n], marker="o", lw=2.1, color="#DC2626",
                 label="Пряма схема W₀⁻¹ (T₁₆, мс)")
    ax1.semilogy(common_n, [comb_map[n]["ParTimeMs"] for n in common_n], marker="s", lw=2.1, color="#16A34A",
                 label="Комбінована Ньютон+Якобі (T₁₆, мс)")
    ax1.set_title("Порівняння часу T₁₆ для щільної СНАР (лог. шкала)", fontsize=10)
    ax1.set_xlabel("Розмірність системи N", fontsize=9.5)
    ax1.set_ylabel("Паралельний час T₁₆, мс", fontsize=9.5)
    ax1.grid(True, which="both", linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.3)

    n_comb = [d["Size"] for d in dense_comb]
    valid_comb = [d for d in dense_comb if d["Speedup"] >= 1.0]
    ax2.plot(n_comb, [d["Speedup"] for d in dense_comb], marker="o", lw=2.1, color="#2563EB",
             label="Експериментальне S (Ньютон+Якобі, p = 16)")
    ax2.plot([d["Size"] for d in valid_comb], [d["GustafsonSpeedup"] for d in valid_comb],
             marker="^", lw=1.9, ls="--", color="#EA580C", label="За законом Густавсона–Барсіса")
    ax2.axhline(1.0, color="#6B7280", ls=":", lw=1.2, label="Межа доцільності (S = 1)")
    for d in dense_comb:
        if d["Size"] in (300, 500, 1000, 1500):
            ax2.annotate(f"{d['Speedup']:.2f}", (d["Size"], d["Speedup"]),
                         textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.3, fontweight="bold", color="#1E3A8A")
    ax2.set_title("Прискорення комбінованої схеми на щільній СНАР (p = 16)", fontsize=10)
    ax2.set_xlabel("Розмірність системи N", fontsize=9.5)
    ax2.set_ylabel("Коефіцієнт прискорення S", fontsize=9.5)
    ax2.set_ylim(0, 15.0)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.2)

    plt.tight_layout()
    p4 = os.path.join(OUT_DIR, "fig4_dense_combined_comparison.png")
    fig.savefig(p4, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved:", p4)

    # Fig 5: Sparse CSR (k=3) Combined Newton+Jacobi
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=300)

    sp_n = [d["Size"] for d in sparse_comb]
    ax1.loglog(sp_n, [d["SeqTimeMs"] for d in sparse_comb], marker="o", lw=2.1, color="#2563EB", label="Послідовний T₁ (мс)")
    ax1.loglog(sp_n, [d["ParTimeMs"] for d in sparse_comb], marker="s", lw=2.1, color="#16A34A", label="Паралельний T₁₆ (мс)")
    ax1.set_title("Час виконання розрідженої CSR-СНАР (k = 3, Ньютон+Якобі)", fontsize=9.8)
    ax1.set_xlabel("Розмірність системи N (лог. шкала)", fontsize=9.5)
    ax1.set_ylabel("Час виконання, мс (лог. шкала)", fontsize=9.5)
    ax1.grid(True, which="both", linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.5)

    sp_valid = [d for d in sparse_comb if d["Speedup"] >= 1.0]
    ax2.semilogx(sp_n, [d["Speedup"] for d in sparse_comb], marker="o", lw=2.1, color="#2563EB", label="Експериментальне S (p = 16)")
    ax2.semilogx([d["Size"] for d in sp_valid], [d["GustafsonSpeedup"] for d in sp_valid],
                 marker="^", lw=1.9, ls="--", color="#EA580C", label="За законом Густавсона–Барсіса")
    ax2.axhline(1.0, color="#6B7280", ls=":", lw=1.2, label="Межа доцільності (S = 1)")
    for d in sparse_comb:
        if d["Size"] in (500, 10000, 50000, 100000):
            ax2.annotate(f"{d['Speedup']:.2f}", (d["Size"], d["Speedup"]),
                         textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.3, fontweight="bold", color="#1E3A8A")
    ax2.set_title("Прискорення розрідженої CSR-СНАР (k = 3, p = 16)", fontsize=9.8)
    ax2.set_xlabel("Розмірність системи N (лог. шкала)", fontsize=9.5)
    ax2.set_ylabel("Коефіцієнт прискорення S", fontsize=9.5)
    ax2.set_ylim(0, 17.5)
    ax2.grid(True, which="both", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.2)

    plt.tight_layout()
    p5 = os.path.join(OUT_DIR, "fig5_sparse_newton_jacobi.png")
    fig.savefig(p5, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved:", p5)


if __name__ == "__main__":
    create_seq_flowchart()
    create_par_flowchart()
    create_charts()
