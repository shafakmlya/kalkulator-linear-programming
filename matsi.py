import tkinter as tk
from tkinter import messagebox, ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.optimize import linprog
from itertools import combinations
import os
from PIL import Image, ImageTk  # Membutuhkan library Pillow

TOL = 1e-7

# ============================================================
#   FUNGSI-FUNGSI INTI (LOGIKA MATEMATIKA, TERPISAH DARI UI)
# ============================================================

def format_persamaan(coeffs, sense=None, rhs=None, awalan="", nama_var="x"):
    """Membentuk teks persamaan seperti: 4x0 + 18x1 <= 1296"""
    bagian = []
    for i, a in enumerate(coeffs):
        tanda = "+" if a >= 0 else "-"
        nilai = abs(a)
        if i == 0:
            teks = f"{a:g}{nama_var}{i}"
        else:
            teks = f" {tanda} {nilai:g}{nama_var}{i}"
        bagian.append(teks)
    hasil = awalan + "".join(bagian)
    if sense is not None:
        hasil += f" {sense} {rhs:g}"
    return hasil


def selesaikan_dengan_scipy(c, constraints, is_max):
    """Menggunakan scipy.linprog sebagai validasi cepat (mendukung n variabel)."""
    n = len(c)
    c_lin = [-x for x in c] if is_max else list(c)
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for con in constraints:
        coef, sense, rhs = con['coeffs'], con['sense'], con['rhs']
        if sense == '<=':
            A_ub.append(coef); b_ub.append(rhs)
        elif sense == '>=':
            A_ub.append([-a for a in coef]); b_ub.append(-rhs)
        else:  # '='
            A_eq.append(coef); b_eq.append(rhs)
    bounds = [(0, None)] * n
    hasil = linprog(
        c_lin,
        A_ub=A_ub or None, b_ub=b_ub or None,
        A_eq=A_eq or None, b_eq=b_eq or None,
        bounds=bounds, method='highs'
    )
    if hasil.success:
        z = -hasil.fun if is_max else hasil.fun
        return True, hasil.x, z, hasil.message
    return False, None, None, hasil.message


# --------------------- METODE GRAFIK (2 VARIABEL) ---------------------

def cek_memenuhi(titik, constraints, tol=1e-6):
    x0, x1 = titik
    if x0 < -tol or x1 < -tol:
        return False
    for con in constraints:
        a, b = con['coeffs']
        nilai = a * x0 + b * x1
        if con['sense'] == '<=' and nilai > con['rhs'] + tol:
            return False
        if con['sense'] == '>=' and nilai < con['rhs'] - tol:
            return False
        if con['sense'] == '=' and abs(nilai - con['rhs']) > tol:
            return False
    return True


def cari_titik_pojok(constraints):
    garis = [ (con['coeffs'][0], con['coeffs'][1], con['rhs']) for con in constraints ]
    garis_semua = garis + [(1, 0, 0), (0, 1, 0)]

    kandidat = []
    for (a1, b1, r1), (a2, b2, r2) in combinations(garis_semua, 2):
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-9:
            continue
        x0 = (r1 * b2 - r2 * b1) / det
        x1 = (a1 * r2 - a2 * r1) / det
        kandidat.append((round(x0, 6), round(x1, 6)))

    kandidat.append((0.0, 0.0))
    unik = list({p for p in kandidat})
    layak = [p for p in unik if cek_memenuhi(p, constraints)]
    return layak


def _jelaskan_perpotongan(g1, g2):
    (nama1, a1, b1, r1), (nama2, a2, b2, r2) = g1, g2
    teks = []
    teks.append(f"  * Perpotongan {nama1} dengan {nama2}:")
    teks.append(f"      ({nama1}) : {format_persamaan([a1, b1], '=', r1)}")
    teks.append(f"      ({nama2}) : {format_persamaan([a2, b2], '=', r2)}")

    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-9:
        teks.append("      (Kedua garis sejajar -> tidak ada titik potong tunggal)")
        return teks, None

    if (a1, b1, r1) == (1, 0, 0):
        x0 = 0.0
        x1 = (r2 - a2 * x0) / b2 if b2 != 0 else 0.0
        teks.append(f"      Substitusikan x0 = 0 ke ({nama2}):")
        teks.append(f"      {b2:g}x1 = {r2:g}  ->  x1 = {x1:g}")
    elif (a1, b1, r1) == (0, 1, 0):
        x1 = 0.0
        x0 = (r2 - b2 * x1) / a2 if a2 != 0 else 0.0
        teks.append(f"      Substitusikan x1 = 0 ke ({nama2}):")
        teks.append(f"      {a2:g}x0 = {r2:g}  ->  x0 = {x0:g}")
    elif (a2, b2, r2) == (1, 0, 0):
        x0 = 0.0
        x1 = (r1 - a1 * x0) / b1 if b1 != 0 else 0.0
        teks.append(f"      Substitusikan x0 = 0 ke ({nama1}):")
        teks.append(f"      {b1:g}x1 = {r1:g}  ->  x1 = {x1:g}")
    elif (a2, b2, r2) == (0, 1, 0):
        x1 = 0.0
        x0 = (r1 - b1 * x1) / a1 if a1 != 0 else 0.0
        teks.append(f"      Substitusikan x1 = 0 ke ({nama1}):")
        teks.append(f"      {a1:g}x0 = {r1:g}  ->  x0 = {x0:g}")
    else:
        if b2 != 0:
            x0 = (r1 * b2 - r2 * b1) / det
            x1 = (r2 - a2 * x0) / b2
            teks.append(f"      Dari ({nama2}): x1 = ({r2:g} - {a2:g}x0) / {b2:g}")
            teks.append(f"      Substitusi ke ({nama1}):")
            teks.append(f"      {a1:g}x0 + {b1:g}[({r2:g} - {a2:g}x0)/{b2:g}] = {r1:g}")
            teks.append(f"      -> x0 = {x0:g}")
            teks.append(f"      -> x1 = ({r2:g} - {a2:g}({x0:g})) / {b2:g} = {x1:g}")
        else:
            x0 = r2 / a2
            teks.append(f"      Dari ({nama2}): x0 = {r2:g} / {a2:g} = {x0:g}")
            teks.append(f"      Substitusi ke ({nama1}):")
            x1 = (r1 - a1 * x0) / b1 if b1 != 0 else 0.0
            teks.append(f"      {a1:g}({x0:g}) + {b1:g}x1 = {r1:g}  ->  x1 = {x1:g}")

    teks.append(f"      Titik potong: ({x0:g}, {x1:g})")
    return teks, (round(x0, 6), round(x1, 6))


def metode_grafik(c, constraints, is_max):
    titik_layak = cari_titik_pojok(constraints)

    teks = []
    teks.append("=== MODEL MATEMATIKA ===")
    kata = "Maksimumkan" if is_max else "Minimumkan"
    teks.append(f"{kata} Z = {format_persamaan(c)}")
    teks.append("Dengan kendala:")
    for i, con in enumerate(constraints, 1):
        teks.append(f"  ({i}) {format_persamaan(con['coeffs'], con['sense'], con['rhs'])}")
    teks.append("  (syarat non-negatif) x0 >= 0, x1 >= 0\n")

    teks.append("=== LANGKAH METODE GRAFIK ===")
    teks.append("Rumus pokok: setiap kendala 'a.x0 + b.x1 (op) r' digambar sebagai garis")
    teks.append("batas a.x0 + b.x1 = r, dengan titik potong sumbu:")
    for i, con in enumerate(constraints, 1):
        a, b, r = con['coeffs'][0], con['coeffs'][1], con['rhs']
        px0 = r / a if a != 0 else None
        px1 = r / b if b != 0 else None
        teks.append(
            f"  Kendala {i}: jika x1=0 -> x0 = {px0 if px0 is not None else '-'}"
            f" ; jika x0=0 -> x1 = {px1 if px1 is not None else '-'}"
        )
    teks.append("Langkah 1: Gambar semua garis kendala pada satu bidang x0-x1.")
    teks.append("Langkah 2: Uji satu titik (biasanya titik asal (0,0)) pada tiap kendala")
    teks.append("           untuk menentukan sisi/daerah yang memenuhi pertidaksamaan.")
    teks.append("Langkah 3: Daerah irisan dari SEMUA kendala (dan x0,x1 >= 0) disebut")
    teks.append("           daerah layak / feasible region.")
    teks.append("Langkah 4: Titik optimum SELALU berada di salah satu titik pojok")
    teks.append("           (titik ekstrem) daerah layak, yaitu perpotongan dua garis batas.")
    teks.append("Langkah 5: Substitusikan setiap titik pojok ke fungsi tujuan Z,")
    teks.append("           lalu bandingkan nilainya.\n")

    teks.append("=== MENCARI TITIK POJOK (ELIMINASI & SUBSTITUSI) ===")
    garis_kendala = [
        (f"Kendala {i}", con['coeffs'][0], con['coeffs'][1], con['rhs'])
        for i, con in enumerate(constraints, 1)
    ]
    garis_sumbu = [("sumbu x0 = 0", 1, 0, 0), ("sumbu x1 = 0", 0, 1, 0)]
    garis_semua = garis_kendala + garis_sumbu

    sudah_dijelaskan = set()
    for (x0t, x1t) in titik_layak:
        titik_bulat = (round(x0t, 4), round(x1t, 4))
        if titik_bulat in sudah_dijelaskan:
            continue
        if abs(x0t) < 1e-6 and abs(x1t) < 1e-6:
            teks.append("  * Titik asal (0, 0): perpotongan sumbu x0 = 0 dan x1 = 0\n")
            sudah_dijelaskan.add(titik_bulat)
            continue
        ditemukan = False
        for g1, g2 in combinations(garis_semua, 2):
            baris_teks, hasil = _jelaskan_perpotongan(g1, g2)
            if hasil is not None and abs(hasil[0] - x0t) < 1e-4 and abs(hasil[1] - x1t) < 1e-4:
                teks.extend(baris_teks)
                teks.append("")
                sudah_dijelaskan.add(titik_bulat)
                ditemukan = True
                break
        if not ditemukan:
            teks.append(f"  * Titik ({x0t:g}, {x1t:g})\n")
            sudah_dijelaskan.add(titik_bulat)

    teks.append("=== TITIK POJOK DAERAH LAYAK & NILAI Z ===")
    hasil_titik = []
    for (x0, x1) in titik_layak:
        x0 = 0.0 if abs(x0) < 1e-9 else x0
        x1 = 0.0 if abs(x1) < 1e-9 else x1
        z = c[0] * x0 + c[1] * x1
        hasil_titik.append((x0, x1, z))
    hasil_titik.sort(key=lambda t: t[2])

    for (x0, x1, z) in hasil_titik:
        teks.append(f"  Titik ({x0:g}, {x1:g})  ->  Z = {c[0]:g}({x0:g}) + {c[1]:g}({x1:g}) = {z:g}")

    if not hasil_titik:
        teks.append("  (Tidak ditemukan titik pojok yang memenuhi semua kendala -> INFEASIBLE)")
        return [], None, None, "\n".join(teks)

    if is_max:
        titik_optimal = max(hasil_titik, key=lambda t: t[2])
    else:
        titik_optimal = min(hasil_titik, key=lambda t: t[2])

    x0o, x1o, zo = titik_optimal
    teks.append("\n=== KESIMPULAN / SOLUSI OPTIMUM ===")
    teks.append(f"Karena tujuan adalah {'MEMAKSIMUMKAN' if is_max else 'MEMINIMUMKAN'} Z, dipilih")
    teks.append(f"titik pojok dengan nilai Z paling {'besar' if is_max else 'kecil'}.")
    teks.append(f"Solusi optimum: x0 = {x0o:g} ; x1 = {x1o:g}")
    teks.append(f"Nilai optimum Z = {zo:g}")

    return hasil_titik, (x0o, x1o), zo, "\n".join(teks)


def gambar_grafik(fig_ax, c, constraints, titik_pojok, titik_optimal):
    ax = fig_ax
    batas_kandidat = [5]
    for con in constraints:
        a, b, r = con['coeffs'][0], con['coeffs'][1], con['rhs']
        if a != 0: batas_kandidat.append(abs(r / a))
        if b != 0: batas_kandidat.append(abs(r / b))
    for (x0, x1) in [(p[0], p[1]) for p in titik_pojok]:
        batas_kandidat.append(x0); batas_kandidat.append(x1)
    max_val = max(batas_kandidat) * 1.35

    xs = np.linspace(0, max_val, 400)
    ys = np.linspace(0, max_val, 400)
    XX, YY = np.meshgrid(xs, ys)
    mask = (XX >= -1e-9) & (YY >= -1e-9)
    for con in constraints:
        a, b, r = con['coeffs'][0], con['coeffs'][1], con['rhs']
        nilai = a * XX + b * YY
        if con['sense'] == '<=':
            mask &= (nilai <= r + 1e-6)
        elif con['sense'] == '>=':
            mask &= (nilai >= r - 1e-6)
        else:
            mask &= (np.abs(nilai - r) <= max_val * 0.01)

    ax.contourf(XX, YY, mask.astype(int), levels=[0.5, 1.5], colors=['#a9dfbf'], alpha=0.6)

    warna = ['#2980b9', '#e67e22', '#8e44ad', '#16a085', '#c0392b', '#2c3e50']
    for i, con in enumerate(constraints):
        a, b, r = con['coeffs'][0], con['coeffs'][1], con['rhs']
        if b != 0:
            y_line = (r - a * xs) / b
            ax.plot(xs, y_line, label=f"K{i}: {format_persamaan([a,b], con['sense'], r)}",
                    color=warna[i % len(warna)])
        else:
            xv = r / a if a != 0 else 0
            ax.axvline(xv, label=f"K{i}: {format_persamaan([a,b], con['sense'], r)}",
                        color=warna[i % len(warna)])

    for (x0, x1, z) in titik_pojok:
        ax.scatter(x0, x1, color='#34495e', s=35, zorder=4)

    if titik_optimal:
        ax.scatter(*titik_optimal, color='red', s=130, zorder=5,
                    label=f"Optimal ({titik_optimal[0]:g}, {titik_optimal[1]:g})")

    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_xlabel('Variabel x0')
    ax.set_ylabel('Variabel x1')
    ax.set_title('Grafik Daerah Layak & Titik Optimum', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.axhline(0, color='black', linewidth=1)
    ax.axvline(0, color='black', linewidth=1)
    ax.legend(loc='upper right', fontsize='x-small')


# --------------------- METODE SIMPLEKS (INDICE DARI 0) ---------------------

class ModelSimpleks:
    def __init__(self, c, constraints, is_max):
        self.n = len(c)
        self.is_max = is_max
        self.c_kerja = list(c) if is_max else [-x for x in c]
        self.constraints = []
        for con in constraints:
            coef, sense, rhs = list(con['coeffs']), con['sense'], con['rhs']
            if rhs < 0:
                coef = [-a for a in coef]
                rhs = -rhs
                sense = {'<=': '>=', '>=': '<=', '=': '='}[sense]
            self.constraints.append({'coeffs': coef, 'sense': sense, 'rhs': rhs})

        # INDEKS DIMULAI DARI 0 AGAR MENJADI x0, x1
        self.col_names = [f"x{i}" for i in range(self.n)]
        self.artificial_cols = []
        m = len(self.constraints)
        extra_cols = []
        for i, con in enumerate(self.constraints):
            if con['sense'] == '<=':
                extra_cols.append((f"s{i}", i, 1.0, False))
            elif con['sense'] == '>=':
                extra_cols.append((f"e{i}", i, -1.0, False))
                extra_cols.append((f"a{i}", i, 1.0, True))
            else:
                extra_cols.append((f"a{i}", i, 1.0, True))

        for nama, _, _, is_art in extra_cols:
            self.col_names.append(nama)
            if is_art:
                self.artificial_cols.append(nama)

        total_cols = len(self.col_names)
        self.A = np.zeros((m, total_cols))
        self.b = np.zeros(m)
        for i, con in enumerate(self.constraints):
            self.A[i, :self.n] = con['coeffs']
            self.b[i] = con['rhs']
        for j, (nama, baris, nilai, is_art) in enumerate(extra_cols):
            idx_col = self.n + j
            self.A[baris, idx_col] = nilai

        self.basis_awal = [None] * m
        for i, con in enumerate(self.constraints):
            if con['sense'] == '<=':
                self.basis_awal[i] = f"s{i}"
            else:
                self.basis_awal[i] = f"a{i}"

        self.ada_artificial = len(self.artificial_cols) > 0


def cetak_tabel_teks(col_names, basis, tabel, judul, pivot_row=None, pivot_col=None, rasio=None):
    baris_teks = [judul]
    header = (f"{'Basis':<7}" + "".join(f"{nm:>9}" for nm in col_names)
              + f"{'Solusi':>10}" + f"{'Rasio':>10}")
    baris_teks.append(header)
    baris_teks.append("-" * len(header))
    
    # baris Z
    baris_teks.append(
        f"{'Z':<7}" + "".join(f"{v:>9.2f}" for v in tabel[0, :-1])
        + f"{tabel[0,-1]:>10.2f}" + f"{'':>10}"
    )
    
    # baris Kendala / Variabel Basis
    for i in range(1, tabel.shape[0]):
        tanda = "  <== BARIS PIVOT" if (pivot_row is not None and i == pivot_row) else ""
        nilai_str = ""
        for j in range(tabel.shape[1] - 1):
            v = tabel[i, j]
            if pivot_row == i and pivot_col == j:
                nilai_str += f"{'['+format(v, '.2f')+']':>9}"
            else:
                nilai_str += f"{v:>9.2f}"
                
        if pivot_col is not None and rasio is not None:
            r = rasio[i - 1]
            rasio_str = f"{r:>10.2f}" if r is not None and np.isfinite(r) else f"{'-':>10}"
        else:
            rasio_str = f"{'':>10}"
            
        baris_teks.append(f"{basis[i-1]:<7}{nilai_str}{tabel[i,-1]:>10.2f}{rasio_str}{tanda}")
        
    return "\n".join(baris_teks)


def jalankan_simplex(tabel, basis, col_names, kolom_boleh, output, label_fase, max_iter=25):
    m = tabel.shape[0] - 1
    iterasi = 0
    while iterasi < max_iter:
        baris_z = tabel[0, :-1]
        nilai_terkecil = min(baris_z[j] for j in kolom_boleh)
        if nilai_terkecil >= -1e-7:
            output.append(cetak_tabel_teks(col_names, basis, tabel, f"--- TABEL: TABEL AKHIR (OPTIMAL) ---"))
            output.append("Semua nilai baris-Z sudah >= 0  =>  OPTIMAL.\n")
            return True, tabel, basis

        pivot_col = min(kolom_boleh, key=lambda j: baris_z[j])

        rasio = []
        for i in range(1, m + 1):
            if tabel[i, pivot_col] > 1e-9:
                rasio.append(tabel[i, -1] / tabel[i, pivot_col])
            else:
                rasio.append(np.inf)

        if all(r == np.inf for r in rasio):
            output.append(f"-> Kolom {col_names[pivot_col]}: semua elemen <= 0  =>  SOLUSI TAK TERBATAS (unbounded).")
            return False, tabel, basis

        pivot_row_rel = int(np.argmin(rasio))
        pivot_row = pivot_row_rel + 1
        var_keluar = basis[pivot_row_rel]
        var_masuk = col_names[pivot_col]
        elemen_pivot = tabel[pivot_row, pivot_col]

        output.append(cetak_tabel_teks(col_names, basis, tabel,
                       f"--- TABEL: ITERASI {iterasi+1} ---",
                       pivot_row=pivot_row, pivot_col=pivot_col, rasio=rasio))
        output.append(
            f"Kolom pivot = {var_masuk}  |  Baris pivot = {var_keluar}  |  Elemen pivot = {elemen_pivot:.2f}"
            f"   =>  {var_masuk} MASUK basis menggantikan {var_keluar}\n"
        )

        tabel[pivot_row] = tabel[pivot_row] / elemen_pivot
        for i in range(tabel.shape[0]):
            if i != pivot_row:
                faktor = tabel[i, pivot_col]
                if abs(faktor) > 1e-12:
                    tabel[i] -= faktor * tabel[pivot_row]

        basis[pivot_row_rel] = var_masuk
        iterasi += 1

    output.append("!! Iterasi maksimum tercapai tanpa solusi optimal yang pasti.")
    return False, tabel, basis


def metode_simpleks(c, constraints, is_max):
    model = ModelSimpleks(c, constraints, is_max)
    output = []
    output.append("=== MENGUBAH KE BENTUK STANDAR (KANONIK) ===")
    if not is_max:
        output.append("Karena tipe soal MINIMUM, diselesaikan sebagai MAKSIMUM dari (-Z),")
        output.append("nilai Z akhir akan dikalikan -1 kembali di bagian kesimpulan.")
    output.append(f"Maksimumkan Z = {format_persamaan(model.c_kerja)}")
    for i, con in enumerate(model.constraints):
        ket = ""
        if con['sense'] == '<=':
            ket = f"+ s{i} = {con['rhs']:g}   (s{i} = variabel slack)"
        elif con['sense'] == '>=':
            ket = f"- e{i} + a{i} = {con['rhs']:g}   (e{i} = surplus, a{i} = artificial)"
        else:
            ket = f"+ a{i} = {con['rhs']:g}   (a{i} = variabel artificial)"
        output.append(f"  Kendala {i}: {format_persamaan(con['coeffs'], awalan='')} {ket}")
    output.append("")

    m, total_cols = model.A.shape
    col_names = model.col_names
    basis = list(model.basis_awal)

    def buat_tabel_awal(cost_row):
        tabel = np.zeros((m + 1, total_cols + 1))
        tabel[0, :total_cols] = cost_row
        tabel[1:, :total_cols] = model.A
        tabel[1:, -1] = model.b
        return tabel

    hasil_akhir = None

    if model.ada_artificial:
        output.append("=== FASE 1 : MEMINIMUMKAN JUMLAH VARIABEL ARTIFICIAL (W) ===")
        cost_row = np.zeros(total_cols)
        for j, nama in enumerate(col_names):
            if nama in model.artificial_cols:
                cost_row[j] = 1.0
        tabel1 = buat_tabel_awal(cost_row)

        for i, nama_basis in enumerate(basis):
            j = col_names.index(nama_basis)
            faktor = tabel1[0, j]
            if abs(faktor) > 1e-12:
                tabel1[0] -= faktor * tabel1[i + 1]

        kolom_boleh = list(range(total_cols))
        sukses, tabel1, basis = jalankan_simplex(tabel1, basis, col_names, kolom_boleh, output, "FASE 1")

        nilai_w = tabel1[0, -1]
        if nilai_w > 1e-5:
            output.append("MODEL TIDAK MEMILIKI SOLUSI LAYAK (INFEASIBLE).")
            return "\n".join(output), None, None, False

        idx_buang = [j for j, nm in enumerate(col_names) if nm in model.artificial_cols]
        idx_simpan = [j for j in range(total_cols) if j not in idx_buang]
        tabel2_awal = tabel1[:, idx_simpan + [total_cols]]
        col_names2 = [col_names[j] for j in idx_simpan]
        total_cols2 = len(col_names2)

        output.append("=== FASE 2 : MENGOPTIMALKAN FUNGSI TUJUAN ASLI ===")
        cost_row2 = np.zeros(total_cols2)
        for j, nama in enumerate(col_names2):
            if nama.startswith('x'):
                idx_x = int(nama[1:])
                cost_row2[j] = -model.c_kerja[idx_x]
        tabel2 = np.zeros((m + 1, total_cols2 + 1))
        tabel2[0, :total_cols2] = cost_row2
        tabel2[1:, :] = tabel2_awal[1:, :]

        for i, nama_basis in enumerate(basis):
            j = col_names2.index(nama_basis)
            faktor = tabel2[0, j]
            if abs(faktor) > 1e-12:
                tabel2[0] -= faktor * tabel2[i + 1]

        kolom_boleh2 = list(range(total_cols2))
        sukses2, tabel_final, basis_final = jalankan_simplex(tabel2, basis, col_names2, kolom_boleh2, output, "FASE 2")
        hasil_akhir = (tabel_final, basis_final, col_names2, sukses2)
    else:
        output.append("=== TABEL SIMPLEKS ===\n")
        cost_row = np.zeros(total_cols)
        for j, nama in enumerate(col_names):
            if nama.startswith('x'):
                idx_x = int(nama[1:])
                cost_row[j] = -model.c_kerja[idx_x]
        tabel = buat_tabel_awal(cost_row)
        kolom_boleh = list(range(total_cols))
        sukses, tabel_final, basis_final = jalankan_simplex(tabel, basis, col_names, kolom_boleh, output, "TABEL")
        hasil_akhir = (tabel_final, basis_final, col_names, sukses)

    tabel_final, basis_final, col_names_final, sukses = hasil_akhir
    if not sukses:
        return "\n".join(output), None, None, False

    n = model.n
    x_hasil = [0.0] * n
    for i, nama in enumerate(basis_final):
        if nama.startswith('x'):
            idx_x = int(nama[1:])
            x_hasil[idx_x] = tabel_final[i + 1, -1]

    z_kerja = tabel_final[0, -1]
    z_asli = z_kerja if is_max else -z_kerja

    output.append("=== KESIMPULAN METODE SIMPLEKS ===")
    for i in range(n):
        output.append(f"  x{i} = {x_hasil[i]:.4f}")
    output.append(f"  Nilai optimum Z = {z_asli:.4f}")

    return "\n".join(output), x_hasil, z_asli, True


# ============================================================
#                         ANTARMUKA (UI)
# ============================================================

class AplikasiLinearProgramming:
    MAX_VAR = 4
    MAX_KENDALA = 6

    def __init__(self, root):
        self.root = root
        self.root.title("Kalkulator Linear Programming - Project Bu Yuli")
        self.root.geometry("1200x700")
        self.root.minsize(1000, 620)

        self.warna_target = [
            (244, 246, 249), (235, 245, 251), (232, 248, 245),
            (254, 249, 231), (245, 238, 248)
        ]
        self.idx_warna_skrg = 0
        self.idx_warna_target = 1
        self.langkah_transisi = 0
        self.total_langkah = 150

        # --- HEADER BAR ---
        self.header_frame = tk.Frame(root, bg="#f4f6f9")
        self.header_frame.pack(fill=tk.X, padx=20, pady=10)

        self.left_header_subframe = tk.Frame(self.header_frame, bg="#f4f6f9")
        self.left_header_subframe.pack(side=tk.LEFT, anchor="n")

        self.lbl_kelompok = tk.Label(self.left_header_subframe, text="BY KELOMPOK 6", font=("Arial", 12, "bold"), bg="#f4f6f9", fg="#2c3e50")
        self.lbl_kelompok.pack(anchor="w")

        teks_anggota = (
            "1. IKBAR PUTRA MAULANA\n"
            "2. SHAFA KAMILIYA FATIN\n"
            "3. MUHAMMAD AR'FAN"
        )
        self.lbl_anggota = tk.Label(
            self.left_header_subframe, text=teks_anggota, font=("Times New Roman", 10, "bold"),
            justify=tk.LEFT, bg="#f4f6f9", fg="#2c3e50"
        )
        self.lbl_anggota.pack(anchor="w", pady=(2, 0))

        nama_logo = "logo_gundar.png"
        if os.path.exists(nama_logo):
            try:
                img = Image.open(nama_logo)
                img = img.resize((60, 60), Image.Resampling.LANCZOS)
                self.logo_img = ImageTk.PhotoImage(img)
                self.lbl_logo = tk.Label(self.header_frame, image=self.logo_img, bg="#f4f6f9")
                self.lbl_logo.pack(side=tk.RIGHT, anchor="n")
            except Exception as e:
                print(f"Gagal memuat logo: {e}")
        else:
            self.lbl_logo_placeholder = tk.Label(self.header_frame, text="[Logo Gundar]", font=("Arial", 10, "italic"), bg="#f4f6f9", fg="#bdc3c7")
            self.lbl_logo_placeholder.pack(side=tk.RIGHT, anchor="n")

        self.judul = tk.Label(root, text="PROGRAM OPTIMASI LINEAR PROGRAMMING", font=("Arial", 16, "bold"), bg="#f4f6f9", fg="#2c3e50")
        self.judul.pack(pady=5)

        self.main_frame = tk.Frame(root, bg="#f4f6f9")
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        self.left_border_motif = tk.Frame(self.main_frame, bg="#3498db", bd=0)
        self.left_border_motif.pack(side=tk.LEFT, fill=tk.BOTH, padx=10, pady=10)
        tk.Frame(self.left_border_motif, bg="#e67e22", height=4).pack(fill=tk.X)
        self.left_panel = tk.Frame(self.left_border_motif, width=460, bg="#ffffff", bd=0)
        self.left_panel.pack(fill=tk.BOTH, expand=True, padx=2, pady=(0, 2))
        self.left_panel.pack_propagate(False)

        self.right_border_motif = tk.Frame(self.main_frame, bg="#9b59b6", bd=0)
        self.right_border_motif.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        tk.Frame(self.right_border_motif, bg="#2c3e50", height=4).pack(fill=tk.X)
        self.right_panel = tk.Frame(self.right_border_motif, bg="#ffffff", bd=0)
        self.right_panel.pack(fill=tk.BOTH, expand=True, padx=2, pady=(0, 2))

        style = ttk.Style()
        style.configure("TNotebook", background="#ffffff")
        style.configure("TNotebook.Tab", font=("Arial", 10, "bold"), padding=[12, 5])

        self.notebook = ttk.Notebook(self.right_panel)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_grafik = tk.Frame(self.notebook, bg="#ffffff")
        self.notebook.add(self.tab_grafik, text="PENYELESAIAN METODE GRAFIK")

        self.tab_simplex = tk.Frame(self.notebook, bg="#ffffff")
        self.notebook.add(self.tab_simplex, text="PENYELESAIAN METODE SIMPLEKS")

        self.buat_ui_grafik()
        self.buat_ui_simplex()
        self.buat_komponen_input()
        self.buat_komponen_hasil()

        self.canvas = None
        self.entri_obj = []
        self.entri_kendala = []

        self.buat_form_dinamis()
        self.update_animasi_halus()

    def update_animasi_halus(self):
        warna_awal = self.warna_target[self.idx_warna_skrg]
        warna_akhir = self.warna_target[self.idx_warna_target]
        rasio = self.langkah_transisi / self.total_langkah
        r = int(warna_awal[0] + (warna_akhir[0] - warna_awal[0]) * rasio)
        g = int(warna_awal[1] + (warna_akhir[1] - warna_awal[1]) * rasio)
        b = int(warna_awal[2] + (warna_akhir[2] - warna_awal[2]) * rasio)
        warna_hex = f"#{r:02x}{g:02x}{b:02x}"

        self.root.configure(bg=warna_hex)
        self.header_frame.configure(bg=warna_hex)
        self.left_header_subframe.configure(bg=warna_hex)
        self.main_frame.configure(bg=warna_hex)
        self.judul.configure(bg=warna_hex)
        self.lbl_kelompok.configure(bg=warna_hex)
        self.lbl_anggota.configure(bg=warna_hex)
        if hasattr(self, 'lbl_logo'):
            self.lbl_logo.configure(bg=warna_hex)
        if hasattr(self, 'lbl_logo_placeholder'):
            self.lbl_logo_placeholder.configure(bg=warna_hex)

        self.langkah_transisi += 1
        if self.langkah_transisi > self.total_langkah:
            self.langkah_transisi = 0
            self.idx_warna_skrg = self.idx_warna_target
            self.idx_warna_target = (self.idx_warna_target + 1) % len(self.warna_target)
        self.root.after(20, self.update_animasi_halus)

    def buat_komponen_input(self):
        lbl_input = tk.Label(self.left_panel, text="KONFIGURASI MODEL", font=("Arial", 12, "bold"), bg="#ffffff", fg="#34495e")
        lbl_input.pack(pady=(10, 4))

        cfg_frame = tk.Frame(self.left_panel, bg="#ffffff")
        cfg_frame.pack(fill=tk.X, padx=15)

        tk.Label(cfg_frame, text="Tipe:", font=("Arial", 10, "bold"), bg="#ffffff").grid(row=0, column=0, sticky="w")
        self.var_tipe = tk.StringVar(value="Maksimum")
        rb1 = tk.Radiobutton(cfg_frame, text="Maksimum", variable=self.var_tipe, value="Maksimum", bg="#ffffff", font=("Arial", 9))
        rb2 = tk.Radiobutton(cfg_frame, text="Minimum", variable=self.var_tipe, value="Minimum", bg="#ffffff", font=("Arial", 9))
        rb1.grid(row=0, column=1, sticky="w"); rb2.grid(row=0, column=2, sticky="w")

        tk.Label(cfg_frame, text="Jumlah Variabel:", font=("Arial", 10), bg="#ffffff").grid(row=1, column=0, sticky="w", pady=4)
        self.var_jml_var = tk.IntVar(value=2)
        sp_var = tk.Spinbox(cfg_frame, from_=2, to=self.MAX_VAR, textvariable=self.var_jml_var, width=4, font=("Arial", 10))
        sp_var.grid(row=1, column=1, sticky="w")

        tk.Label(cfg_frame, text="Jumlah Kendala:", font=("Arial", 10), bg="#ffffff").grid(row=2, column=0, sticky="w", pady=4)
        self.var_jml_kendala = tk.IntVar(value=2)
        sp_kendala = tk.Spinbox(cfg_frame, from_=1, to=self.MAX_KENDALA, textvariable=self.var_jml_kendala, width=4, font=("Arial", 10))
        sp_kendala.grid(row=2, column=1, sticky="w")

        btn_buat_form = tk.Button(
            cfg_frame, text="PERBARUI FORM", font=("Arial", 9, "bold"),
            bg="#2c3e50", fg="white", bd=0, padx=8, pady=4,
            command=self.buat_form_dinamis
        )
        btn_buat_form.grid(row=1, column=2, rowspan=2, padx=(10, 0), sticky="ns")

        tk.Frame(self.left_panel, bg="#dcdde1", height=1).pack(fill=tk.X, padx=15, pady=8)

        wrap = tk.Frame(self.left_panel, bg="#ffffff")
        wrap.pack(fill=tk.X, expand=False, padx=10)

        self.form_canvas = tk.Canvas(wrap, bg="#ffffff", highlightthickness=0, height=180)
        vsb = tk.Scrollbar(wrap, orient="vertical", command=self.form_canvas.yview)
        self.form_canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.form_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.dynamic_frame = tk.Frame(self.form_canvas, bg="#ffffff")
        self.form_canvas.create_window((0, 0), window=self.dynamic_frame, anchor="nw")
        self.dynamic_frame.bind(
            "<Configure>", lambda e: self.form_canvas.configure(scrollregion=self.form_canvas.bbox("all"))
        )

        self.btn_hitung = tk.Button(
            self.left_panel, text="HITUNG (GRAFIK + SIMPLEKS)", font=("Arial", 11, "bold"),
            bg="#3498db", fg="white", bd=0, pady=10,
            activebackground="#9b59b6", activeforeground="white",
            command=self.proses_dan_hitung
        )
        self.btn_hitung.pack(pady=10, fill=tk.X, padx=15)

    def buat_form_dinamis(self):
        for w in self.dynamic_frame.winfo_children():
            w.destroy()

        n = self.var_jml_var.get()
        m = self.var_jml_kendala.get()

        tk.Label(self.dynamic_frame, text="Fungsi Tujuan Z =", font=("Arial", 9, "bold"), bg="#ffffff").grid(row=0, column=0, sticky="w", pady=(4, 2))
        self.entri_obj = []
        col = 1
        for j in range(n):
            e = tk.Entry(self.dynamic_frame, width=4, font=("Arial", 9))
            e.insert(0, "1")
            e.grid(row=0, column=col, padx=1)
            self.entri_obj.append(e)
            # LABEL DI UBAH MENJADI DI MULA DARI x0
            tk.Label(self.dynamic_frame, text=f"x{j}" + (" +" if j < n - 1 else ""), bg="#ffffff", font=("Arial", 9)).grid(row=0, column=col + 1, sticky="w")
            col += 2

        self.entri_kendala = []
        baris_awal = 1
        for i in range(m):
            r = baris_awal + i
            tk.Label(self.dynamic_frame, text=f"Kendala {i+1}:", font=("Arial", 9), bg="#ffffff").grid(row=r, column=0, sticky="w", pady=2)
            coeff_entries = []
            col = 1
            for j in range(n):
                e = tk.Entry(self.dynamic_frame, width=4, font=("Arial", 9))
                e.insert(0, "1")
                e.grid(row=r, column=col, padx=1)
                coeff_entries.append(e)
                tk.Label(self.dynamic_frame, text=f"x{j}" + (" +" if j < n - 1 else ""), bg="#ffffff", font=("Arial", 9)).grid(row=r, column=col + 1, sticky="w")
                col += 2
            cb_sense = ttk.Combobox(self.dynamic_frame, values=["<=", ">=", "="], width=3, state="readonly", font=("Arial", 9))
            cb_sense.current(0)
            cb_sense.grid(row=r, column=col, padx=2)
            col += 1
            e_rhs = tk.Entry(self.dynamic_frame, width=6, font=("Arial", 9))
            e_rhs.insert(0, "10")
            e_rhs.grid(row=r, column=col, padx=2)
            self.entri_kendala.append({'coeffs': coeff_entries, 'sense': cb_sense, 'rhs': e_rhs})

    def buat_komponen_hasil(self):
        lbl_hasil_title = tk.Label(self.left_panel, text="HASIL OPTIMASI", font=("Arial", 12, "bold"), bg="#ffffff", fg="#34495e")
        lbl_hasil_title.pack(pady=(4, 2))
        self.txt_hasil = tk.Text(self.left_panel, font=("Consolas", 10), bg="#f8f9fa", bd=1, relief=tk.SOLID, height=6)
        self.txt_hasil.pack(fill=tk.BOTH, padx=15, pady=(0, 10), expand=True)
        self.txt_hasil.insert(tk.END, "Silakan atur konfigurasi & isi form, lalu klik tombol HITUNG.")
        self.txt_hasil.config(state=tk.DISABLED)

    def buat_ui_grafik(self):
        self.paned_grafik = tk.PanedWindow(self.tab_grafik, orient=tk.VERTICAL, bg="#ffffff", sashwidth=6, sashrelief=tk.RAISED, bd=0)
        self.paned_grafik.pack(fill=tk.BOTH, expand=True)

        self.frame_canvas_grafik = tk.Frame(self.paned_grafik, bg="#ffffff")
        self.lbl_info_grafik = tk.Label(self.frame_canvas_grafik, text="Grafik akan tampil di sini (khusus untuk 2 variabel keputusan).", font=("Arial", 10, "italic"), bg="#ffffff", fg="#7f8c8d")
        self.lbl_info_grafik.pack(pady=30)
        self.paned_grafik.add(self.frame_canvas_grafik, minsize=150, height=280)

        bawah = tk.Frame(self.paned_grafik, bg="#ffffff")
        scrollbar = tk.Scrollbar(bawah)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_grafik_penjelasan = tk.Text(bawah, font=("Consolas", 12), bg="#1e2b38", fg="#ecf0f1", bd=0, yscrollcommand=scrollbar.set, wrap="word", padx=12, pady=10)
        self.txt_grafik_penjelasan.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.txt_grafik_penjelasan.yview)
        self.txt_grafik_penjelasan.config(state=tk.DISABLED)
        self.paned_grafik.add(bawah, minsize=150)

    def buat_ui_simplex(self):
        lbl_title = tk.Label(self.tab_simplex, text="LANGKAH PENGERJAAN METODE SIMPLEKS", font=("Arial", 12, "bold"), bg="#ffffff", fg="#2c3e50")
        lbl_title.pack(pady=10)

        container_tabel = tk.Frame(self.tab_simplex, bg="#ffffff")
        container_tabel.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)

        tk.Frame(container_tabel, bg="#e67e22", width=5).pack(side=tk.LEFT, fill=tk.Y)
        text_frame = tk.Frame(container_tabel, bg="#2c3e50")
        text_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.txt_simplex = tk.Text(text_frame, font=("Consolas", 11), bg="#2c3e50", fg="#ecf0f1", bd=0, yscrollcommand=scrollbar.set, wrap="none")
        self.txt_simplex.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=5)
        scrollbar.config(command=self.txt_simplex.yview)
        self.txt_simplex.config(state=tk.DISABLED)

    def ambil_model_dari_form(self):
        n = self.var_jml_var.get()
        c = [float(e.get()) for e in self.entri_obj]
        constraints = []
        for kendala in self.entri_kendala:
            coeffs = [float(e.get()) for e in kendala['coeffs']]
            sense = kendala['sense'].get()
            rhs = float(kendala['rhs'].get())
            constraints.append({'coeffs': coeffs, 'sense': sense, 'rhs': rhs})
        is_max = (self.var_tipe.get() == "Maksimum")
        return n, c, constraints, is_max

    def proses_dan_hitung(self):
        try:
            n, c, constraints, is_max = self.ambil_model_dari_form()
        except ValueError:
            messagebox.showwarning("Input Salah", "Pastikan semua kolom koefisien / RHS diisi dengan angka saja!")
            return

        sukses, x_scipy, z_scipy, pesan = selesaikan_dengan_scipy(c, constraints, is_max)

        self.txt_hasil.config(state=tk.NORMAL)
        self.txt_hasil.delete('1.0', tk.END)
        if sukses:
            ringkasan = f" STATUS: {pesan}\n ===================================\n"
            for i in range(n):
                ringkasan += f" Nilai Optimal x{i} : {round(x_scipy[i], 4)}\n"
            ringkasan += f" -----------------------------------\n"
            ringkasan += f" Nilai {'Maksimum' if is_max else 'Minimum'} Z : {round(z_scipy, 4)}\n"
            ringkasan += " ==================================="
        else:
            ringkasan = f" STATUS: {pesan}\n Model tidak memiliki solusi optimal."
        self.txt_hasil.insert(tk.END, ringkasan)
        self.txt_hasil.config(state=tk.DISABLED)

        for w in self.frame_canvas_grafik.winfo_children():
            w.destroy()

        if n == 2:
            titik_pojok, titik_optimal, z_optimal, teks_penjelasan = metode_grafik(c, constraints, is_max)
            fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=100)
            if titik_pojok:
                gambar_grafik(ax, c, constraints, titik_pojok, titik_optimal)
            else:
                ax.text(0.5, 0.5, "Tidak ada daerah layak", ha='center', va='center', transform=ax.transAxes)
            self.canvas = FigureCanvasTkAgg(fig, master=self.frame_canvas_grafik)
            self.canvas.draw()
            self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            plt.close(fig)
        else:
            teks_penjelasan = "Metode grafik hanya dapat divisualisasikan untuk model dengan 2 variabel keputusan."

        self.txt_grafik_penjelasan.config(state=tk.NORMAL)
        self.txt_grafik_penjelasan.delete('1.0', tk.END)
        self.txt_grafik_penjelasan.insert(tk.END, teks_penjelasan)
        self.txt_grafik_penjelasan.config(state=tk.DISABLED)

        teks_simplex, x_simplex, z_simplex, sukses_simplex = metode_simpleks(c, constraints, is_max)
        self.txt_simplex.config(state=tk.NORMAL)
        self.txt_simplex.delete('1.0', tk.END)
        self.txt_simplex.insert(tk.END, teks_simplex)
        self.txt_simplex.config(state=tk.DISABLED)


if __name__ == "__main__":
    root = tk.Tk()
    app = AplikasiLinearProgramming(root)
    root.mainloop()