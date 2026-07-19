# Kalkulator Optimasi Linear Programming (Metode Grafik & Simpleks)

Aplikasi web berbasis interaktif yang dirancang untuk menyelesaikan berbagai model optimasi **Linear Programming** menggunakan dua pendekatan utama: **Metode Grafik** (khusus untuk 2 variabel keputusan) dan **Metode Simpleks** lengkap dengan langkah-langkah pengerjaan serta iterasi tabelnya.

Project ini dideploy secara online menggunakan Streamlit Community Cloud.

---

### 👥 Dikembangkan Oleh:
* **Ikbar Putra Maulana**
* **Shafa Kamiliya Fatin**
* **Muhammad Ar'fan**

---

### 🚀 Fitur Utama Aplikasi
* **Konfigurasi Model Dinamis**: Mendukung input dinamis hingga 4 variabel keputusan dan 6 kendala pertidaksamaan (`<=`, `>=`, `=`).
* **Penyelesaian Metode Grafik**: Visualisasi interaktif daerah layak (*feasible region*) serta penandaan titik optimal secara presisi. Lengkap dengan penjelasan eliminasi/substitusi titik pojok.
* **Penyelesaian Metode Simpleks**: Menampilkan transformasi ke bentuk kanonik/standar hingga proses iterasi perpindahan basis pada tabel simpleks secara transparan.
---

### 🛠️ Teknologi yang Digunakan
* **Python** (Bahasa Pemrograman Utama)
* **Streamlit** (Framework Aplikasi Web)
* **NumPy** & **SciPy** (Komputasi Matematika & Validasi Linear Programming)
* **Matplotlib** (Visualisasi Bidang Grafik)
