# Versi 2 (v2): Revisi Gerbang G0 untuk Arah Penelitian Deteksi Lowongan Kerja Palsu

**Keputusan G0, dikutip persis dari hakim:** **Keputusan: REVISE (arah ini belum boleh masuk Fase 1).** Rincian dan kriteria keluar G0b ada di [keputusan-g0.md](keputusan-g0.md).

## Apa itu v2

- v2 adalah versi yang dapat diaudit dari investigasi *research gap* dan *novelty* deteksi lowongan kerja palsu. Isinya hasil Fase 0 (gerbang G0): verifikasi kebaruan dari sumber primer, audit inventaris literatur, reproduksi pilot dan *probe* penelaah v1, eksperimen linear terkendali, revisi konstruk dan desain statistik, telaah adversarial oleh panel, dan keputusan hakim.
- **v1 disimpan tanpa perubahan sebagai catatan sejarah.** Berkasnya adalah `../README.md`, `../01-tinjauan-literatur.md` sampai `../04-daftar-pustaka.md`, `../lampiran-a-inventaris-literatur.md` dan `../pilot/` (commit `22e6c82`). Pemeriksaan `git diff 22e6c82` atas berkas v1, `app.py`, `src/`, `tests/` dan *notebook* pada 2026-12-18 kosong.
- Bukti empiris v2 berada di `research/phase0/` (kode, hasil, dan `MANIFEST.sha256`). Dokumen v2 hanya merujuk angka yang tereproduksi di `research/phase0/results/` atau dinyatakan oleh sumber primer yang dikutip.
- **Istilah.** v2 memakai *bukti tekstual yang dapat diamati manusia* (BTDM), *klaster kemiripan leksikal*, dan *sensitivitas terhadap penghapusan near-duplicate*. Istilah v1 ("text-decidability", "kampanye", "memorisasi"/"hafalan") hanya muncul saat mengutip atau menggambarkan v1.
- Tidak ada Transformer yang dilatih atau dijalankan, tidak ada anotasi manusia, tidak ada panggilan API LLM, dan tidak ada biaya pada Fase 0.

## Indeks berkas

Semua jalur relatif terhadap direktori ini (`docs/research/job-scam-novelty/v2/`), kecuali yang diawali `research/`.

| Berkas | Isi (satu baris) |
|---|---|
| [README.md](README.md) | Berkas ini: indeks, cara audit, status R-a sampai R-f, keputusan. |
| [laporan-revisi-g0.md](laporan-revisi-g0.md) | Laporan revisi G0 lengkap (12 bagian), setiap angka dengan rujukan berkas dan bagian/kunci. |
| [hasil-reproduksi.md](hasil-reproduksi.md) | Ringkasan reproduksi R1–R5 (dan R6): standar, yang tidak dapat direproduksi, *checksum*, lingkungan, perintah, durasi. |
| [daftar-perubahan.md](daftar-perubahan.md) | Daftar perubahan v1 → v2: rumusan/nilai lama, rumusan/nilai baru, alasan, rujukan bukti. |
| [keputusan-g0.md](keputusan-g0.md) | Keputusan hakim G0: penilaian G1–G6, keputusan per komponen, F1–F6, revisi RV1–RV7, gerbang G0b. |
| [revisi-konstruk-dan-statistik.md](revisi-konstruk-dan-statistik.md) | Revisi konstruk dan hipotesis (R-e, R-f) dengan analisis daya berbasis simulasi. |
| [matriks-prior-art.md](matriks-prior-art.md) | Matriks *prior art* 107 karya × klaim C1–C5, analisis per klaim, dan karya yang belum terbaca. |
| [matriks-prior-art.csv](matriks-prior-art.csv) | Data matriks (107 baris); 19 sel bibliografis dikoreksi oleh adendum bagian 2 (lihat daftar perubahan). |
| [inventaris-literatur-v2.md](inventaris-literatur-v2.md) | Inventaris literatur hasil audit ulang: 301 karya unik, penjelasan selisih 286/284, sampel pemeriksaan. |
| [inventaris-literatur-v2.csv](inventaris-literatur-v2.csv) | Data inventaris (301 baris). |
| [inventaris-literatur-v2-addendum.md](inventaris-literatur-v2-addendum.md) | Adendum: karya matriks di luar inventaris (N01–N68) dan karya baru panel (P01–P24, X01, X02). |
| [inventaris-literatur-v2-addendum.csv](inventaris-literatur-v2-addendum.csv) | Data adendum (117 karya). |
| [data/v1-search-records.json](data/v1-search-records.json) | Rekaman penelusuran, verifikasi dan sanggahan v1 (masukan inventaris). |
| [data/v1-review-records.json](data/v1-review-records.json) | Rekaman telaah adversarial, juri dan pilot v1 (sumber angka dan kutipan v1). |
| [data/inventory-overrides.json](data/inventory-overrides.json) | Verifikasi ulang, keputusan penggabungan dan koreksi per karya untuk inventaris v2. |
| [data/inventory-addendum-g0-part1.json](data/inventory-addendum-g0-part1.json) | Adendum bagian 1: verifikasi bibliografis karya N (batch 1). |
| [data/inventory-addendum-g0-part2.json](data/inventory-addendum-g0-part2.json) | Adendum bagian 2: verifikasi bibliografis karya N (batch 2) dan koreksi sel matriks. |
| [data/inventory-addendum-g0-part3.json](data/inventory-addendum-g0-part3.json) | Adendum bagian 3 (ADD3): karya P01–P24 dari panel *prior-art killer*. |
| [data/g0-agent-records/](data/g0-agent-records/) | 20 rekaman agen Fase 0 dan README: 7 `read_*`, 4 `hunt_*`, `inventory-audit`, `matrix-build`, 4 `repro_*`, `residual_A/B`, `review_R4-replication`. |
| [tools/build_inventory.py](tools/build_inventory.py) | Membangun ulang `inventaris-literatur-v2.{csv,md}` secara deterministik (pustaka standar, tanpa jaringan). |
| [tools/build_addendum.py](tools/build_addendum.py) | Membangun ulang `inventaris-literatur-v2-addendum.{csv,md}` dari bagian 1–3 (opsi `--strict`). |
| `research/phase0/README.md` | Dokumentasi *harness* Fase 0: tata letak, provenans data, determinisme, R2–R6. |
| `research/phase0/run_all.sh` | Menjalankan seluruh rantai Fase 0 secara berurutan. |
| `research/phase0/results/` | Hasil R1–R6 (JSON/Markdown/CSV) dan `MANIFEST.sha256`. |

## Cara mengaudit dan menjalankan ulang

**1. Fase 0 (empiris).** Lingkungan yang dipakai: CPython 3.13.18 dengan versi pustaka di `research/phase0/requirements.txt` (`research/phase0/README.md` bagian "Environment"). Versi ini berbeda dari Python 3.12 milik aplikasi; *harness* tidak memakai Torch.

```bash
cd research/phase0
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh            # memakai cache unduhan dan checkpoint bila ada
# CLEAN=1, CLEAN_R2=1, CLEAN_RP=1, CLEAN_NAUDE=1, CLEAN_R4=1: hitung ulang dari nol
# OFFLINE=1: tanpa jaringan; FORCE_DOWNLOAD=1: unduh ulang semua salinan data
```

Perkiraan durasi (dari nol, 4 CPU, tanpa GPU):

| Bagian | Langkah | Durasi | Sumber |
|---|---|---|---|
| R1 pilot | 00–03b | sekitar 6 menit (5 mnt 43 dtk dan 5 mnt 37 dtk pada dua putaran) | `research/phase0/README.md` "Determinism" |
| R2 eksperimen terkendali | 10–12; 13; 14–15 | sekitar 8 menit; sekitar 2 jam 15 menit dengan 3 proses (8.084 dtk); sekitar 2,5 menit | `research/phase0/README.md` "Controlled linear experiment"; `replication_report.md` §1 |
| R3 *probe* penelaah | 20–29 | 2–2,5 jam (sekitar 2,5 menit dari *checkpoint*) | `research/phase0/README.md` "Reproduction of the v1 reviewer probes" |
| R5 tipe Naude | 30–33 | 30–45 menit (sekitar 30 detik dari *checkpoint*) | `research/phase0/README.md` "Exploratory: Naude" |
| R4 replikasi independen | 90–91 | sekitar 1 jam (sekitar 1,5 menit per partisi × 30) | `replication_report.md` §1; komentar `run_all.sh` |
| R6 simulasi daya | 40 | sekitar 4 menit, satu proses | `research/phase0/README.md` "Simulation-based power" |
| Total | semua | sekitar 6 jam | `replication_report.md` §1 |

Langkah 00, 26 dan 30 memerlukan jaringan (Hugging Face, Kaggle, GitHub, dan layanan `datasets-server` Hugging Face untuk RP49). Komentar di `run_all.sh` menyebut sekitar 3 jam untuk langkah 13, sedangkan log asli mencatat 8.084 detik; perbedaannya bergantung pada beban CPU.

**2. Inventaris literatur.** Keduanya hanya memakai pustaka standar dan tidak mengakses jaringan:

```bash
python3 docs/research/job-scam-novelty/v2/tools/build_inventory.py           # inventaris v2
python3 docs/research/job-scam-novelty/v2/tools/build_addendum.py --strict   # adendum G0
```

Pada 2026-12-18, `build_inventory.py` yang dijalankan di salinan terpisah menghasilkan berkas yang identik byte demi byte dengan berkas di repositori (CSV `0375a391…5baa`, MD `a166b66b…f790`). `build_addendum.py` dijalankan dua kali (tanpa opsi dan dengan `--strict`); keduanya keluar dengan kode 0, dan hasilnya identik (CSV `297dd5bb…bbf3b`, MD `fb9b1a5b…2d3d`). Untuk itu skripnya diperluas agar menerima id P (lihat [laporan-revisi-g0.md](laporan-revisi-g0.md) §4.4).

**3. Checksum hasil.**

```bash
cd research/phase0/results && sha256sum -c MANIFEST.sha256
```

Pada 2026-12-18: 33 entri, semuanya OK. `power_sim.json` dan `power_sim.md` (R6) **belum tercantum** dan harus dimasukkan saat MANIFEST diregenerasi (RV4 di [keputusan-g0.md](keputusan-g0.md) §6). Catatan orkestrator menyebut "32/32"; selisih ini dicatat di [laporan-revisi-g0.md](laporan-revisi-g0.md) §2.

## Status butir mandat R-a sampai R-f

Status diambil dari [keputusan-g0.md](keputusan-g0.md) §5.2. Satu pembaruan faktual untuk R-b ditandai.

| Butir | Status | Rujukan |
|---|---|---|
| R-a verifikasi sumber primer | Dijalankan, belum lengkap. Masih terbuka: badan jurnal Jobu, Lee & Cho, Wang POM, artikel Sun, teks penuh P01, naskah Xiao. Diteruskan ke RV1. | [laporan-revisi-g0.md](laporan-revisi-g0.md) §3; `matriks-prior-art.md` §(d) |
| R-b audit inventaris | Dijalankan untuk N01–N68. Keputusan G0 mencatat bahwa ADD3 (P01–P24) belum dapat dibangun. **Pembaruan setelah keputusan:** `build_addendum.py` kini menerima id P, dan `--strict` keluar dengan kode 0. Regenerasi MANIFEST masih terbuka (RV4). | [laporan-revisi-g0.md](laporan-revisi-g0.md) §4; [daftar-perubahan.md](daftar-perubahan.md) |
| R-c reproduksi | Selesai dan lulus (R1, R3, R4). | [hasil-reproduksi.md](hasil-reproduksi.md); [laporan-revisi-g0.md](laporan-revisi-g0.md) §5 |
| R-d eksperimen linear terkendali | Selesai, dilengkapi NEXT-NEAREST. Kontrol yang dipadankan distribusi kemiripan dan SE klaster terhitung masih kurang. Diteruskan ke RV3 (L1/L2). | [laporan-revisi-g0.md](laporan-revisi-g0.md) §6 |
| R-e1 BTDM | Diterima sebagai istilah. Keandalannya belum terbukti, dan konstruknya sudah terbit di domain lain (P06). | [laporan-revisi-g0.md](laporan-revisi-g0.md) §8 |
| R-e2 klaster kemiripan leksikal | Diterima sebagai unit *resampling*. | [laporan-revisi-g0.md](laporan-revisi-g0.md) §8 |
| R-e3 sensitivitas terhadap penghapusan near-duplicate | Diterima dengan modifikasi: dibaca sebagai "ketergantungan deteksi pada kemiripan latih", dengan near-duplicate sebagai ujungnya. | [laporan-revisi-g0.md](laporan-revisi-g0.md) §6, §8 |
| R-f konsistensi statistik; orisinalitas interaksi C3 | Konsistensi baru sebagian (REV §4 masih memuat [BELUM]; label galat tipe I keliru). Orisinalitas interaksi ditolak. | [laporan-revisi-g0.md](laporan-revisi-g0.md) §8, §9 |

## Keputusan

**Keputusan: REVISE (arah ini belum boleh masuk Fase 1).** Lihat [keputusan-g0.md](keputusan-g0.md): bila kriteria keluar G0b di §6 tidak terpenuhi, putusannya otomatis menjadi NO-GO.
