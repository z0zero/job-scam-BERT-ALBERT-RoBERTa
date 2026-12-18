# Versi 2 (v2): Revisi Gerbang G0 untuk Arah Penelitian Deteksi Lowongan Kerja Palsu

**Keputusan G0, dikutip persis dari hakim:** **Keputusan: REVISE (arah ini belum boleh masuk Fase 1).** Rincian dan kriteria keluar G0b ada di [keputusan-g0.md](keputusan-g0.md).

**Verifikasi adversarial independen pasca-keputusan (2026-12-18).** Enam agen memeriksa ulang keputusan, *prior art*, eponim metode, sampel adendum, serta statistik dan kode. Keputusan tetap REVISE dengan default NO-GO; kriteria keluar diperketat (RV1 teks penuh, RV3(e)–(i), RV7(d) tanggal batas, RV7(e) jalur H2.2, RV8 untuk C4). Rinciannya ada di [keputusan-g0.md](keputusan-g0.md) §11 dan [laporan-revisi-g0.md](laporan-revisi-g0.md) §9.5; rekaman mentahnya di `data/g0-agent-records/verify_*.json`. Penerapan perubahan wajib itu diperiksa kritikus, pemeriksa ulang dan verifikator dalam beberapa putaran; keputusan orkestrator per putaran dicatat di KEP §11.7 dan rekamannya di `data/g0-agent-records/apply_*.json`.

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
| [laporan-revisi-g0.md](laporan-revisi-g0.md) | Laporan revisi G0 lengkap (12 bagian, termasuk §9.5 verifikasi adversarial independen), setiap angka dengan rujukan berkas dan bagian/kunci. |
| [hasil-reproduksi.md](hasil-reproduksi.md) | Ringkasan reproduksi R1–R5 (dan R6, R6b): standar, yang tidak dapat direproduksi, *checksum*, lingkungan, perintah, durasi. |
| [daftar-perubahan.md](daftar-perubahan.md) | Daftar perubahan v1 → v2: rumusan/nilai lama, rumusan/nilai baru, alasan, rujukan bukti. |
| [keputusan-g0.md](keputusan-g0.md) | Keputusan hakim G0: penilaian G1–G6, keputusan per komponen, F1–F6, revisi RV1–RV8, gerbang G0b, dan §11 verifikasi adversarial independen pasca-keputusan. |
| [revisi-konstruk-dan-statistik.md](revisi-konstruk-dan-statistik.md) | Revisi konstruk dan hipotesis (R-e, R-f) dengan analisis daya berbasis simulasi (PS) dan adendum daya bentuk tertutup (PA), serta rujukan metode (§6). |
| [matriks-prior-art.md](matriks-prior-art.md) | Matriks *prior art* 107 karya × klaim C1–C5, analisis per klaim, dan karya yang belum terbaca. |
| [matriks-prior-art.csv](matriks-prior-art.csv) | Data matriks (107 baris); 19 sel bibliografis dikoreksi oleh adendum bagian 2, dan N34 `size_matched_control` dikoreksi setelah verifikasi independen (lihat daftar perubahan). |
| [inventaris-literatur-v2.md](inventaris-literatur-v2.md) | Inventaris literatur hasil audit ulang: 301 karya unik, penjelasan selisih 286/284, sampel pemeriksaan, koreksi sitasi L029 (2026-12-18). |
| [inventaris-literatur-v2.csv](inventaris-literatur-v2.csv) | Data inventaris (301 baris). |
| [inventaris-literatur-v2-addendum.md](inventaris-literatur-v2-addendum.md) | Adendum: karya matriks di luar inventaris (N01–N68), karya baru panel (P01–P24, X01, X02), dan rujukan metode statistik (M01–M14). |
| [inventaris-literatur-v2-addendum.csv](inventaris-literatur-v2-addendum.csv) | Data adendum (131 karya; 117 di commit `e6a2666`, sebelum M01–M14). |
| [data/v1-search-records.json](data/v1-search-records.json) | Rekaman penelusuran, verifikasi dan sanggahan v1 (masukan inventaris). |
| [data/v1-review-records.json](data/v1-review-records.json) | Rekaman telaah adversarial, juri dan pilot v1 (sumber angka dan kutipan v1). |
| [data/inventory-overrides.json](data/inventory-overrides.json) | Verifikasi ulang, keputusan penggabungan dan koreksi per karya untuk inventaris v2. |
| [data/inventory-addendum-g0-part1.json](data/inventory-addendum-g0-part1.json) | Adendum bagian 1: verifikasi bibliografis karya N (batch 1). |
| [data/inventory-addendum-g0-part2.json](data/inventory-addendum-g0-part2.json) | Adendum bagian 2: verifikasi bibliografis karya N (batch 2) dan koreksi sel matriks. |
| [data/inventory-addendum-g0-part3.json](data/inventory-addendum-g0-part3.json) | Adendum bagian 3 (ADD3): karya P01–P24 dari panel *prior-art killer*. |
| [data/inventory-addendum-g0-part4.json](data/inventory-addendum-g0-part4.json) | Adendum bagian 4: rujukan metode statistik menurut eponim (M01–M14) dan koreksi matriks dari verifikasi independen. |
| [data/g0-agent-records/](data/g0-agent-records/) | 58 rekaman agen dan README: 20 rekaman Fase 0 (7 `read_*`, 4 `hunt_*`, `inventory-audit`, `matrix-build`, 4 `repro_*`, `residual_A/B`, `review_R4-replication`), 4 `panel_*` dan 6 `synth_*` dari sintesis G0, 6 `verify_*` dari verifikasi adversarial independen, serta 22 `apply_*` dari penerapan perubahan wajib dan verifikasinya (putaran 1–10; perbaikan putaran 11 dicatat di KEP §11.7). |
| [tools/build_inventory.py](tools/build_inventory.py) | Membangun ulang `inventaris-literatur-v2.{csv,md}` secara deterministik (pustaka standar, tanpa jaringan). |
| [tools/build_addendum.py](tools/build_addendum.py) | Membangun ulang `inventaris-literatur-v2-addendum.{csv,md}` dari bagian 1–4 (opsi `--strict`; menerima id N, X, P dan M). |
| `research/phase0/README.md` | Dokumentasi *harness* Fase 0: tata letak, provenans data, determinisme, R2–R6. |
| `research/phase0/run_all.sh` | Menjalankan seluruh rantai Fase 0 secara berurutan. |
| `research/phase0/src/41_power_addendum.py` | Langkah R6b: adendum daya bentuk tertutup untuk H2.2 dan H1.1, hanya dari `results/power_sim.json`; menulis `results/power_addendum.{json,md}` (PA). |
| `research/phase0/results/` | Hasil R1–R6 dan R6b (JSON/Markdown/CSV) dan `MANIFEST.sha256`. |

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
| R6b adendum daya | 41 | di bawah satu menit; tanpa pelatihan | komentar langkah R6b di `run_all.sh` |
| Total | semua | sekitar 6 jam | `replication_report.md` §1 |

Langkah 00, 26 dan 30 memerlukan jaringan (Hugging Face, Kaggle, GitHub, dan layanan `datasets-server` Hugging Face untuk RP49). Komentar di `run_all.sh` menyebut sekitar 3 jam untuk langkah 13, sedangkan log asli mencatat 8.084 detik; perbedaannya bergantung pada beban CPU.

**2. Inventaris literatur.** Keduanya hanya memakai pustaka standar dan tidak mengakses jaringan:

```bash
python3 docs/research/job-scam-novelty/v2/tools/build_inventory.py           # inventaris v2
python3 docs/research/job-scam-novelty/v2/tools/build_addendum.py --strict   # adendum G0
```

Keadaan kini (setelah commit `d0fa42b`, dibangun ulang di salinan terpisah pada 2026-12-18, identik byte demi byte):
- `build_inventory.py`: 301 karya; CSV `0f92fd5e…051c`, MD `66e70ad0…fbfa3`. Satu-satunya perubahan isi adalah sitasi L029.
- `build_addendum.py --strict`: keluar dengan kode 0; 131 karya, 1 ditolak; CSV `c952a46d…ab08`, MD `8aef7bc9…e0db`.

Nilai lama di `e6a2666` sudah usang: inventaris CSV `0375a391…5baa`, MD `a166b66b…f790`; adendum CSV `297dd5bb…bbf3b`, MD `fb9b1a5b…2d3d` (117 karya). Riwayat skripnya ada di [laporan-revisi-g0.md](laporan-revisi-g0.md) §4.3–4.4.

**3. Checksum hasil.**

```bash
cd research/phase0/results && sha256sum -c MANIFEST.sha256
```

Kini (commit `055af3f`, diperiksa 2026-12-18): **37 entri, semuanya OK**, termasuk `power_sim.*` (R6) dan `power_addendum.*` (R6b). sha256 MANIFEST `b7ce4daf…73e1`. Riwayatnya: 33 entri di `dbe8397`, 35 entri di `c9b9087` dan `e6a2666`, 37 entri kini. Catatan orkestrator "32/32" adalah salah hitung; jumlah sebenarnya saat itu 33 ([laporan-revisi-g0.md](laporan-revisi-g0.md) §2.2).

## Status butir mandat R-a sampai R-f

Status diambil dari [keputusan-g0.md](keputusan-g0.md) §5.2, setelah verifikasi adversarial independen.

| Butir | Status | Rujukan |
|---|---|---|
| R-a verifikasi sumber primer | Dijalankan, belum lengkap. Masih terbuka: badan jurnal Jobu, Lee & Cho, Wang POM, artikel Sun, teks penuh P01, naskah Xiao. Diteruskan ke RV1. | [laporan-revisi-g0.md](laporan-revisi-g0.md) §3; `matriks-prior-art.md` §(d) |
| R-b audit inventaris | Dijalankan untuk N01–N68. Versi awal keputusan G0 mencatat bahwa ADD3 (P01–P24) belum dapat dibangun; catatan itu sudah usang di `e6a2666`. Kini `build_addendum.py` menerima id P dan M, dan `--strict` keluar dengan kode 0 (131 karya, commit `d0fa42b`). Regenerasi MANIFEST selesai (37 entri). Yang tersisa dari RV4: keluaran L1/L2. | [laporan-revisi-g0.md](laporan-revisi-g0.md) §4; [daftar-perubahan.md](daftar-perubahan.md) |
| R-c reproduksi | Selesai dan lulus (R1, R3, R4). | [hasil-reproduksi.md](hasil-reproduksi.md); [laporan-revisi-g0.md](laporan-revisi-g0.md) §5 |
| R-d eksperimen linear terkendali | Selesai, dilengkapi NEXT-NEAREST. Kontrol yang dipadankan distribusi kemiripan dan SE klaster terhitung masih kurang. Diteruskan ke RV3 (L1/L2). | [laporan-revisi-g0.md](laporan-revisi-g0.md) §6 |
| R-e1 BTDM | Diterima sebagai istilah. Keandalannya belum terbukti. Metode koding kehadiran bukti/isyarat sudah terbit di domain lain (P06, P13); konstruknya analog, bukan identik. | [laporan-revisi-g0.md](laporan-revisi-g0.md) §8 |
| R-e2 klaster kemiripan leksikal | Diterima sebagai unit *resampling*. | [laporan-revisi-g0.md](laporan-revisi-g0.md) §8 |
| R-e3 sensitivitas terhadap penghapusan near-duplicate | Diterima dengan modifikasi: dibaca sebagai "ketergantungan deteksi pada kemiripan latih", dengan near-duplicate sebagai ujungnya. | [laporan-revisi-g0.md](laporan-revisi-g0.md) §6, §8 |
| R-f konsistensi statistik; orisinalitas interaksi C3 | Konsistensi baru sebagian (REV §4 masih memuat [BELUM]; daya H2.2 terlalu optimistis dan kini dihitung ulang di PA; Holm belum diterapkan pada aturan keputusan). Label galat tipe I sudah diperbaiki (commit `c9b9087`). Orisinalitas interaksi ditolak. | [laporan-revisi-g0.md](laporan-revisi-g0.md) §8, §9 |

## Keputusan

**Keputusan: REVISE (arah ini belum boleh masuk Fase 1).** Lihat [keputusan-g0.md](keputusan-g0.md): bila kriteria keluar G0b di §6 tidak terpenuhi, atau G0b belum diadakan pada tanggal batas yang berlaku (RV7(d), atau tanggal batas baru setelah pilot gagal), putusannya otomatis menjadi NO-GO. Menurut aturan default di sana, kriteria khusus inti hanya dinilai untuk inti yang dipilih di RV7(b), dan kegagalan yang milik satu inti hanya mengakhiri inti itu; pengguna lalu boleh beralih ke inti lain satu kali untuk seluruh arah, secara tertulis, sebelum tanggal batas yang berlaku, bila inti lain itu belum berakhir. Setelah pilot gagal (pilot κ untuk C2, pilot penulisan untuk C4), peralihan hanya terjadi bila catatan pasca-pilot berbunyi beralih (tanggal batas baru dihitung dari saat pilot gagal); bila catatan berbunyi tidak beralih atau peralihan tidak tersedia, NO-GO berlaku saat pilot gagal. Prasyarat G0b: RV7(a), RV7(c) dengan tanggal batas pilot, dan catatan pasca-pilot (termasuk lama tanggal batas baru bila beralih). Arah ini NO-GO bila tidak ada inti yang tersisa, atau bila kriteria yang bukan milik satu inti gagal (RV2, RV3(a), RV4, RV7(a) bila jawabannya "ya", RV7(b) dan RV7(d)). L1/L2, baris C1/C3 dari RV3 dan RV6 bukan syarat G0b. Ringkasan ini tidak mengubah aturan; bila berbeda, KEP §6 yang berlaku. Verifikasi adversarial independen tidak mengubah keputusan ini (§11).
