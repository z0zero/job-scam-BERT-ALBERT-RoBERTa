# Hasil Reproduksi Fase 0 (R1–R5, dengan R4 dan R6)

Ringkasan ringkas untuk auditor. Rinciannya ada di [laporan-revisi-g0.md](laporan-revisi-g0.md) §2 dan §5–7; singkatan sumber mengikuti dokumen itu. Semua angka berasal dari `research/phase0/results/`. Tidak ada Transformer yang dijalankan, tidak ada anotasi manusia, tidak ada panggilan API LLM, dan tidak ada biaya.

## 1. Apa yang direproduksi dan dengan standar apa

| Tugas | Yang direproduksi | Standar | Hasil | Sumber |
|---|---|---|---|---|
| **R1** pilot EMSCAD v1 | Semua nilai di `pilot/p1.json`, `p2.json`, `p3.json` v1 dan angka prosa pilot v1 (V1R `pilot.numbers`, `pilot.findings`, `pilot.method`) | Eksak (integer/string/float IEEE sama); toleransi 1e-4 untuk *float* JSON; prosa sama setelah pembulatan ke presisi v1; "konsisten" bila v1 memberi rentang | JSON: 415 nilai, 404 eksak, 11 dalam toleransi (maks. 9,03e-07), 0 *mismatch*. Prosa: 273 baris, 264 eksak, 6 konsisten, 3 *mismatch* (kesalahan prosa v1). *Seed* LinearSVC: perubahan skor maks. 3,56e-05, prediksi identik. | `pilot_reproduction.md` *Summary*, *Tolerance* |
| **R2** eksperimen linear terkendali | Bukan reproduksi v1; eksperimen baru dengan rencana tertulis (`controlled_experiment_plan.md`). Kondisi FULL dan *random split* M1 mereproduksi AP/F1 acak v1 bit demi bit. | 12 pemeriksaan kewarasan pra-spesifikasi (misalnya jumlah per kelas CONTROL sama dengan PURGED pada 1.190/1.190 kondisi); putaran kedua untuk langkah 10–12, 14 dan 133 unit model | Semua pemeriksaan lulus. Putaran kedua identik (`r2_rerun_check.json`). Kontras primer +0,0757 AP NB [+0,0547; +0,0967]. | `controlled_experiment.md` §1, §3; `research/phase0/README.md` "Controlled linear experiment" |
| **R3** *probe* penelaah v1 | 99 klaim yang dihitung penelaah v1 (V1R), dihitung ulang dengan *seed* tetap; definisi dipulihkan dari rekaman dan sisa skrip | Hitungan harus sama persis; nilai lain dalam setengah satuan digit terakhir, atau satu satuan untuk nilai dari model terlatih; toleransi khusus di `src/rp_claims.py` untuk klaim "sekitar" | 80 REPRODUCED, 9 SENSITIVE, 10 NOT-REPRODUCIBLE, 0 REPRODUCED-DIFFERENT. Pada desain serangan 3.1, FULL dan PURGED sama persis dengan keluaran per-*seed* penelaah di 10 *seed*. | `reviewer_probes.md` (baris status, *Tolerance*); `research/phase0/README.md` "Reproduction of the v1 reviewer probes" |
| **R4** replikasi independen | (a) Ulang ruang-bersih dari unduhan baru; (b) implementasi ulang R2 tanpa mengimpor `src/`; (c) pemetaan ulang Naude lewat rute lain | Identik byte demi byte; selisih per partisi ≤ 6 digit signifikan | (a) 27 berkas hasil identik; satu-satunya selisih adalah `platform.release` di `environment.json`. (b) FULL/PURGED cocok di 30 partisi (maks. 5e-7); delta_leak_R +0,0749 [+0,0539; +0,0959]. (c) 814 dari 817 baris setuju (99,6%). Dua *bug* langkah 29 diperbaiki: RP39 menjadi SENSITIVE, dan langkah 29 tidak lagi berhenti bila pengambilan jaringan gagal. | `replication_report.md` §1, §2, §4, §8 |
| **R5** tipe Naude (eksploratif) | Pemetaan label tipe rilis Naude ke 866 fraud EMSCAD, serta recall menurut tipe × eksposur | FULL dan PURGED dibandingkan dengan R2 per partisi | Pemetaan 862/866, 856 bertipe. FULL dan PURGED sama dengan R2 pada 30 partisi (selisih AP maks. 0). | `naude_types.md` §2, §5 |
| **R6** simulasi daya | Tidak melatih model. Skor M1 yang tersimpan dihitung ulang dan dicek terhadap rekaman R2. | Selisih maks. 0 pada 210 unit; dua putaran identik byte demi byte | Recall@FPR1% dan AP cocok (maks. selisih 0). Bootstrap klaster dalam partisi cocok dengan R2 §9 (SD 0,0182 lawan 0,0188). | `power_sim.md` §A1, §B; `research/phase0/README.md` "Simulation-based power" |

## 2. Yang tidak dapat direproduksi, dan alasannya

- **R3, 10 klaim NOT-REPRODUCIBLE** (`reviewer_probes.md`).
  - Sebagian besar karena masukannya hilang: skrip penelaah v1 tertimpa di folder kerja bersama, misalnya RP04–RP07 dan RP14–RP16.
  - Sisanya berupa bacaan manusia atas sampel 14 posting, atau pengamatan keadaan web.
  - RP06–RP07 ("detektor *few-shot*" yang salah menandai 21–26% kontrol) memakai TF-IDF + regresi logistik, bukan LLM. Angka itu tidak boleh dikutip sebagai laju LLM.
  - Klaim NOT-REPRODUCIBLE tidak dipakai dalam keputusan (KEP §2 G6).
- **R3, 9 klaim SENSITIVE.** Nilainya bergantung pada pilihan yang tidak dicatat: set regex, set *seed*, lengan yang disertakan, atau subsampel acak. Contohnya RP12, RP33, RP39, RP40 dan RP98 (`reviewer_probes.md`; `replication_report.md` §4).
- **R1, 3 *mismatch* prosa v1** (lihat [daftar-perubahan.md](daftar-perubahan.md) bagian A):
  - pasangan 5451/2741;
  - F1 unigram 0,868 (seharusnya 0,870);
  - PR-AUC unigram 0,942 (seharusnya 0,928).

  Ketiganya kesalahan penulisan v1 yang bertentangan dengan berkas keluaran v1 sendiri, bukan kegagalan reproduksi (`pilot_reproduction.md` "Mismatches").
- **Verifikasi dataset terhadap berkas asli University of the Aegean tidak dapat dilakukan.** Sertifikat HTTPS tidak cocok dengan host, Wayback Machine tidak terjangkau, dan Zenodo mengembalikan 403 (`research/phase0/README.md` "Data provenance").
- **Ketergantungan pada layanan hidup.**
  - RP49 memakai `datasets-server` Hugging Face secara langsung. Layanan itu mengembalikan HTTP 503 empat kali selama ulang ruang-bersih sebelum berhasil (`replication_report.md` §1, §7 butir 5).
  - `data_provenance.json` dapat berubah bila cermin berubah (`research/phase0/README.md` "Determinism").
- **Reproduksi parsial pada R4.** Hanya 233 dari 2.190 unit R2, 11 dari 139 unit R3, dan 3 dari 30 partisi R5 yang dihitung ulang dari nol. Sisanya disalin dan diperiksa lewat agregat (`replication_report.md` §1, §7 butir 4).
- **`r2_rerun_check.json`** dihasilkan oleh `src/16_r2_rerun_check.py`, yang tidak dijalankan `run_all.sh` (`replication_report.md` §7 butir 7).
- **Angka tesis** di `artifacts/summary/` (BERT/ALBERT/RoBERTa) belum direproduksi oleh Fase 0 dan tidak dipakai (KEP §4 butir 5).
- **Label Naude.** Label tipe tidak bisa diverifikasi sebagai data yang persis dipakai artikel Naude: CSV baru ditambahkan ke repositori pada 2026-07-11 dan tidak ber-`job_id` (`naude_types.md` §8 butir 6).

## 3. Checksum

**Data masukan**

| Berkas | sha256 | Sumber |
|---|---|---|
| EMSCAD `fake_job_postings.csv` (Kaggle, 50.061.601 byte) | `59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60` | `research/phase0/README.md` "Data provenance" |
| Naude `emscad_types_anon_upsampled_1.csv` (commit `566f4c3d…aca4`) | `d63a0a3a821819943ce455249c7fe300a62ff39608468532dce59a0db3b8cf04` | `naude_types.md` §1 |

**Hasil Fase 0.** Semua berkas di `research/phase0/results/` kecuali `power_sim.*` tercantum di `MANIFEST.sha256`. Pemeriksaan 2026-12-18 memberi 33 entri, semuanya OK. Sha256 MANIFEST sendiri: `d21fd43e62d0cc26d0c08e983200ce087876626b09c7dd86a109038212d76600`. Berkas kunci:

| Berkas | sha256 |
|---|---|
| `pilot_reproduction.md` | `946c1e3d33ee3497ad7c2959a8808dcf578c132531b3dcffd2e18e2bcf6f94ef` |
| `controlled_experiment_plan.md` | `2b4f03b0d89a6c38deeb6827f7c202e8dc909d4cd99d2f8f8bebf9e2e2101c81` |
| `controlled_experiment.md` | `23e40dd3c67537100050b8eb8c5232b2efa03492712fa7a6f20a6ed4624e5e5e` |
| `r2_rerun_check.json` | `55e0f3c32a5cdee76584945d0893469397232b505206bdb085da37d68f764a83` |
| `reviewer_probes.md` | `2fd5aac43de1e63b8a8c4b27612db0f852f9c9257ac47f83a49e0f3fecbb90b5` |
| `naude_types.md` | `9df513f6e2a6e26e270c0fb217b9a8db02817d444725e44603d9d2114a4510a1` |
| `replication_report.md` | `d2c1854405a9796be04d533daf810ccb80e5c7f3a8b4a53cbdff64620ec4582c` |
| `replication_independent.json` | `af2d158284861d764f5ea65aa685ebfd324d4bce6c559e3588357a773d4933c5` |
| `data_provenance.json` | `19e278c660c9fdca38bd4baea0eef96a514fee7c8e2239c58cd878c393dfec1a` |
| `environment.json` | `879d154542f00ca51522ad26fcb26d4d0601b5947f383e83ef7fea3e146d5b71` |
| `power_sim.json` (belum di MANIFEST) | `62a869f93306837c7bbf820d9a90c77df5da5dfb6f447597dfe0ba15cca8df4f` |
| `power_sim.md` (belum di MANIFEST) | `01fa23c53fd81f5006bef9df190fe5281762e5ed4046b9dd5ee7bd711353d761` |
| `src/40_power_sim.py` | `2d8e842db6665dff74732a26b593d2d40fd4e0830d480097b7b75f8859586f42` |

**Inventaris v2** (dibangun ulang 2026-12-18, identik):

| Berkas | sha256 |
|---|---|
| `inventaris-literatur-v2.csv` | `0375a391fa4a852a442638d5e458ccba401d9657c4805ff2c1cf80068cbe5baa` |
| `inventaris-literatur-v2.md` | `a166b66b5da2ad0c3b25be1647a23761169aee24415ce2e346a63c377c4df790` |
| `inventaris-literatur-v2-addendum.csv` | `297dd5bb82695d4c2c5a7ae6b08e3353191ec5a4ddf66a9cb0298352723bbf3b` |
| `inventaris-literatur-v2-addendum.md` | `fb9b1a5befe0e11968f1a3ff0bffa86ccce54db9ff33336fd69ecd6f6cd52d3d` |
| `tools/build_inventory.py` | `21aaebc5926a605cfa54f5f73ae7a6417a110a4920af550e69e6fca9178aba0a` |
| `tools/build_addendum.py` (setelah perluasan id P) | `6b4e08c4e79a32359737badf9b8ddb357c65a528058dd947ebeca44d79673cf3` |

## 4. Lingkungan

- CPython 3.13.18 (Clang 23.1.3), Linux x86_64, glibc 2.39, 4 CPU, tanpa GPU (`environment.json`).
- numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, scikit-learn 1.10.0, joblib 1.6.0, threadpoolctl 3.8.0. `matches_requirements: true` (`environment.json`).
- Kumpulan *thread* native dipatok ke 1 (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) dan `PYTHONHASHSEED=0` (`run_all.sh`). Pencarian tetangga memakai 4 proses pada *batch* tetap 400 baris, sehingga hasilnya tidak bergantung pada jumlah proses (`research/phase0/README.md` "Determinism").
- Aplikasi repositori memakai CPython 3.12 karena *wheel* Torch. Fase 0 tidak memakai Torch dan belum diuji ulang di 3.12 (`research/phase0/README.md` "Environment").

## 5. Perintah dan durasi

```bash
cd research/phase0
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh                       # seluruh rantai; memakai cache/checkpoint bila ada
CLEAN=1 FORCE_DOWNLOAD=1 ./run_all.sh   # hitung ulang dari unduhan baru
cd results && sha256sum -c MANIFEST.sha256

# inventaris (dari akar repositori)
python3 docs/research/job-scam-novelty/v2/tools/build_inventory.py
python3 docs/research/job-scam-novelty/v2/tools/build_addendum.py --strict
```

| Bagian | Langkah | Durasi dari nol | Dari *checkpoint* | Sumber |
|---|---|---|---|---|
| R1 | 00–03b | sekitar 6 menit (5 mnt 43 dtk; 5 mnt 37 dtk) | - | `research/phase0/README.md` "Determinism" |
| R2 | 10–15 | sekitar 8 menit + 2 jam 15 menit (langkah 13, 3 proses; log 8.084 dtk) + 2,5 menit | - | `research/phase0/README.md` "Controlled linear experiment"; `replication_report.md` §1 |
| R3 | 20–29 | 2–2,5 jam | sekitar 2,5 menit | `research/phase0/README.md` "Reproduction of the v1 reviewer probes" |
| R5 | 30–33 | 30–45 menit | sekitar 30 detik | `research/phase0/README.md` "Exploratory: Naude" |
| R4 | 90–91 | sekitar 1 jam (sekitar 1,5 menit per partisi) | - | `replication_report.md` §1; `run_all.sh` |
| R6 | 40 | sekitar 4 menit | - | `research/phase0/README.md` "Simulation-based power" |
| Inventaris | build_inventory, build_addendum | beberapa detik | - | sintesis ini |

Total rantai sekitar 6 jam (`replication_report.md` §1). Perhatian: MANIFEST yang ditulis `run_all.sh` mencakup semua berkas `results/`. Menjalankan ulang `run_all.sh` sampai selesai akan menghasilkan MANIFEST baru yang juga mencakup `power_sim.*`; regenerasi ini termasuk RV4 (`keputusan-g0.md` §6).
