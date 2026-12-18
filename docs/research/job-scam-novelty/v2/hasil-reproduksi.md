# Hasil Reproduksi Fase 0 (R1–R5, dengan R4, R6 dan R6b)

Ringkasan ringkas untuk auditor. Rinciannya ada di [laporan-revisi-g0.md](laporan-revisi-g0.md) §2 dan §5–7; singkatan sumber mengikuti dokumen itu. Semua angka berasal dari `research/phase0/results/`. Tidak ada Transformer yang dijalankan, tidak ada anotasi manusia, tidak ada panggilan API LLM, dan tidak ada biaya. Dimutakhirkan pada 2026-12-18 setelah verifikasi adversarial independen ([laporan-revisi-g0.md](laporan-revisi-g0.md) §9.5; [keputusan-g0.md](keputusan-g0.md) §11): langkah R6b, MANIFEST 37 entri, dan sha256 inventaris serta adendum yang baru.

## 1. Apa yang direproduksi dan dengan standar apa

| Tugas | Yang direproduksi | Standar | Hasil | Sumber |
|---|---|---|---|---|
| **R1** pilot EMSCAD v1 | Semua nilai di `pilot/p1.json`, `p2.json`, `p3.json` v1 dan angka prosa pilot v1 (V1R `pilot.numbers`, `pilot.findings`, `pilot.method`) | Eksak (integer/string/float IEEE sama); toleransi 1e-4 untuk *float* JSON; prosa sama setelah pembulatan ke presisi v1; "konsisten" bila v1 memberi rentang | JSON: 415 nilai, 404 eksak, 11 dalam toleransi (maks. 9,03e-07), 0 *mismatch*. Prosa: 273 baris, 264 eksak, 6 konsisten, 3 *mismatch* (kesalahan prosa v1). *Seed* LinearSVC: perubahan skor maks. 3,56e-05, prediksi identik. | `pilot_reproduction.md` *Summary*, *Tolerance* |
| **R2** eksperimen linear terkendali | Bukan reproduksi v1; eksperimen baru dengan rencana tertulis (`controlled_experiment_plan.md`). Kondisi FULL dan *random split* M1 mereproduksi AP/F1 acak v1 bit demi bit. | 12 pemeriksaan kewarasan pra-spesifikasi (misalnya jumlah per kelas CONTROL sama dengan PURGED pada 1.190/1.190 kondisi); putaran kedua untuk langkah 10–12, 14 dan 133 unit model | Semua pemeriksaan lulus. Putaran kedua identik (`r2_rerun_check.json`). Kontras primer +0,0757 AP NB [+0,0547; +0,0967]. | `controlled_experiment.md` §1, §3; `research/phase0/README.md` "Controlled linear experiment" |
| **R3** *probe* penelaah v1 | 99 klaim yang dihitung penelaah v1 (V1R), dihitung ulang dengan *seed* tetap; definisi dipulihkan dari rekaman dan sisa skrip | Hitungan harus sama persis; nilai lain dalam setengah satuan digit terakhir, atau satu satuan untuk nilai dari model terlatih; toleransi khusus di `src/rp_claims.py` untuk klaim "sekitar" | 80 REPRODUCED, 9 SENSITIVE, 10 NOT-REPRODUCIBLE, 0 REPRODUCED-DIFFERENT. Pada desain serangan 3.1, FULL dan PURGED sama persis dengan keluaran per-*seed* penelaah di 10 *seed*. | `reviewer_probes.md` (baris status, *Tolerance*); `research/phase0/README.md` "Reproduction of the v1 reviewer probes" |
| **R4** replikasi independen | (a) Ulang ruang-bersih dari unduhan baru; (b) implementasi ulang R2 tanpa mengimpor `src/`; (c) pemetaan ulang Naude lewat rute lain | Identik byte demi byte; selisih per partisi ≤ 6 digit signifikan | (a) 27 berkas hasil identik; satu-satunya selisih adalah `platform.release` di `environment.json`. (b) FULL/PURGED cocok di 30 partisi (maks. 5e-7); delta_leak_R +0,0749 [+0,0539; +0,0959]. (c) 814 dari 817 baris setuju (99,6%). Dua *bug* langkah 29 diperbaiki: RP39 menjadi SENSITIVE, dan langkah 29 tidak lagi berhenti bila pengambilan jaringan gagal. | `replication_report.md` §1, §2, §4, §8 |
| **R5** tipe Naude (eksploratif) | Pemetaan label tipe rilis Naude ke 866 fraud EMSCAD, serta recall menurut tipe × eksposur | FULL dan PURGED dibandingkan dengan R2 per partisi | Pemetaan 862/866, 856 bertipe. FULL dan PURGED sama dengan R2 pada 30 partisi (selisih AP maks. 0). | `naude_types.md` §2, §5 |
| **R6** simulasi daya | Tidak melatih model. Skor M1 yang tersimpan dihitung ulang dan dicek terhadap rekaman R2. | Selisih maks. 0 pada 210 unit; dua putaran identik byte demi byte | Recall@FPR1% dan AP cocok (maks. selisih 0). Bootstrap klaster dalam partisi cocok dengan R2 §9 (SD 0,0182 lawan 0,0188). | `power_sim.md` §A1, §B; `research/phase0/README.md` "Simulation-based power" |
| **R6b** adendum daya bentuk tertutup | Tidak melatih model dan tidak membaca baris dataset; hanya membaca `power_sim.json` (pendekatan normal) | Deterministik; dua putaran identik byte demi byte | n fraud efektif, MDE80 H2.2 pada skala benar dan daya H1.1 di bawah SE gabungan (ringkasan: laporan §8). Simulasi RV3(e) belum dijalankan. | `power_addendum.md`; `research/phase0/README.md` "Closed-form power addendum after the independent verification (task R6b)" |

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
- **`r2_rerun_check.json`** dihasilkan oleh `src/16_r2_rerun_check.py`, yang tidak dijalankan `run_all.sh` (`replication_report.md` §7 butir 7). Pengecualian itu kini didokumentasikan di komentar `run_all.sh`: skrip itu butuh *snapshot* putaran pertama dan sekitar 3 jam lagi, sehingga `r2_rerun_check.json` adalah rekaman pemeriksaan 2026-12-18.
- **Angka tesis** di `artifacts/summary/` (BERT/ALBERT/RoBERTa) belum direproduksi oleh Fase 0 dan tidak dipakai (KEP §4 butir 5).
- **Label Naude.** Label tipe tidak bisa diverifikasi sebagai data yang persis dipakai artikel Naude: CSV baru ditambahkan ke repositori pada 2026-07-11 dan tidak ber-`job_id` (`naude_types.md` §8 butir 6).

## 3. Checksum

**Data masukan**

| Berkas | sha256 | Sumber |
|---|---|---|
| EMSCAD `fake_job_postings.csv` (Kaggle, 50.061.601 byte) | `59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60` | `research/phase0/README.md` "Data provenance" |
| Naude `emscad_types_anon_upsampled_1.csv` (commit `566f4c3d…aca4`) | `d63a0a3a821819943ce455249c7fe300a62ff39608468532dce59a0db3b8cf04` | `naude_types.md` §1 |

**Hasil Fase 0.** Semua berkas di `research/phase0/results/`, kecuali `MANIFEST.sha256` sendiri, tercantum di `MANIFEST.sha256`. Pemeriksaan `sha256sum -c` setelah verifikasi independen (2026-12-18, commit `055af3f`) memberi **37 entri, semuanya OK**. Sha256 MANIFEST sendiri: `b7ce4daf6a1933f324f9ff05083a63387dc5101371fc7adb7357edeae40173e1`.

Riwayat MANIFEST (`git show <commit>:research/phase0/results/MANIFEST.sha256`):
- 33 entri di `dbe8397` (`d21fd43e62d0cc26d0c08e983200ce087876626b09c7dd86a109038212d76600`). Catatan orkestrator "32/32" waktu itu salah hitung.
- 35 entri di `c9b9087` dan `e6a2666` (`3ed79e498d28eea652fed4e04e2e23e4180f408ac14438fa54323253c2426b84`), dengan tambahan `power_sim.*`. Versi berkas ini di `e6a2666` masih menyebut 33 entri, dan itu sudah usang saat itu.
- 37 entri kini, dengan tambahan `power_addendum.*` (langkah R6b).

Berkas kunci:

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
| `power_sim.json` | `4213ddfe2ac1f423d8256420bb053a7da17f4b82425cad09602afaa8059dcd8b` |
| `power_sim.md` | `21ba2f6e849cc4585f18da3aa4d352e01c7f9dd2e79104b093ce05ff306b3432` |
| `power_addendum.json` | `0855927bf21fe0679ab5997390760d10aaf2ea1544f2e820a00d633d46e30caa` |
| `power_addendum.md` | `7919fed20413c9d5032cb072a71e44e0178f596f308ac6d9fa5fe6a6390bd98a` |
| `src/40_power_sim.py` (skrip, bukan berkas hasil) | `eaea8637de898cb293bf38abdce04d117ad87556eef4bcc83b3e834049d2de76` |
| `src/41_power_addendum.py` (skrip, bukan berkas hasil) | `73e55ca99dc08106eca7ff1c96c5ce1d745ecb88709c8fb2e5a73399d317e31a` |

Nilai lama di versi `e6a2666` berkas ini sudah usang: `power_sim.json` `62a869f9…`, `power_sim.md` `01fa23c5…` dan `src/40_power_sim.py` `2d8e842d…` berasal dari versi sintesis sebelum label galat tipe I diperbaiki (`data/g0-agent-records/verify_meta-judge.json`; nilai skrip lama tercatat di `data/g0-agent-records/synth_construct-statistics.json`). Versi yang di-*commit* di `c9b9087` adalah nilai di tabel ini.

**Inventaris v2** (keadaan setelah commit `d0fa42b`; dibangun ulang di salinan terpisah pada 2026-12-18, identik byte demi byte; `build_addendum.py --strict` keluar dengan kode 0). Inventaris 301 karya; adendum 131 karya (117 di `e6a2666`, ditambah M01–M14) dan 1 ditolak (N28e = L234).

| Berkas | sha256 kini | Nilai di `e6a2666` (usang) |
|---|---|---|
| `inventaris-literatur-v2.csv` | `0f92fd5eae54c2c4539f5236d6ccba70de6b780450e79c54353bce4ec29e051c` | `0375a391…5baa` |
| `inventaris-literatur-v2.md` | `66e70ad040a593b5f8e2afda4e2bcd2e25cd5725cf769a0c640f238db2dfbfa3` | `a166b66b…f790` |
| `inventaris-literatur-v2-addendum.csv` | `c952a46d47856375f586a3219ee7581dfcef3ee87618ab1cc337f9e148d3ab08` | `297dd5bb…bbf3b` |
| `inventaris-literatur-v2-addendum.md` | `8aef7bc901d6141bbdcedf93bbe3e3a358e53b1a37e764e2591029931988e0db` | `fb9b1a5b…2d3d` |
| `tools/build_inventory.py` (menghitung entri pemeriksaan ulang bertanggal lebih akhir secara terpisah) | `3c6c7f8e2e61d9262bd04e3b776a2c5d862b09b2ac014e58c38726c835acc68c` | `21aaebc5…aba0a` |
| `tools/build_addendum.py` (menerima id X, P dan M) | `8bd1fa891cc03d450a634d6ae6cee89d137f3381045508d0df213acdbba16c0e` | `6b4e08c4…73cf3` |

Satu-satunya perubahan isi inventaris adalah sitasi L029 (*Production and Operations Management*, 36(1), 143-163), yang ditambahkan sebagai *override* pemeriksaan ulang bertanggal lebih akhir (laporan §4.3).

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
python src/41_power_addendum.py    # hanya langkah R6b; membaca results/power_sim.json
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
| R6b | 41 | di bawah satu menit | - | komentar langkah R6b di `run_all.sh` |
| Inventaris | build_inventory, build_addendum | beberapa detik | - | sintesis ini |

Total rantai sekitar 6 jam (`replication_report.md` §1). MANIFEST yang ditulis `run_all.sh` mencakup semua berkas `results/` kecuali dirinya sendiri. MANIFEST yang di-*commit* sudah mencakup `power_sim.*` dan `power_addendum.*` (37 entri), sehingga bagian MANIFEST dari RV4 selesai; keluaran L1/L2 belum ada (`keputusan-g0.md` §6 RV4).
