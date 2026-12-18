# Laporan Revisi Gerbang G0: Arah Penelitian Deteksi Lowongan Kerja Palsu (v2)

Tanggal: 18 Desember 2026. Cabang: `research/job-scam-novelty`. Dokumen ini merangkum Fase 0 (gerbang G0) dan menautkan setiap angka ke berkas sumbernya. Dokumen ini tidak mengubah berkas v1, aplikasi, atau berkas hasil Fase 0, dan tidak mengubah keputusan hakim. Dimutakhirkan pada tanggal yang sama setelah verifikasi adversarial independen pasca-keputusan (§9.5; KEP §11). Keputusan tetap REVISE dengan default NO-GO.

**Keputusan (dikutip persis dari [keputusan-g0.md](keputusan-g0.md)):** **Keputusan: REVISE (arah ini belum boleh masuk Fase 1).**

**Istilah.** Dokumen ini memakai *bukti tekstual yang dapat diamati manusia* (BTDM), *klaster kemiripan leksikal* (komponen terhubung dari pasangan dengan kosinus TF-IDF kata 1–2 gram ≥ ambang), dan *sensitivitas terhadap penghapusan near-duplicate*. Istilah v1 ("text-decidability", "kampanye", "memorisasi"/"hafalan templat") hanya dipakai saat mengutip atau menggambarkan v1. Tidak ada angka dalam dokumen ini yang dibaca sebagai bukti memorisasi atau hubungan kausal.

**Aturan angka.** Setiap angka berasal dari berkas di `research/phase0/results/` atau dari sumber primer yang dikutip, dengan rujukan berkas dan bagian/kunci. Angka panel yang tidak memenuhi syarat ini disebut sebagai tidak dipakai (§9). Notasi desimal memakai koma; kutipan bahasa Inggris dibiarkan apa adanya.

**Singkatan sumber.** Jalur relatif terhadap akar repositori.

| Singkatan | Berkas |
|---|---|
| KEP | `docs/research/job-scam-novelty/v2/keputusan-g0.md` |
| REV | `docs/research/job-scam-novelty/v2/revisi-konstruk-dan-statistik.md` |
| MPA | `docs/research/job-scam-novelty/v2/matriks-prior-art.md` (data: `.csv`) |
| INV | `docs/research/job-scam-novelty/v2/inventaris-literatur-v2.md` |
| ADD | `docs/research/job-scam-novelty/v2/inventaris-literatur-v2-addendum.md` |
| ADD3 | `docs/research/job-scam-novelty/v2/data/inventory-addendum-g0-part3.json` (P01–P24) |
| ADD4 | `docs/research/job-scam-novelty/v2/data/inventory-addendum-g0-part4.json` (M01–M14, rujukan metode statistik) |
| REC | `docs/research/job-scam-novelty/v2/data/g0-agent-records/` (mis. REC `read_naude.json`) |
| VER | `docs/research/job-scam-novelty/v2/data/g0-agent-records/verify_*.json` (verifikasi adversarial independen, §9.5) |
| V1R | `docs/research/job-scam-novelty/v2/data/v1-review-records.json` |
| R1 | `research/phase0/results/pilot_reproduction.md` |
| R2, R2-plan | `research/phase0/results/controlled_experiment.md`, `controlled_experiment_plan.md` |
| R3 | `research/phase0/results/reviewer_probes.md` (nomor RP) |
| R4 | `research/phase0/results/replication_report.md` |
| R5 | `research/phase0/results/naude_types.md` |
| PS | `research/phase0/results/power_sim.md` dan `power_sim.json` (R6) |
| PA | `research/phase0/results/power_addendum.md` dan `power_addendum.json` (R6b; adendum daya bentuk tertutup) |
| P0R | `research/phase0/README.md` |
| ENV, DP, MAN | `research/phase0/results/environment.json`, `data_provenance.json`, `MANIFEST.sha256` |
| V1-README, V1-01, V1-02, V1-03 | `docs/research/job-scam-novelty/README.md`, `01-tinjauan-literatur.md`, `02-evaluasi-kandidat-novelty.md`, `03-rancangan-penelitian.md` |

---

## 1. Ringkasan eksekutif

**Keputusan G0: REVISE, dengan pemicu NO-GO yang keras** (KEP, paragraf pembuka dan §6). Sebelum Fase 1, revisi terbatas tanpa anotasi, tanpa pelatihan Transformer dan tanpa biaya (kecuali pembelian artikel untuk RV1 atau RV8 yang disetujui pengguna) harus memenuhi kriteria keluar G0b. Bila tidak terpenuhi, putusannya otomatis NO-GO menurut aturan default KEP §6: kriteria khusus inti hanya dinilai untuk inti yang dipilih (RV7(b)), dan akibat yang lebih sempit di baris kriteria atau syarat G0b berlaku. Artinya, setiap kriteria khusus inti atau syarat G0b yang gagal untuk inti yang dipilih hanya mengakhiri inti itu; pengguna lalu boleh beralih ke inti lain satu kali untuk seluruh arah, secara tertulis, sebelum tanggal batas yang berlaku (RV7(d), atau tanggal batas baru setelah pilot gagal), bila inti lain itu belum berakhir, dan G0b diadakan (ulang) untuk inti itu. Setelah pilot gagal, peralihan hanya terjadi bila catatan pasca-pilot berbunyi beralih (tanggal batas baru dihitung dari saat pilot gagal); bila catatan berbunyi tidak beralih atau peralihan tidak tersedia, NO-GO berlaku saat pilot gagal. Prasyarat G0b: RV7(a), RV7(c) dengan tanggal batas pilot, dan catatan pasca-pilot (termasuk lama tanggal batas baru bila beralih). Arah ini NO-GO bila tidak ada inti yang tersisa, atau bila kriteria yang bukan milik satu inti gagal (RV2, RV3(a), RV4, RV7(a) bila jawabannya "ya", RV7(b) dan RV7(d)). L1/L2, baris C1/C3 dari RV3 dan RV6 bukan syarat G0b (KEP §6). Bila tujuan tesis atau publikasi menuntut kebaruan metodologis, putusan G0b adalah NO-GO (KEP §6, RV7). Bila G0b belum diadakan pada tanggal batas yang berlaku (RV7(d) yang ditetapkan pengguna, atau tanggal batas baru setelah pilot gagal), NO-GO juga berlaku (KEP §2, §6). Ringkasan ini tidak mengubah aturan; bila berbeda, KEP §6 yang berlaku.

Verifikasi adversarial independen pasca-keputusan mempertahankan REVISE. Kriteria keluar diperketat, dan sejumlah angka serta rumusan diperbaiki (§9.5; KEP §11).

Temuan utama:

1. **Premis empiris C1 terverifikasi dan tereproduksi, tetapi C1 bukan kebaruan.**
   - Kontras primer (CONTROL-R − PURGED pada ambang 0,8, TF-IDF kata 1–2 gram + LinearSVC) adalah +0,0757 AP, NB 95% [+0,0547; +0,0967], positif di 30 dari 30 partisi. Recall pada FPR 1% +0,1095 [+0,0757; +0,1434] (R2 §1).
   - Implementasi independen memberi +0,0749 [+0,0539; +0,0959] (R4 §2).
   - **Sekitar separuh kontras itu adalah ketergantungan generik pada data latih yang mirip TEST:** +0,034 AP. Komponen spesifik near-duplicate +0,041 [+0,013; +0,069] (R4 §3). Dengan SE gabungan, IK komponen spesifik memuat 0: [−0,021; +0,103] (PS §B, tabel dekomposisi).
   - Desain C1 (test tetap, dua lengan latih berukuran dan berkomposisi kelas sama) sudah terbit dengan telaah sejawat untuk spam SMS (P01; KEP H1). Efek pada EMSCAD sudah dilaporkan karya lain (KEP §3; MPA §(c) C1).
2. **C2 adalah kandidat inti yang direkomendasikan hakim, dan bersyarat.** C4 adalah inti alternatif bila pengguna memilihnya (RV7(b), jalur RV8; KEP §3). C2 adalah koding manusia ganda, independen dan buta atas BTDM pada fraud EMSCAD, dengan kategori "tidak ada bukti tekstual" dan koding posting sah untuk spesifisitas (H2.2).
   - Metode koding kehadiran bukti/isyarat sudah terbit (P06, P13). Konstruknya analog: abuse implisit di P06 masih dapat disimpulkan dari teks, dan P13 mengode prinsip persuasi.
   - Pada lowongan sudah ada tipologi fraud EMSCAD oleh manusia (Naude), *red flag* pada pesan rekruter BBB (SCAMBENCH), dan penjelasan manusia pada lowongan Vietnam (ViReCAX). Semuanya memotong C2 sebagian (§3).
   - Pesan kualitatifnya sudah dinyatakan: label EMSCAD ditetapkan dari "client's suspicious activity on the system, false contact or company information, candidate complaints" (Vidros dkk. 2017; REC `hunt_human-evidence.json`), dan kartu model grey N29 menyebut label "encodes provenance, not text" (MPA §(c) C2). Nilai tambah C2 terbatas pada kuantifikasi dengan kesepakatan manusia-manusia dan pada spesifisitas (KEP §2 G2).
   - Premis C2 baru didukung proksi regex yang tereproduksi (R3: RP72, RP74, RP77) dan proksi LLM dari paket replikasi Sun (X02; REC `residual_B.json`: 0 *flag* pada 15 dari 556 posting fraud), dan belum diuji dengan label manusia. Proksi LLM itu dikutip, tidak dijalankan ulang: R3 tidak memuatnya, dan sintesis ini tidak memanggil LLM (§11). G3 lulus untuk C2 hanya pada tingkat proksi (KEP §2 G3).
   - Kesepakatan anotator untuk konstruk ini belum ada buktinya. G4 tetap sebagian sampai pilot κ, dan G0b tidak dapat menyatakannya lulus (KEP §2 G4, §6).
   - **H2.2 dengan 300 teks sah kurang daya.** MDE80 pada skala benar 0,129–0,141 pada κ 0,45 (α Holm 0,025), di atas SESOI 0,10 (PA). Pengguna harus memilih (RV7(e)), sebelum G0b, sekitar 1.000 teks sah, dengan anotasi utama sekitar 101–228 jam lawan 68–135 jam, atau H2.2 deskriptif, yang memperkecil signifikansi C2 (KEP RV3(e); §8). Kedua jalur memperberat C2.
3. **C3 (interaksi bukti × near-duplicate × recall) NO-GO.** Recall item terekspos sudah di plafon 0,991 (PS §A3). MDE80 interaksi 0,179–0,197 bahkan dengan label sempurna (KEP §3; PS §E). **C4 ditunda**; bila pengguna memilihnya sebagai inti, berlaku jalur RV8 (penilaian G1–G6 untuk C4, dengan L085 dan L094 wajib terbaca pada teks penuh, dan perbaikan H4.1). **C5 NO-GO sebagai uji konfirmatori** (KEP §3).
4. **Integritas lulus** (KEP §2 G6).
   - R1: 415 nilai JSON pilot v1, 404 eksak, 11 dalam toleransi, 0 *mismatch* (R1 *Summary*).
   - R3: 99 klaim penelaah v1, 80 REPRODUCED, 9 SENSITIVE, 10 NOT-REPRODUCIBLE (R3, baris status).
   - R4: ulang ruang-bersih identik byte demi byte untuk 27 berkas (R4 §1).
   - MAN: 37 entri, semuanya OK (§2.2).
5. **Empat kesalahan v1 terkonfirmasi di rekaman:** pasangan 5451/2741, F1/PR-AUC unigram, delta Xiao, dan rumusan SCAMBENCH (§5.1; [daftar-perubahan.md](daftar-perubahan.md) bagian A).
6. **Batas cakupan.** Garuda, SINTA dan Google Scholar tidak terjangkau. ScienceDirect mengembalikan 403 untuk badan jurnal Jobu. Wang dkk. POM hanya terbaca abstraknya. Tidak menemukan karya terdahulu bukan bukti bahwa karya itu tidak ada (KEP §10).

---

## 2. Pemulihan progres dan integritas

### 2.1 Kronologi

Butir bertanda (O) adalah catatan orkestrator yang diteruskan ke tugas sintesis ini. Butir bertanda (V) diperiksa ulang pada 2026-12-18 dengan perintah baca saja (`git log`, `git rev-parse`, `git diff`, `sha256sum -c`).

| Langkah | Fakta | Tanda |
|---|---|---|
| v1 | Commit `22e6c82`: README, 01–04, lampiran A, `pilot/`. | V |
| Alur kerja Fase 0 pertama | Ke-16 agen gagal karena batas pemakaian. | O |
| Putaran lanjutan | 13 agen selesai: 7 pembacaan sumber primer, 4 perburuan *prior art* adversarial, audit inventaris, dan *harness* R1 + reproduksi pilot. R2, R3 dan R4 gagal karena batas pemakaian dan tidak meninggalkan berkas parsial (tidak ada `src/10_*` atau `src/20_*`). Hasil agen yang selesai diekstrak dari jurnal alur kerja. | O |
| *Checkpoint* 1 | Commit `4593353` (pembacaan *prior art*, inventaris v2, reproduksi pilot). | V |
| Sesi lanjutan | Perburuan *prior art* residual dan matriks *prior art* (107 karya): commit `ad21fd0`. R2/R3/R5/R4: commit `dbe8397`. Keduanya sudah di-*push*. | V |
| Status cabang (saat sintesis) | `HEAD` lokal = `origin/research/job-scam-novelty` = `dbe8397…f056`. | V |
| Artefak G0 yang belum di-*commit* (saat sintesis) | KEP, REV, `power_sim.{json,md}`, `src/40_power_sim.py`, adendum bagian 1–3 dan keluarannya, `tools/build_addendum.py`; perubahan pada `matriks-prior-art.csv`, `research/phase0/README.md` dan `run_all.sh` (`git status`). Orkestrator yang meng-*commit* (KEP §7 butir 1). | V |
| *Commit* G0 | `c9b9087`: `power_sim.{json,md}`, `src/40_power_sim.py` dengan label galat tipe I yang sudah diperbaiki, MAN 35 entri. `e6a2666`: KEP, REV, laporan ini, adendum bagian 1–3 dan keluarannya, `tools/build_addendum.py`, rekaman `panel_*` dan `synth_*`. | V |
| Verifikasi adversarial independen (§9.5) | `83ec170`: enam rekaman VER. `d0fa42b`: koreksi adendum bagian 1–3, adendum bagian 4 baru (M01–M14), *override* L029, koreksi matriks, kedua skrip pembangun. `055af3f`: PA (`src/41_power_addendum.py`, langkah R6b) dan MAN 37 entri. | V |

### 2.2 Pemeriksaan integritas sebelum hasil dipakai ulang

- **Dataset.** CSV EMSCAD (Kaggle) dikunci dengan sha256 `59253295…5e62bf60`, 50.061.601 byte, 17.880 × 18, 866 fraud. Nilai ini diperiksa setiap kali skrip memuat data (P0R "Data provenance").
  - Sembilan salinan dari tiga host cocok; satu salinan GitHub hanya berbeda akhir baris, dengan sel yang identik setelah *parsing*.
  - MD5 arsip zip Kaggle cocok (`720b8717…8031`; P0R "Data provenance"; DP).
  - **Belum diverifikasi terhadap berkas asli University of the Aegean.** Sertifikat HTTPS host tidak cocok, dan Wayback Machine tidak terjangkau (P0R "Data provenance"; R4 §7 butir 6).
- **MANIFEST.**
  - Catatan orkestrator: "32/32 berkas terverifikasi" (O). Angka itu salah hitung, dan orkestrator mengakuinya (O): MAN pada saat itu berisi **33** entri (MAN di commit `dbe8397`, 33 baris; V).
  - Riwayat MAN (V, `git show <commit>:research/phase0/results/MANIFEST.sha256`):
    - 33 entri di `dbe8397` (sha256 berkas MAN `d21fd43e…6600`);
    - 35 entri di `c9b9087` dan `e6a2666` (`3ed79e49…6b84`), dengan tambahan `power_sim.json` dan `power_sim.md`;
    - **37 entri kini**, di `055af3f` (`b7ce4daf…73e1`), dengan tambahan `power_addendum.json` dan `power_addendum.md`.
  - Pemeriksaan ulang setelah verifikasi independen (V): `sha256sum -c` 37/37 OK. `results/` memuat 38 berkas: 37 entri dan `MANIFEST.sha256` sendiri.
  - Versi laporan ini di `e6a2666` masih menulis "33 entri" dan "`power_sim.*` tidak tercantum". Catatan itu sudah usang saat itu, karena `c9b9087` sudah menambah `power_sim.*`.
- **Urutan rencana R2.** Waktu berkas `controlled_experiment_plan.md` (07:00:33 UTC) mendahului unit model R2 pertama (07:14:07 UTC) (O; R4 §5 menyebut waktu rencana 2026-12-18 07:00). Ini hanya menunjukkan bahwa rencana mendahului putaran R2 sendiri. **Rencana itu tidak buta** (§6.5).
- **R4 ulang ruang-bersih.** 27 berkas hasil identik byte demi byte. Satu-satunya selisih adalah *kernel build string* di `environment.json` (`6.18.44-fc-v2771` lawan `-v2836`). Implementasi independen cocok dengan FULL/PURGED pada 30 partisi, dengan selisih maksimum 5e-7 (R4 §1–2).
- **Data pihak ketiga per baris tidak masuk `results/`.** Pemetaan Naude per baris dan baris Mafindo tetap di `data/` dan `artifacts/` yang di-*ignore* git (P0R "Exploratory: Naude"; R5 §8 butir 6) (O, sesuai dokumentasi).
- **v1 dan aplikasi tidak berubah.** `git diff 22e6c82` atas berkas v1, `app.py`, `src/`, `tests/` dan *notebook* kosong (V).
- **Lingkungan.** CPython 3.13.18; numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, scikit-learn 1.10.0; 4 CPU; tanpa GPU (ENV).
  - Panduan repositori menetapkan CPython 3.12 untuk aplikasi karena *wheel* Torch. Fase 0 tidak memakai Torch dan belum dijalankan ulang di 3.12 (P0R "Environment").
- **Catatan integritas** (KEP §2 G6):
  - *Ditutup:* MAN mencakup `power_sim.*` (`c9b9087`) dan `power_addendum.*` (`055af3f`).
  - *Ditutup:* label galat tipe I diperbaiki di `40_power_sim.py` dan PS (`c9b9087`; kunci `E.type1_error_alpha05_main_grid` dua sisi dan `E.upper_tail_rate_alpha05_main_grid` satu sisi). REV §3.3 kini mengutip kedua kunci itu.
  - *Ditutup:* pengecualian `16_r2_rerun_check.py` dari `run_all.sh` didokumentasikan di komentar skrip itu.
  - *Masih terbuka:* RP49 bergantung pada layanan daring, dan `r2_rerun_check.json` tetap tidak diregenerasi oleh `run_all.sh` (R4 §7 butir 5 dan 7).

---

## 3. Verifikasi kebaruan dari sumber primer

### 3.1 Karya kunci yang dibaca (rekaman `read_*.json`)

Putusan per klaim adalah kolom `preemption` di tiap rekaman REC. "partially" berarti *partially_preempts*. Tidak ada rekaman yang memberi putusan *preempts* (MPA "Ringkasan status per klaim").

| Karya | Tingkat akses (yang benar-benar dibaca) | Data, tugas, metode | Anotasi | Dedup dan split | Hasil kunci | C1 / C2 / C3 / C4 / C5 |
|---|---|---|---|---|---|---|
| Naude, Adebayo & Nanda 2023, *AI & Society* (doi:10.1007/s00146-022-01469-0) | `full_text` (CC BY) dan kode | EMSCAD; klasifikasi 4 kelas tipe (sah, pencurian identitas, pencurian identitas korporat, MLM) pada subset 1.496 baris; bukan deteksi fraud biner. | Seluruh 866 fraud dianotasi manual menurut kriteria tekstual. Jumlah anotator dan kesepakatan tidak dilaporkan; tidak ada kelas "tidak ada"/"tak dapat ditipe". | Tidak ada dedup. *Upsampling* dengan pengembalian sebelum split 80/20. | F1 berbobot TF-IDF+SVM 0,868, BERT 0,780, RoBERTa 0,806, XLNet 0,839, terbaik 0,883. Label dirilis 2026-07-11 tanpa lisensi. | no / partially / no / no / no |
| Jobu dkk. 2026, *Array* 101191, dan pracetak SSRN | `abstract_only` (ScienceDirect 403) | EMSCAD plus DIFrauD (validasi lintas-dataset); *pipeline* dua tahap. | Hanya "manual review of every false negative"; tanpa jumlah peninjau, kriteria, atau kesepakatan. | "a corrected, deduplicated evaluation split"; definisi duplikat tidak terbaca. | Fraud-F1 0,906, macro-F1 0,951, rata-rata 3 *seed* 0,899 ± 0,007. | cannot_tell / cannot_tell / no / no / no |
| ViReCAX, Nguyen dkk. 2026, *Neural Computing and Applications* | `code_or_data_archive_only` (abstrak, README, kode, sampel) | 12.054 lowongan Vietnam; 3 kelas CLEAN/WARNING/SEEDING, 4 aspek, penjelasan teks. | Anotasi manual; kesepakatan 0,6 dan 0,59 (klasifikasi), BLEU-2 0,74 dan BERTScore 0,73 (penjelasan). | Split siap pakai; tidak ada langkah dedup dalam kode publik. | Tabel utama makalah tidak terakses. | no / partially / no / no / no |
| SCAMBENCH, Li, Huang & Park 2026, Findings EMNLP | `full_text` | 1.836 pesan scam BBB Scam Tracker (566 lowongan) dan 1.834 non-scam; hanya LLM *zero-shot*, tanpa split latih/uji. | Sembilan *red flag*; anotator utama adalah LLM. Kesepakatan manusia-manusia hanya pada 6 butir koding ganda: 0,72 / 0,68 / 0,77. | Dedup eksak, lalu kosinus 0,8 dan 0,92, sebagai kurasi. | Tidak ada eksperimen EMSCAD. | no / partially / no / no / no (sel C3 di MPA: partially, lewat aturan konflik dengan rekaman perburuan) |
| Wang, Xu, Siau & Zhang 2026, *POM* | `abstract_only` | Prediksi fraud rekrutmen pada "two testbeds" yang tidak disebutkan; fitur IDT lewat ChatGPT. | Tidak ada di abstrak. | Tidak ada di abstrak. | Hanya kualitatif. | cannot_tell ×4 / no |
| Q. Sun dkk. 2026, *J. Criminal Justice* | `abstract_only` (MPA: paket replikasi X02 memberi C2 partially) | EMSCAD; skor risiko ChatGPT-4o dipakai sebagai fitur; *Monte Carlo cross-validation*. | Tidak ada di abstrak. | Split acak berulang; dedup tidak disebut. | Hanya kualitatif. | cannot_tell ×4 / no |
| Xiao dkk. 2026, arsip Zenodo (naskah tidak ditemukan) | `code_or_data_archive_only` | EMSCAD (17.880) + PRD Mandarin (6.062); klaster *single-linkage* kosinus ≥ 0,90. | Tidak ada anotasi bukti. | Perbandingan acak lawan klaster hanya untuk LR, SVM, NB dan RF (*seed* 42, test set berbeda); lengan test tetap dimulai dari latih yang sudah 0,90-*disjoint*. | SVM fraud-F1 93,10 lawan 80,80; penulis sendiri menyatakan selisih ini bukan efek kebocoran bersih. | partially / no / no / no / no |

Sumber: REC `read_naude.json`, `read_jobu.json`, `read_virecax.json`, `read_scambench.json`, `read_wang.json`, `read_sun.json`, `read_xiao.json` (kunci `access_level`, `dataset_and_task`, `annotation_process`, `deduplication_and_split`, `key_results`, `preemption`).

Catatan per klaim dari rekaman yang sama:

- **Naude** sudah memuat anotasi manusia berbasis kriteria tekstual atas seluruh fraud EMSCAD. Rumusan "anotasi manusia pertama atas konten fraud EMSCAD" karena itu salah. Naude tidak punya anotasi ganda, kesepakatan, pembutaan, kategori "tidak ada bukti", maupun koding posting sah (`read_naude.json` `preemption` C2).
- **Xiao** sudah punya gagasan "test tetap, paparan near-duplicate sisi latih divariasikan", sehingga C1 wajib mengutipnya. Xiao tidak punya kontrol seukuran, tidak memisahkan duplikat eksak dari near-duplicate, dan korpusnya gabungan dengan *confound* sumber label (`read_xiao.json` `preemption` C1). Pada `max_len` 128, 93,66% iklan terpotong (`read_xiao.json` `key_results`).
- **Jobu** tidak dapat diputuskan tanpa badan jurnal. Bila badan jurnal memuat delta asli lawan dedup, porsi dedup-eksak C1 ikut terpotong (MPA §(d) baris 1).

### 3.2 Karya lain yang mengancam kebaruan

Karya berikut ditemukan oleh perburuan *prior art* dan panel G0. Tingkat bacanya sesuai ADD3. Hakim sendiri hanya memverifikasi P01 (abstrak OpenAlex) dan P06 (PDF) (KEP H1–H2, §10). Verifikasi ulang independen 2026-12-18 memeriksa P01–P24, N33 dan N34 (VER `verify_new-prior-art.json`; §9.5). Koreksinya sudah dimasukkan ke tabel ini.

| Karya (ADD3/MPA) | Tingkat baca | Yang dipotong |
|---|---|---|
| P01 Li 2026, ISPDS (spam SMS) | `abstract_only`, diverifikasi hakim | Inti desain C1: satu test set tetap 2.064 pesan, dua lengan latih dengan ukuran dan jumlah per kelas identik, 5.159 pesan terdedup, koreksi untuk 18 perbandingan. Efek primer nol setelah koreksi (ADD3 P01; KEP H1). Nol itu berlaku "with selected regularization"; abstraknya juga melaporkan keunggulan positif pada regularisasi lebih kuat (VER `verify_new-prior-art.json` P01; KEP §3 pivot B). Teks penuh belum dibaca, jadi belum diketahui apakah P01 juga membuang near-duplicate dari item uji (KEP §4 butir 1). |
| P05 Mayilvahanan dkk. 2024, ICLR | `abstract_only` | Kontrol yang dipadankan kemiripan (*similarity-matched pruning*), yaitu bentuk revisi C1 dengan NEXT-NEAREST atau L1/L2 (ADD3 P05). |
| P04 Kambhatla dkk. 2023, Findings ACL | `partial_full_text` | Pengamatan bahwa *lookup* 1-NN hampir menyamai pengklasifikasi sudah terbit sebagai fenomena umum (ADD3 P04). P16 (Opitz 2023) tidak mendukung: kutipan "competitive with BERT" merujuk ke BowTrain, dan 1-NN (BowDist-1) rata-rata 0,765 lawan BERT 0,881 (Tabel 1; ADD3 P16; VER `verify_new-prior-art.json` P16). |
| P06 Caselli dkk. 2020, LREC | `partial_full_text`, diverifikasi hakim | Metode koding kehadiran bukti permukaan (eksplisit/implisit) oleh beberapa anotator, pada bahasa abusif. Konstruknya analog, bukan identik: abuse implisit masih dapat disimpulkan dari teks (VER `verify_new-prior-art.json` P06). AbuseEval v1.0 adalah lapisan anotasi baru atas OLID/OffensEval, bentuk yang sama dengan C2, sehingga P06 juga menjadi preseden venue (KEP §9). Kappa 0,61 berasal dari anotator yang juga penulis, putaran pertama. Tabel 7 adalah klasifikasi tiga kelas, bukan kinerja detektor menurut kelas bukti (KEP §4 butir 2). |
| P08 Wiegand dkk. 2019, NAACL | `partial_full_text` | Struktur C3 pada tingkat dataset (abuse implisit/eksplisit dan bias data) (ADD3 P08). |
| P10 Ott dkk. 2011, ACL | `partial_full_text` | Juri manusia mendekati tebakan (Fleiss kappa antarjuri 0,11), sementara pengklasifikasi hampir 90% akurat. Ketiadaan BTDM tidak berarti tidak ada sinyal yang dapat dipakai mesin (ADD3 P10). |
| P13 Bustio-Martínez dkk. 2026, *Data in Brief* (SpaPhish) | `abstract_only` | Anotasi *triple-blind* kehadiran lima dimensi persuasi pada surel phishing **dan** surel sah (ADD3 P13). Yang dikode adalah prinsip persuasi, bukan bukti penipuan, dan tidak ada kategori "tidak ada bukti" yang eksplisit (VER `verify_new-prior-art.json` P13). Makalahnya merilis korpus baru, jadi hanya analogi lemah untuk bentuk kontribusi C2 (KEP §9). |
| P22 bangla-sms-fraud-reeval (GitHub) | `code_or_data_archive_only` | *Cluster bootstrap* atas grup near-duplicate untuk IK selisih model (ADD3 P22). |
| N33, N34 (grey) | sesuai MPA | N33: desain lengkap (test tetap, *purged training*, kontrol acak seukuran pada data latih). N34 hanya sebagian: kontrol seukuran dan sekomposisi kelasnya diterapkan pada test set (VER `verify_new-prior-art.json` N34; KEP §3). |
| L084 (telaah sejawat), L209, L253, N39 | sesuai MPA | Efek near-duplicate pada EMSCAD sudah dilaporkan (KEP §3; MPA §(c) C1). N39 tidak dapat diverifikasi ulang, karena github.com mengembalikan HTTP 403 (VER `verify_eponyms-sample.json`); NO-GO C1 tidak bergantung padanya (§9.5). |
| L165, L232 | sesuai MPA | Sebagian struktur C3 (KEP §2 G1; MPA §(c) C3). |
| L094 RFC-Bench, ACL 2026 | abstrak (OpenAlex, diverifikasi peninjau adversarial 2026-12-18) | Preseden desain C4 terdekat dengan telaah sejawat: pasangan masukan asli–terperturbasi pada ranah keuangan (MPA §(c) C4; KEP §3). |

### 3.3 Status per klaim

| Klaim | MPA (sebelum panel) | Setelah panel dan hakim (KEP §2–3) |
|---|---|---|
| C1 | Tidak ada *pre-emption* penuh; 14 karya memotong sebagian; bukti ketiadaan lemah. | NO-GO sebagai kontribusi orisinal (P01, P05, N33, N34, L084, L209, L253; N39 tidak diverifikasi ulang, §3.2). Dipertahankan sebagai replikasi non-baru. |
| C2 | 10 karya memotong sebagian; bukti ketiadaan lemah. | Kandidat inti yang direkomendasikan hakim, bersyarat; C4 adalah inti alternatif atas pilihan pengguna (RV7(b), RV8). Kebaruannya hanya pada objek (lowongan/EMSCAD). Premisnya baru didukung proksi (G3 dengan kualifikasi). |
| C3 | 4 karya, satu sumbu masing-masing; "hidup". | NO-GO: struktur sudah ada (P08; L165; sebagian P06), dan interaksinya degeneratif di plafon: praktis sama dengan H3.1 (KEP §3). |
| C4 | 5 karya di luar lowongan; transfer domain. | Ditunda. Jalur RV8 bila pengguna memilih C4; G2–G4 untuk C4 belum dinilai. Preseden terdekat dengan telaah sejawat: L094. |
| C5 | 4 karya; irisan sempit. | NO-GO sebagai uji konfirmatori. |

**Penimbangan.** Kesimpulan MPA bahwa "tidak ada klaim yang ter-*pre-empt* penuh" hanya benar bila klaim dibatasi ke EMSCAD. Pada tingkat metode, P01 memotong desain C1 (KEP §5.1 F5). Status "hidup" untuk C3 di MPA tidak dipertahankan: penolakannya bersandar pada plafon empiris (PS §A3) dan pada P08, bukan pada ketiadaan karya yang persis sama.

### 3.4 Batas cakupan dan karya yang belum terbaca

- **Tidak terjangkau.**
  - Garuda, SINTA dan Google Scholar.
  - ScienceDirect: 403 untuk badan jurnal Jobu.
  - SAGE: 403 untuk Lee & Cho 2025.
  - Wang dkk. POM: hanya abstrak; naskah diterima terhalang *bot-wall*.
  - Teks penuh IEEE/ACM, termasuk P01.
  - Semantic Scholar terkena batas laju (KEP §10; MPA §(d)).
- **Belum dibaca.** Empat teks penentu untuk C2/C1: badan jurnal Jobu, Lee & Cho, Wang POM, dan artikel Sun. Juga teks penuh P01, naskah Xiao (dicari lewat judul dan ORCID 0000-0003-2149-8269), dan repositori N67 (MPA §(d) baris 1–6; KEP §6 RV1).
- **Jangan dikutip:** L063 (skripsi Rahmi) dan L258 (repositori SumanTannu), keduanya `not_found` di INV §3; N19 `not_found` di ADD "Jangan dikutip".
- **Kesimpulan.** Tidak menemukan karya terdahulu bukan bukti ketiadaannya. Setiap rumusan "pertama" dilarang sampai RV1 selesai (KEP §6 RV2).

---

## 4. Audit inventaris

### 4.1 Selisih 286 lawan 284 (INV §1)

- **286** adalah jumlah *rekaman verifikasi* berstatus `confirmed` (307 rekaman: 286 / 17 / 4). Angka ini dikutip V1-README "Cara Investigasi Dijalankan" butir 6.
- **284** adalah jumlah *baris lampiran* berstatus `confirmed`. Dua baris lampiran tidak punya pasangan.
- Selisihnya: 286 = 284 + 1 rekaman ganda + 1 rekaman yatim.
  - Rekaman ganda: Khoiri dkk., L043. Kunci judul v1 membuang "ï" pada "Naïve".
  - Rekaman yatim: repositori leocarpio16, L226. Judulnya dipersingkat oleh agen verifikasi.
- Kedua angka v1 bukan jumlah *karya*. Dihitung per karya unik, verifikasi v1 adalah 280 confirmed, 17 corrected, 4 not_found dari 301 karya.

### 4.2 Karya unik dan distribusi (INV "Ringkasan jumlah")

- Rekaman mentah v1: 587 (349 + 238); baris Lampiran A: 307; rekaman verifikasi: 307 (306 kunci unik).
- **Karya unik setelah deduplikasi v2: 301.** Lima karya menyatukan lebih dari satu baris v1, sehingga 6 baris terserap. `inventory-overrides.json` memuat 25 `merge_groups` manual, masing-masing dengan alasan (INV §2).
- Status v2: confirmed 282, corrected 17, not_found 2. Status v1 pada karya yang sama: 280 / 17 / 4.
- Kedalaman baca, seperti yang diklaim agen penelusur v1: full_text 10, partial 44, abstract_only 211, metadata_only 31, snippet_only 5.
- Telaah sejawat: yes 201, no 83, unclear 17.

### 4.3 Pemeriksaan ulang dan sampel (INV §3)

- Sembilan karya diperiksa ulang. L232 dan L253 berubah dari `not_found` ke `confirmed`. L063 dan L258 tetap `not_found` dan tidak boleh dikutip.
- **Sampel acak** 30 dari 280 karya `confirmed`, diurutkan menurut `sha256("20261217|<pengenal>")`: 0 galat substantif, 1 selisih kecil (L029, kini dilengkapi; lihat di bawah). Batas atas satu sisi 95% laju galat substantif sekitar 9,5%. Sampel ini tidak membuktikan bahwa seluruh entri bebas galat.
- Pemeriksaan otomatis 257 karya ber-DOI/arXiv terhadap OpenAlex dan API arXiv: tidak ada judul atau penulis pertama yang tidak cocok. Ada 18 selisih tahun yang dijelaskan.
- `tools/build_inventory.py`, dijalankan di salinan terpisah pada 2026-12-18, menghasilkan CSV dan MD yang identik byte demi byte dengan berkas repositori saat sintesis (sha256 CSV `0375a391…5baa`, MD `a166b66b…f790`; skrip `21aaebc5…aba0a`).
- **Setelah verifikasi independen** (commit `d0fa42b`). Satu-satunya perubahan isi adalah sitasi L029, yang dilengkapi menjadi *Production and Operations Management*, 36(1), 143-163. Perubahan itu dicatat sebagai *override* pemeriksaan ulang bertanggal lebih akhir (`data/inventory-overrides.json`; INV §3). `build_inventory.py` kini menghitung entri pemeriksaan ulang bertanggal lebih akhir secara terpisah. Jumlah karya tetap 301.
  - sha256 kini: CSV `0f92fd5e…051c`, MD `66e70ad0…fbfa3`, skrip `3c6c7f8e…c68c`.
  - Pembangunan ulang di salinan terpisah (pemeriksaan pembaruan laporan ini) menghasilkan CSV dan MD yang identik byte demi byte dengan berkas repositori.

### 4.4 Adendum G0 (ADD) dan perbaikan skrip

- **Total adendum** (ADD "Cakupan", "Ringkasan"; dihitung ulang dari CSV adendum):
  - 68 baris N matriks (N01–N68), dipecah menjadi 92 karya.
  - 40 karya di luar matriks: P01–P24 dari panel *prior-art killer*, X01 (tesis BRAC prekursor Jobu), X02 (paket replikasi Sun), dan M01–M14 (rujukan metode statistik menurut eponim, ADD4; ditambahkan setelah verifikasi independen).
  - **131 karya masuk; 1 ditolak sebagai duplikat** (N28e = L234). Di commit `e6a2666` jumlahnya 117, tanpa M01–M14.
- **Status × kedalaman baca** (kini).
  - confirmed 108: full 3, partial 41, abstrak 26, metadata 26, arsip kode/data 12.
  - corrected 22: 1, 2, 17, 1, 1.
  - not_found 1: N19, partial.
  - Total per kedalaman: full 4, partial 44, abstrak 43, metadata 27, arsip kode/data 13.
  - Di `e6a2666`: confirmed 98 (3, 41, 29, 12, 13), corrected 18 (1, 2, 14, 1, 0), total metadata 13. Selisihnya: P09, P13, P22 dan P24 pindah dari confirmed ke corrected, dan M01–M14 masuk sebagai confirmed dengan kedalaman metadata saja.
- **Jenis sumber dan telaah sejawat** (kini). Jurnal 39, konferensi 32, *workshop* 4, pracetak 16, tesis 3, kartu dataset/model 18, repositori kode 18, lainnya 1. Telaah sejawat: yes 58, no 54, unclear 19. Di `e6a2666`: jurnal 26, konferensi 31, telaah sejawat yes 44.
- **Peringatan, bukan penolakan:** judul ternormalisasi N28f sama dengan L232, dan N63 sama dengan L202 (ADD "Duplikat yang ditolak"). Keduanya perlu diperiksa manual.
- **Perbaikan skrip (pembaruan atas KEP §5.2 R-b).**
  - Versi awal KEP mencatat bahwa ADD3 belum dapat dibangun karena `build_addendum.py` hanya menerima id N/X. Pada sintesis ini, menjalankan skrip atas bagian 1–3 memang gagal: 48 galat, dua per karya P01–P24 ("matrix_id=None bukan id N" dan "matrix_id None tidak ada di matriks").
  - Perbaikannya minimal: fungsi `is_extra` kini menerima pola `[XP]\d{2,}`. Teks "Tujuan" dan "Cakupan" di keluaran menjelaskan id P, dan pesan galat menyebut "X/P".
  - sha256 skrip berubah dari `e724c694…e14f2` menjadi `6b4e08c4…73cf3`. Salinan cadangan versi lama disimpan di *scratchpad* sesi.
  - Hasilnya, skrip dijalankan dua kali (tanpa opsi dan dengan `--strict`), keduanya keluar dengan kode 0. Keluaran identik: CSV `297dd5bb…bbf3b`, MD `fb9b1a5b…2d3d`. Nilai ini berlaku untuk 117 karya di `e6a2666` dan kini usang.
  - **Setelah verifikasi independen** (commit `d0fa42b`): `is_extra` juga menerima id M (pola `[XPM]\d{2,}`), dan pesan galat menyebut "X/P/M". sha256 skrip kini `8bd1fa89…6c0e`. Keluaran kini (131 karya): CSV `c952a46d…ab08`, MD `8aef7bc9…e0db`. Pembangunan ulang dengan `--strict` di salinan terpisah (pemeriksaan pembaruan laporan ini) keluar dengan kode 0 dan identik byte demi byte dengan berkas repositori.
  - **Penyimpangan dari RV4** (KEP §6: "Petakan id P → X di ADD3"): id P dipertahankan karena KEP dan laporan panel merujuk P01–P24 di seluruh teks. Mengganti nama akan memutus jejak rujukan. Kriteria keluar RV4 untuk `--strict` (kode keluar 0) terpenuhi. KEP RV4 kini mencatat bahwa id P diterima langsung oleh skrip (KEP §6 RV4, status 2026-12-18).
  - Regenerasi MANIFEST selesai: 35 entri di `c9b9087`, 37 entri di `055af3f` (§2.2).
- **Koreksi sel matriks.** Adendum bagian 2 mengoreksi 19 sel di `matriks-prior-art.csv` (18 baris; sitasi bibliografis dan satu `doi_or_url` N09). Kolom putusan C1–C5 tidak diubah (ADD "Koreksi pada matriks prior-art"). `matriks-prior-art.md` tidak dibangun ulang, sehingga sitasi pendek lama masih muncul di tabel MD.
- **Koreksi matriks setelah verifikasi independen** (commit `d0fa42b`). CSV: N34 `size_matched_control` yes → no. MD, disunting tangan karena tidak ada skrip pembangunnya: rumusan N33/N34 dan N10, butir RFC-Bench (L094) di MPA §(c) C4, dan N28 sebagai "9 entri, 8 proyek". Penyeragaman sitasi pendek di tabel MD dengan CSV masih belum dilakukan.

---

## 5. Reproduksi pilot dan *probe* penelaah

### 5.1 R1: pilot EMSCAD v1 (R1 *Summary*)

- **Keluaran JSON v1** (`p1/p2/p3.json`): 415 nilai daun dibandingkan. Hasilnya 404 eksak, 11 dalam toleransi (selisih absolut maksimum 9,03e-07), 0 *mismatch*.
- **Angka prosa v1** (V1R `pilot.numbers`, serta angka yang dikutip di `pilot.findings` dan `pilot.method`): 273 baris. Hasilnya 264 eksak, 6 konsisten dengan rentang yang disebut, dan **3 *mismatch***, yang semuanya kesalahan prosa v1, bukan kegagalan reproduksi:
  1. **Pasangan 5451/2741** ditulis v1 sebagai "client name ... removed". Yang hilang hanya baris kepala "Company: Dyson Corp."; nama klien "Dyson" masih ada di deskripsi.
  2. **F1 unigram TF-IDF + SVM** ditulis v1 sebagai 0,868; seharusnya **0,870**. Berkas v1 sendiri (`p3.json`) menyimpan 0,86957.
  3. **PR-AUC unigram** ditulis v1 sebagai 0,942; seharusnya **0,928** (`p3.json` 0,92837). Enam variasi unigram di sekitarnya memberi F1 0,828–0,866 dan PR-AUC 0,908–0,931, jadi tidak ada varian jelas yang menghasilkan pasangan angka prosa v1.
- **Pemeriksaan *seed* LinearSVC.** Perubahan skor keputusan maksimum 3,56e-05; prediksi identik.
- **Angka tabel pilot v1 tereproduksi eksak** (R1 bagian B):
  - 15,4% baris dalam grup duplikat eksak dan 49,5% punya near-duplicate ≥ 0,8;
  - 39,2% fraud uji punya tetangga latih ≥ 0,9, dengan recall 0,994 lawan 0,685;
  - fraud-F1 0,883 → 0,704 dan PR-AUC 0,940 → 0,851;
  - profil kosong dan tanpa logo mencakup 66% fraud.

### 5.2 R3: *probe* penelaah v1 (R3; R4 §4)

- **99 klaim** yang dihitung penelaah v1. Status akhir: **80 REPRODUCED, 9 SENSITIVE, 10 NOT-REPRODUCIBLE**; tidak ada REPRODUCED-DIFFERENT (R3, baris "Status counts"; P0R "Reproduction of the v1 reviewer probes").
  - Sebelum perbaikan R4 hitungannya 81/8/10. RP39 pindah ke SENSITIVE karena hanya cocok pada *draw* CONTROL 0 (R4 §4, §8).
  - Satu *bug* lain membuat langkah 29 berhenti bila pengambilan jaringan gagal; *bug* itu sudah diperbaiki.
- **SENSITIVE** berarti nilainya bergantung pada pilihan yang tidak dicatat penelaah: set regex, set *seed*, lengan yang disertakan, atau subsampel acak.
- **NOT-REPRODUCIBLE** berarti masukannya hilang (skrip tertimpa), berupa bacaan manusia atas sampel 14 posting, atau berupa pengamatan keadaan web. Contoh: RP04–RP07 dan RP14–RP16. Untuk RP06–RP07, detektor "*few-shot*" itu ternyata TF-IDF + regresi logistik, bukan LLM. Angka "21–26% kontrol salah ditandai" tidak boleh dibaca sebagai laju *false flag* LLM.
- **Klaim yang relevan bagi keputusan** (status menurut R3):
  - **RP40** (0,079 ± 0,020 PR-AUC; 0,099 F1): SENSITIVE; nilai reproduksi 0,0732 (rentang antar-*draw* 0,0725–0,0819).
  - **RP42** (0,08–0,14 F1): REPRODUCED (0,076–0,140).
  - **RP74** (isyarat biaya/kontak luar platform/ID-bank 59 fraud = 6,8% lawan 1.921 sah = 11,3%): REPRODUCED.
  - **RP71** (urgensi 89/866 lawan 2.222/17.014): REPRODUCED.
  - **RP76** (35 dari 40 sebutan "fee" pada fraud berupa penegasan bahwa tidak ada biaya): REPRODUCED.
  - **RP78** (176 dari 519 klaster fraud memuat isyarat): REPRODUCED.
  - **RP98** (68–79% teks fraud unik tanpa isyarat): SENSITIVE, 68,0–78,8%. Rentang "isyarat ketat" yang terdokumentasi adalah 26–59 dari 866, bukan 9–59.
  - **RP35** (335 dari 866 fraud di desil `job_id` terakhir): REPRODUCED.
  - **RP52, RP55–RP58** (Mafindo): REPRODUCED. RP55 81,1% bantahan bertumpu pada klarifikasi resmi dan 73,6% memakai kata impersonasi; RP56 18,9% menyebut biaya; RP57 median 52 kata; RP58 22,0% bergaya tugas/paruh waktu; RP52 142 teks tampak verbatim, 106 di antaranya ≥ 30 kata.
  - **RP49** (TurnBackHoax): REPRODUCED, tetapi bergantung pada layanan `datasets-server` yang hidup (R4 §1, §7 butir 5).
- **Batas.** Hasil R3 hanya menunjukkan bahwa aritmetika penelaah dapat direproduksi, bukan bahwa tafsiran mereka benar (R4 §8).

---

## 6. Eksperimen linear terkendali (R2, dengan koreksi R4)

### 6.1 Desain (R2-plan; R2 §4)

- **Partisi.** 30 partisi acak tingkat baris 70/15/15 terstratifikasi (*seed* 42–71). TEST tetap di dalam setiap partisi.
- **Kondisi latih.**
  - FULL: 12.516 baris, 606 fraud.
  - EXACT-DEDUP-T/G: duplikat eksak TEST dibuang.
  - PURGED@τ: semua baris latih dengan kosinus ≥ τ ke baris TEST dibuang; pada τ = 0,8 tersisa 9.450 baris, 442 fraud.
  - CONTROL-R/N/M@τ: jumlah per kelas yang sama dibuang secara acak.
  - EQUALISED dan definisi *purge* char5 sebagai sensitivitas.
- **Model.** M1 TF-IDF kata 1–2 gram + LinearSVC (model pilot v1); M2 regresi logistik; M3 char_wb 3–5 gram *hashed* + LinearSVC (K = 10); M4 *lookup* 1-NN.
- **Kontras primer.** delta_leak_R(0,8) = AP(CONTROL-R) − AP(PURGED) untuk M1, dengan recall pada FPR 1% sebagai ko-primer. Aturannya *intersection-union*; margin "absen" ±0,01 AP dan ±0,02 recall; interval Nadeau–Bengio (NB) dengan faktor varians 1/30 + 2.682/9.450 = 0,317 (R4 §6).
- **Nama variabel.** `delta_leak_*` menyiratkan kebocoran. Karena itu kontras ini dibaca sebagai *sensitivitas terhadap penghapusan near-duplicate, bersih dari penghapusan acak* (R4 §5).

### 6.2 Hasil primer dan replikasi

| Besaran (M1, τ 0,8) | R2 | Implementasi independen (R4 §2) |
|---|---|---|
| delta_leak_R AP | +0,0757, SD 0,0182, NB [+0,0547; +0,0967], 30/30 > 0 | +0,0749 [+0,0539; +0,0959] |
| delta_leak_R recall@FPR1% | +0,1095, SD 0,0294, NB [+0,0757; +0,1434] | +0,1105 [+0,0775; +0,1436] |
| delta_total (FULL − PURGED) AP | +0,088 | +0,0878 |
| delta_size (FULL − CONTROL-R) AP | +0,012 [+0,007; +0,017] | +0,0129 |

Sumber kolom R2: R2 §1 dan §6.1. Kedua ko-primer "supported" menurut aturan pra-spesifikasi, dengan t = 7,4 dan 6,6 (R4 §6). Level AP M1: FULL 0,9407, EXACT-DEDUP-T 0,9124, PURGED 0,8529, CONTROL-R 0,9286 (R2 §5).

### 6.3 Sekitar separuh kontras primer adalah ketergantungan generik pada kemiripan TEST (R4 §3)

NEXT-NEAREST membuang jumlah baris per kelas yang sama dengan PURGED. Bedanya, baris yang dibuang adalah baris dengan kosinus maksimum ke TEST tertinggi **di bawah** 0,8. Rata-rata, baris yang terbuang turun sampai kosinus 0,50 (sah) dan 0,24 (fraud).

| Kontras (K = 30, NB 95%) | AP | recall@FPR1% |
|---|---|---|
| FULL − PURGED | +0,088 [+0,066; +0,110] | +0,130 [+0,096; +0,164] |
| CONTROL-R − PURGED | +0,075 [+0,054; +0,096] | +0,111 [+0,078; +0,144] |
| FULL − NEXT-NEAREST | +0,047 [+0,034; +0,060] | +0,078 [+0,054; +0,102] |
| CONTROL-R − NEXT-NEAREST ("generik") | **+0,034 [+0,022; +0,045]** | +0,059 [+0,036; +0,082] |
| NEXT-NEAREST − PURGED ("spesifik") | **+0,041 [+0,013; +0,069]**, 28/30 > 0 | +0,052 [+0,008; +0,095], 24/30 > 0 |

- **Level AP:** FULL 0,941, CONTROL-R 0,928, NEXT-NEAREST 0,894, PURGED 0,853.
- **Item tak terekspos** kehilangan recall dari 0,812 (FULL) menjadi 0,658 (NEXT-NEAREST) bila baris latih terdekatnya sendiri dibuang.
- **Tafsiran.** C1 dalam rumusan "penurunan bersih dari kontrol seukuran" mengukur ketergantungan pada data latih yang mirip TEST secara umum. Near-duplicate hanya salah satu bagiannya.
- **Status probe.** Pemisahan eksposur dan perluasan ke 30 partisi ditambahkan setelah dua partisi pertama terlihat, sehingga seluruh probe ini eksploratif. Dekomposisi "generik/spesifik" tidak aditif secara formal (R4 §7 butir 2).
- **Pola per bin (PS §A2, eksploratif, post hoc).** Dalam setiap bin kemiripan latih, recall ketiga kondisi hampir sama; rentang terbesar 0,050 di bin [0; 0,1). Kondisi berbeda terutama dalam berapa banyak item TEST yang mereka tinggalkan di bin kemiripan rendah: PURGED menaikkan bin [0; 0,1) dari 401 menjadi 1.083 observasi.

### 6.4 Pemeriksaan ketahanan bukan konfirmasi independen (R4 §6)

- **Variasi yang diuji.** τ 0,6–0,95 memberi delta_leak_R +0,113 sampai +0,060 (R2 §6.2). Model lain: M2 +0,096, M3 +0,076 (K = 10), M4 +0,081 (R2 §7). Definisi char5: +0,065 (word12 pada 10 partisi yang sama +0,0713; R2 §6.6). Kontrol acak lain: CONTROL-N +0,078 dan CONTROL-M +0,081 (R2 §6.1).
- **Semuanya berbagi partisi, set TEST, himpunan *purge* bersarang, dan sebagian besar fitur.** Korelasi lintas partisi word12–char5 adalah 0,94. Bacaannya: "tanda efek tidak bergantung pada pilihan ini", bukan bukti tambahan.
- **EQUALISED bukan bukti tambahan.** Menurut konstruksinya, EQUALISED adalah kontras primer dengan satu *draw* (+0,076; R2 §6.5; R4 §5). Yang informatif dari EQUALISED hanya eq_delta_exact_T 0,019.
- **"30/30 partisi > 0" bukan uji tanda.** Partisi tumpang-tindih: setiap baris berada di TEST pada sekitar 4,5 dari 30 partisi, dan kolam latih berbagi sekitar 70% baris.
- **Banyak kontras.** `controlled_experiment_effects.csv.gz` memuat 1.166 baris kontras × model × metrik, dan 785 di antaranya punya batas bawah NB > 0. Hanya kontras primer yang dilindungi pra-spesifikasi.

### 6.5 Rencana tidak buta (R4 §5; KEP §1)

- V1R, dengan waktu berkas 2026-12-17 04:04, sudah memuat hasil penelaah untuk kontras yang sama pada τ 0,8: CONTROL − PURGED 0,079 PR-AUC dan 0,099 F1.
- Rencana R2 ditulis pada 2026-12-18 07:00. Arah dan perkiraan besar efek sudah diketahui ketika rencana itu menetapkan τ = 0,8 dan aturan keputusan.
- Rencana tidak diubah setelah hasil keluar. Namun semua temuan C1 pada EMSCAD-linear harus dibaca sebagai **estimasi**, bukan uji konfirmatori (KEP §10).

### 6.6 Apa yang dicakup interval NB (R4 §6; PS §B)

- **Cakupan NB.** Interval NB hanya mencakup variasi atas pembagian ulang acak **tingkat baris** dari satu dataset ini. Interval itu tidak mencakup ketidakpastian atas populasi klaster kemiripan leksikal.
- **Bootstrap klaster per split.** SD 0,0185–0,0339 AP per split; batas bawah terendah +0,0125, jadi tandanya tetap positif (R2 §9).
- **Bootstrap klaster global** untuk rata-rata 30 partisi (PS §B): SE klaster 0,0217 lawan SE NB 0,0103, rasio 2,12. Bootstrap ini menahan model terlatih tetap, sehingga variasi set latih tidak tercakup.
- **SE gabungan** sqrt(NB² + klaster²) adalah kombinasi heuristik. Untuk komponen NEXT-NEAREST, SE klaster diskalakan dari rasio kontras R2, bukan dihitung langsung (PS §B).

### 6.7 Efek terkecil yang dapat dideteksi (R4 §6; PS §B)

- **MDE80 dengan NB:** sekitar **0,030 AP** dan 0,048 recall. Saat K bertambah tanpa batas, MDE hanya turun ke 0,027 / 0,044, karena faktor varians tidak pernah di bawah n_test/n_train = 0,284.
- **Dengan SE gabungan,** MDE80 naik menjadi 0,0675 AP untuk kontras bersih dan 0,089 AP untuk komponen spesifik (PS `B.decomposition_next_nearest`, `mde80_combined`; REV §0 butir 1).
- **Daerah "absen" praktis tak tercapai.** Daerah itu membutuhkan SD < 0,0087 AP, sehingga aturan primer pada praktiknya adalah uji "> 0".
- **Konsekuensi.** Komponen spesifik +0,041 AP hanya sekitar 1,4 kali MDE NB kontras primer (R4 §3), atau sekitar 1,0 kali MDE80 NB komponen itu sendiri (0,039; PS §B), dan IK gabungannya memuat 0 ([−0,021; +0,103]; PS §B).

### 6.8 Temuan deskriptif lain

- **Duplikat eksak.** Duplikat eksak TEST sudah memberi +0,028 AP (porsi 0,32 pada AP dan 0,34 pada recall). Porsi ini tidak bersih dari ukuran latih (EQUALISED: 0,019) dan bukan dekomposisi kausal. Sisa setelah dedup eksak sampai PURGED: +0,060 [+0,041; +0,078] (R2 §6.1; R4 §8).
- ***Lookup* 1-NN (M4).** AP 0,9300 lawan M1 0,9407 pada FULL, dan 0,8340 lawan 0,8529 pada PURGED. Urutan rata-rata AP M1 > M3 > M4 > M2 tidak berubah oleh *purge* (R2 §5).
- **Kebijakan ambang.** Kontras F1 +0,113 pada ambang bawaan lawan +0,074–0,078 dengan ambang yang disetel atau ambang oracle. Optimisme validasi bocor: PURGED +0,037, bersih −0,005, FULL bersih −0,086 (R2 §6.3–6.4).
- **Per item (FULL).** Recall item terekspos 0,992 lawan tak terekspos 0,812; PURGED 0,763 / 0,781; CONTROL-R 0,980 / 0,782; *flip* 38,0% lawan 3,1% (R2 §8). Eksposur tidak diacak, dan pasangan item-partisi tidak independen. Satu item fraud TEST setara 0,0077 recall (R4 §6).

### 6.9 Yang tidak ditunjukkan data (R2 §11; R4 §7)

- Hanya ada satu keluarga model linear, sehingga tidak ada keterangan tentang Transformer.
- Kosinus TF-IDF tidak melihat parafrasa.
- Tidak ada split temporal, karena rilis EMSCAD tidak memuat tanggal.
- Tidak ada keterangan tentang estimasi yang akan dihadapi saat *deployment*.

---

## 7. Analisis eksploratif tipe Naude (R5)

Seluruh bagian ini **eksploratif**. Label tipe Naude adalah label skema fraud, bukan label BTDM. Label itu tidak punya kesepakatan yang dilaporkan, tidak punya kategori "tidak ada", dan rilisnya tidak berlisensi (R5 §7–8).

- **Pemetaan** (R5 *Summary*, §2): 862 dari 866 fraud EMSCAD cocok dengan baris rilis pada Jaccard ≥ 0,5; 856 mendapat tipe (556 pencurian identitas, 234 pencurian identitas korporat, 66 MLM), 6 seri antar-tipe, 4 tidak cocok.
  - Validasi: setiap grup rilis sah paling dekat ke baris EMSCAD sah (535/535), dan setiap grup fraud ke baris fraud (698/698).
  - Rute independen (char 3–5 gram) setuju pada 814 dari 817 baris, atau 99,6% (R4 §8).
- **Struktur near-duplicate per tipe** (R5 §4):
  - duplikat eksak 30,8% / 7,7% / 3,0%;
  - 125 baris pencurian identitas, dan tidak satu pun dari tipe lain, berada di klaster berukuran ≥ 20;
  - tetangga sah ≥ 0,8 jarang di semua tipe: 1,3% / 1,3% / 0,0%. Hanya 3 dari 234 iklan pencurian identitas korporat yang merupakan salinan leksikal posting sah EMSCAD.
- **Sensitivitas terhadap penghapusan near-duplicate** (CONTROL − PURGED, recall pada FPR 1%; R5 *Summary*, §5) terkonsentrasi pada item terekspos:

  | Tipe | Terekspos (l = 1) | Tidak terekspos (l = 0) |
  |---|---|---|
  | Pencurian identitas | +25,5 pp [+9,2; +44,2] | −0,6 pp [−2,6; +1,3] |
  | Pencurian identitas korporat | +11,0 pp [+1,9; +23,8] | +2,0 pp [+0,0; +4,3] |
  | MLM | +19,1 pp [+0,0; +47,5] | +2,2 pp [+0,0; +7,3] |

- **Antar-tipe.** 0 dari 6 kontras pada FPR 1% dan 1 dari 6 pada ambang bawaan mengecualikan nol, tanpa koreksi multiplisitas. Tipe juga terkonfon ukuran klaster: median ukuran klaster item terekspos 11 / 2 / 3. **Tidak ada efek tipe yang mapan** (R5 §5).
- **Profil metadata** (R5 §6): `company_profile` kosong pada 82,7% / 47,0% / 18,2% per tipe dan 67,8% semua fraud, lawan 16,0% posting sah.
- **Untuk C3.** Label ini dapat menggambarkan hubungan skema fraud dengan eksposur dan recall. Label ini tidak dapat menguji interaksi bukti × near-duplicate. Menjadikan "pencurian identitas korporat" sebagai proksi "tanpa bukti" adalah proksi yang tidak tervalidasi (R5 §7).
- **Anomali kolom.** Kolom `telecommuting` rilis hanya setuju 64,4% dengan EMSCAD, tetapi setuju 95,9% dengan "`company_profile` EMSCAD tidak kosong" (R5 §8 butir 7).

---

## 8. Revisi konstruk dan desain statistik (ringkasan; rincian di [revisi-konstruk-dan-statistik.md](revisi-konstruk-dan-statistik.md))

**Isi REV**, dengan bukti di PS (R6, berbasis simulasi; label bukti disimulasikan):

- **R-a sampai R-f** (REV §1.1): R-a, R-b dan R-c diterima. R-d diterima dengan modifikasi. R-e1 diterima dengan modifikasi, R-e2 diterima, R-e3 diterima dengan modifikasi. R-f diterima, tetapi "interaksi = orisinal" ditolak.
- ***Chaining* single-linkage** (REV §1.2(a); PS §A1):
  - klaster fraud hampir berupa *clique*: kosinus minimum antaranggota fraud pada kuantil 5% 0,790 dan median 0,962, pada 126 klaster dengan ≥ 2 fraud;
  - *chaining* terjadi pada komponen sah besar: komponen 199 baris punya kosinus minimum 0,467.
- **Ambang 0,8 bukan titik istimewa** (REV §0 butir 2; PS §A2). Kemiripan latih diperlakukan sebagai kovariat kontinu dan spesifik-kondisi (REV §2.3).
- **C1** menjadi H1.1 (untuk encoder atau dataset baru, dibekukan sebelum dijalankan; kini berlabel estimasi/deskriptif tanpa syarat daya, karena kontrasnya tidak diagnostik; KEP RV3(b), §2 G5), H1.2 (estimasi EMSCAD-linear dengan IK NB dan IK gabungan), dan H1.3 (prediksi invariansi, bersyarat eksperimen L1; konfirmatori hanya untuk kondisi yang belum ada di R2, RV3(h), dan hanya bila hash prediksi L1 dan RV3(h) terpenuhi dan di-*commit* sebelum hasil L1 ada, selain itu deskriptif; KEP §6) (REV §3.1).
- **C2** menjadi H2.1 (prevalensi π0) dan H2.2 (spesifisitas, yaitu BTDM pada posting sah); keduanya bersyarat gerbang κ-pilot (REV §3.2).
- **Kendala utama C2 adalah kesepakatan, bukan jumlah butir.** Pada κ 0,27–0,31, π0 bias sampai sekitar ±0,05 ke arah 0,5, dan bias itu tidak turun dengan menambah butir (REV §0 butir 3; PS §C).
- **Gerbang κ-pilot** (dahulu "gerbang G1"; G1 kini hanya berarti kriteria orisinalitas): batas bawah satu sisi 95% κ ≥ 0,40. Dengan n = 150, gerbang lulus dengan peluang 0,41–0,42 bila κ sebenarnya 0,5, dan paling tinggi 0,06 bila κ 0,4 (PS §D; KEP §2 G4). Aturan v1 κ̂ ≥ 0,6 seperti lempar koin pada κ 0,6: 0,48–0,51 (PS §D; KEP §5.1 F3).
- **C3.** H3.1 menjadi satu-satunya uji C3 yang dirancang konfirmatori, kini berlabel deskriptif kecuali RV3(c) memulihkan dayanya dan hasil itu di-*commit* sebelum hasil H3.1 ada; H3.2 dan H3.P eksploratif (REV §3.3). MDE80 H3.1 0,17–0,28 menurut κ (REV §0 butir 4; PS §E).
- **C4 dan C5.** H4.1 (diperbaiki), H4.2, H4.3 (baru) dan H5.1 (berlabel deskriptif); tidak dapat diuji di Fase 0. Bagian C4 hanya berlaku bila RV7(b) = C4 (REV §3.4–3.5; KEP RV8).
- **Eksperimen L1/L2** (REV §3.7) dispesifikasikan tetapi **belum dijalankan**.

**Koreksi hakim atas REV/PS** (KEP §2 G5, §4, §6 RV3):

1. **H1.1 (NEXT-NEAREST − PURGED) tidak diagnostik.** Kedua himpunan baris yang dihapus berbeda kemiripannya, sehingga efek positif sudah terprediksi dari ketergantungan bertingkat. H1.1 diturunkan menjadi estimasi.
2. **Daya H1.3 belum dihitung**; REV §4 masih memuat [BELUM].
3. **H3.1** punya MDE80 0,172–0,281, jauh di atas SESOI 0,10. Strata rendahnya terkonfon kemiripan sisa: recall 0,411 / 0,800 / 0,933 pada bin s [0; 0,1), [0,1; 0,2) dan [0,2; 0,3) (PS §A2). H3.1 turun menjadi deskriptif kecuali RV3 menunjukkan MDE80 ≤ SESOI 0,10 (daya ≥ 0,8 pada SESOI; kriteria keluar RV3) dan hasil itu di-*commit* sebelum hasil H3.1 ada.
4. **Label galat tipe I keliru.** Angka 0,014–0,046 (PS §E; REV §3.3) adalah laju satu sisi. Laju dua sisi menurut pemeriksaan hakim (KEP H3; `power_sim.json` `E.main`): H3.1 rata-rata 0,054, maksimum 0,078; H3.P 0,078 / 0,108; H3.2 0,091 / 0,148; interaksi 0,054 / 0,076. **Status:** label sudah diperbaiki di `40_power_sim.py` dan PS (commit `c9b9087`). Kunci dua sisi `E.type1_error_alpha05_main_grid` memberi H3.1 0,032–0,078 (rata-rata 0,054), H3.P 0,078 / 0,108, H3.2 0,092 / 0,148 dan interaksi 0,054 / 0,076 (rata-rata / maksimum). Laju satu sisi H3.1 0,014–0,046 ada di kunci `E.upper_tail_rate_alpha05_main_grid`. REV §3.3 kini mengutip keduanya (RV3(a)).
5. **REV §0 "C1: GO sebagai estimasi"** dibaca hakim sebagai "boleh dilaporkan sebagai replikasi non-baru", bukan GO untuk kontribusi (KEP §9).

**Koreksi setelah verifikasi adversarial independen** (§9.5; KEP §11; sudah dimasukkan ke REV):

1. **H1.1, H3.1 dan H5.1 berlabel deskriptif** (REV §3.1, §3.3, §3.5, §4). H1.1 turun tanpa syarat daya karena kontrasnya tidak diagnostik (KEP RV3(b), §2 G5), dan H5.1 karena C5 NO-GO sebagai uji konfirmatori (KEP §3). Hanya H3.1 yang dapat dipulihkan bila RV3 menunjukkan MDE80 ≤ SESOI dan hasil itu di-*commit* sebelum hasil H3.1 ada. Daya H1.1 pada SESOI untuk uji sebagaimana dispesifikasikan (SE gabungan, IUT) hanya 0,155 AP dan 0,166 recall; daya IUT ≤ 0,155. Angka 0,57 berlaku untuk SE NB saja dan AP saja (recall NB saja 0,621). MDE80 gabungan 0,0892 AP dan 0,1416 recall (PA `H1_1`; PS §B; RV3(g)).
2. **H2.2 kurang daya dengan 300 teks sah.** n fraud efektif sensus 474 (ρ 0,5) dan 329 (ρ 0,9), bukan 519–713; desain berbobot klaster 519 berapa pun ρ (PA). Dengan α Holm 0,025 dan atenuasi galat label, MDE80 skala benar 0,131 / 0,141 / 0,129 (sensus ρ 0,5 / sensus ρ 0,9 / berbobot klaster) pada κ 0,45, 0,120 / 0,130 / 0,118 pada κ 0,6, dan 0,112 / 0,121 / 0,110 tanpa galat label. Angka PS §F untuk 519–713 fraud dan 300 sah terlalu optimistis: 0,077–0,102 pada p 0,2–0,5 (dikutip versi awal KEP) atau 0,088–0,102 pada p 0,3–0,5 (dikutip versi awal REV).
   - MDE80 ≤ 0,10 pada κ 0,45 baru tercapai dengan sekitar 1.000 teks sah: berbobot klaster 0,097, sensus ρ 0,5 0,100. Sensus ρ 0,9 tidak mencapainya bahkan dengan 2.000 teks sah (0,107; lantai 0,099).
   - Pengguna memilih di RV7(e), sebelum G0b, (i) sekitar 1.000 teks sah dengan estimand berbobot klaster (atau sensus berbobot teks yang lolos pada ρ 0,9, karena ρ_E baru dapat diukur pada anotasi utama), dengan biaya dikonfirmasi di RV5, atau (ii) H2.2 deskriptif, lalu G2 untuk C2 dinilai ulang di G0b. Kriteria keluar RV3 menilai H2.2 pada κ 0,45 dan α Holm 0,025. Simulasi RV3(e) tetap wajib, karena PA hanya pendekatan normal (REV §3.2; KEP RV3(e)).
3. **H1.3 konfirmatori dibatasi** pada kondisi yang belum ada di R2: NEXT-NEAREST(τ) untuk semua τ, dan PURGED/CONTROL-R untuk τ ∈ {0,3; 0,4; 0,5} (REV §3.1, §3.7; RV3(h)); konfirmatori hanya bila hash prediksi L1 dan RV3(h) terpenuhi dan di-*commit* sebelum hasil L1 ada, selain itu deskriptif (KEP §6).
4. **Holm belum dibawa ke tingkat IK.** RV3(f) menetapkan tingkat IK atau aturan nilai p per keluarga (REV §3.6).
5. **H4.1** memakai flip(+) dan false-flip(h) sebagai ko-primer per detektor dengan aturan gabungan; H4.3 baru adalah kontras berpasangan encoder − linear. Keduanya hanya berlaku bila RV7(b) = C4 (REV §3.4; KEP RV8).
6. **Gerbang κ-pilot:** himpunan tempat κ dihitung adalah 150 teks fraud, sesuai karakteristik operasi PS §D. Prevalensi bukti 0,2 belum ada di PS §D (KEP RV5; REV §3.2).
7. **Tiga angka yang dibulatkan dua kali** dikutip dengan presisi PS: 0,0675, 0,0705 dan 0,0195 (REV §0, §3.1).
8. **Rujukan metode** yang dipakai REV (M01–M09, M11–M13) ditambahkan ke REV §6, dengan bentuk sitasi dari ADD4.

**Asumsi tenaga** (REV §5, belum diukur): pilot (gerbang κ-pilot) sekitar 13–27 jam, anotasi utama sekitar 68–135 jam, keduanya ditambah adjudikasi. Bila H2.2 dibuat berdaya dengan sekitar 1.000 teks sah, anotasi utama naik menjadi sekitar 114–228 jam (sensus 713 + 1.000 teks sah) atau 101–203 jam (519 wakil klaster + 1.000 teks sah). Penulisan varian C4 sekitar 100–150 jam.

---

## 9. Hasil telaah adversarial

### 9.1 Pokok per lensa

Laporan keempat lensa diteruskan orkestrator ke hakim dan sintesis ini; laporan itu tersimpan apa adanya di `data/g0-agent-records/panel_*.json`. Penimbangan hakim tercatat di KEP §4 dan §9. Angka lensa yang tidak tereproduksi di `results/` atau tidak berasal dari sumber primer yang dikutip **tidak dipakai** (KEP §4 butir 5).

- ***Prior-art killer*** (rekomendasi REVISE; NO-GO bila kebaruan metodologis dituntut):
  - C1 inkremental: P01, N33, N34, dan karya EMSCAD di MPA §(c) C1. Revisi C1 pun sudah punya preseden: P05 untuk kontrol yang dipadankan kemiripan dan P22 untuk *cluster bootstrap*.
  - C2 sempit tetapi orisinal (P06, P13; P10 sebagai bantahan konstruk).
  - C3 inkremental (P08; P06 Tabel 7).
  - Temuan 1-NN sudah terbit sebagai fenomena (ADD3 P04). P16 tidak mendukung: kutipan "competitive with BERT" merujuk ke BowTrain, dan 1-NN (BowDist-1) rata-rata 0,765 lawan BERT 0,881 (Tabel 1; VER `verify_new-prior-art.json` P16). M4 tetap mengikuti M1 juga pada PURGED (0,8340 lawan 0,8529; R2 §5).
  - Lensa ini menambah 24 karya baru (ADD3).
- **Signifikansi** (REVISE):
  - C1 penting sebagai cara membaca skor EMSCAD: 1-NN 0,930 lawan 0,941, residu setelah dedup eksak +0,060 (R2 §5, §6.1), dan urutan model yang tidak berubah oleh *purge*.
  - C2 bersama H2.2 berpotensi paling signifikan. Sebagian isyarat regex lebih sering pada posting sah: gabungan biaya/kontak luar platform/ID-bank 6,8% fraud lawan 11,3% sah (RP74), dan urgensi (RP71). Isyarat lain lebih sering pada fraud, misalnya gaji tak realistis 152/866 lawan 390/17.014 (RP71).
  - C5 hampir benar menurut konstruksi (RP55–RP58).
  - EMSCAD berisi iklan 2012–2014 dan tidak mewakili penipuan masa kini.
  - *Tidak dipakai:* metrik tesis di `artifacts/summary/`, turunan per partisi, dan angka FTC yang tidak diverifikasi di G0.
- **Validitas** (REVISE):
  - H1.1 tidak diagnostik, dan daya H1.3 belum ada.
  - Prior κ untuk C2 rendah. π0 bergantung pada *codebook*: RP98 68,0–78,8%; profil kosong 67,8% fraud lawan 16,0% sah (R5 §6).
  - H3.1 terkonfon kemiripan sisa (PS §A2).
  - Kerangka C5 dipilih menurut hasil (RP55; RP52).
  - Label galat tipe I keliru (O2; diverifikasi KEP H3; diperbaiki di commit `c9b9087`, §8).
  - Struktur angkatan `job_id` (RP35).
  - *Tidak dipakai:* `checks1-4.json` di *scratchpad*, termasuk Spearman 0,48 dan eksposur 38,6% pada split per `job_id`.
- ***Steelman*** (REVISE):
  - Inti S*: C1 diperluas ke encoder tesis, dengan keyakinan rendah menurut lensa ini sendiri. NEXT-NEAREST tidak ditemukan di tempat lain.
  - Delapan pivot (a–h).
  - Bukti untuk C4 tereproduksi di R3: RP66 (*flip* setelah profil perusahaan sah atau teks deskripsi sah acak berpanjang sama disisipkan: 45/56, 35/67, 70/125 lawan 41/56, 26/67, 69/125), RP11/RP13/RP21 (5.665 pasangan sah-sah, 3.915 tidak identik, 666 *hard negative* dari 269 pemberi kerja), RP74, RP73, dan RP76.

### 9.2 Hasil F1–F6 (KEP §5.1)

F1–F6 diperlakukan sebagai asumsi yang diuji, bukan diwarisi.

| Asumsi | Hasil | Dasar ringkas |
|---|---|---|
| F1 peringkat v1 dan skor kasar juri 6,6 | **Terbantah sebagai bukti** | Juri v1 sendiri menyebut 6,6 belum ditelaah adversarial (V1-README "Skor Kandidat"). Sub-skor diberikan sebelum P01, P04, P06, P08 dan P13 diketahui. Tidak ada skor v1 yang dibawa ke depan. |
| F2 penurunan prioritas *Counterfactual Job Scam Detection* | **Sebagian ditegakkan** | Tegak sebagai judul utama: hanya 10 dari 866 fraud (1,2%) punya tetangga sah ≥ 0,8 (R5 §4). Tidak tegak sebagai peringkat orisinalitas, karena C1/C3 sama inkrementalnya dengan C4. |
| F3 "text-decidability" sebagai konstruk pusat; Modul A/B | **Terbantah** (konstruk); **melemah** (modul) | Metode koding kehadiran bukti/isyarat sudah terbit (P06, P13); konstruknya analog, bukan identik (VER `verify_new-prior-art.json` P06, P13). P10: yang tak teramati manusia masih dapat dideteksi mesin. Aturan H2 v1 hampir tidak dapat lulus: P(terdukung) 0,000 / 0,097 / 0,828 pada κ 0,27 / 0,45 / 0,6 (PS §C). |
| F4 R-a sampai R-f | **Melemah** | Pencarian R-a melewatkan P01, P04, P05, P06, P08 dan P13. R-e3 masih melebih-lebihkan spesifisitas. |
| F5 kesimpulan agen *prior art* | **Melemah** | "Tidak ada *pre-emption* penuh" hanya untuk klaim yang dibatasi ke EMSCAD. Angka "10–15%" dibuang. |
| F6 rencana R2 konfirmatori; pemeriksaan ketahanan sebagai konfirmasi independen | **Ditegakkan (koreksi R4 berlaku)** | Rencana tidak buta; variasi ketahanan berbagi partisi; EQUALISED adalah kontras primer dengan satu *draw* (R4 §5–6). |

### 9.3 Di mana lensa berbeda pendapat (KEP §9)

| Isu | Posisi lensa | Penimbangan hakim |
|---|---|---|
| Putusan keseluruhan | Keempatnya REVISE; *prior-art killer* menambah syarat NO-GO. | Syarat itu diadopsi sebagai pemicu RV7(a). Setelah verifikasi independen: P06 (AbuseEval v1.0, LREC 2020), lapisan anotasi baru atas OLID/OffensEval, menunjukkan bahwa bentuk kontribusi C2 dapat terbit di venue yang realistis (KEP §9). |
| Calon inti | *Steelman*: S*. Signifikansi: catatan "membaca skor EMSCAD". *Prior-art killer* dan validitas: C2. | C2 dan C5 sama-sama tidak dinilai inkremental oleh lensa mana pun; C5 gugur karena validitas dan signifikansi rendah. C2 dipilih karena lensa signifikansi menilainya klaim yang paling berpotensi signifikan (KEP §3, §9, dikoreksi setelah verifikasi independen). C4 tetap inti alternatif atas pilihan pengguna (RV7(b), RV8). S* dan catatan EMSCAD diizinkan sebagai bab non-baru (pivot A, D). |
| F2 | Dua lensa: ditegakkan. Dua lensa: melemah. | Sebagian ditegakkan; pilihan pusat C2 atau C4 diserahkan kepada pengguna. |
| Kelayakan C2 | Validitas: prior κ 0,03–0,31. *Prior-art killer*: P06 κ 0,61. | Kedua prior lemah. Yang dipakai adalah gerbang κ-pilot dengan NO-GO terkunci (RV5), dan G4 tetap sebagian sampai pilot itu (KEP §6). |
| P06 dan C3 | *Prior-art killer*: Tabel 7 = kinerja detektor menurut kelas bukti. | Dikoreksi (tiga kelas). NO-GO C3 tetap atas dasar P08 dan plafon. |
| EMSCAD | Signifikansi: tidak mewakili penipuan masa kini. | Diterima sebagai batas eksternal; tidak menggagalkan G2 untuk C2. |

### 9.4 Catatan sintesis

Di titik-titik berikut, bukti di berkas lebih kuat atau berbeda dari klaim panel maupun dokumen G0:

- **Kebaruan NEXT-NEAREST.** "NEXT-NEAREST tidak ditemukan di tempat lain" (*steelman*) adalah pernyataan pencarian. Bentuk kontrol yang dipadankan kemiripan sudah terbit (P05), sehingga kebaruan NEXT-NEAREST paling jauh berupa transfer domain.
- **P06 sebagai prior κ.** κ 0,61 dari *prior-art killer* bukan prior yang sah untuk anotator eksternal yang buta (KEP §4 butir 2).
- **Angka 32 di catatan orkestrator** adalah salah hitung: MANIFEST saat itu berisi 33 entri. Kini berisi 37 entri (§2.2).
- **R-b.** Versi awal KEP §5.2 menyatakan ADD3 belum dapat dibangun. KEP §5.2 kini mencatat bahwa pernyataan itu sudah usang pada `e6a2666`: perbaikan skrip sintesis ini (id P diterima; §4.4) sudah ikut di commit itu. Sejak `d0fa42b` adendum (ADD3 dan ADD4) dibangun ulang dengan `--strict` dan keluar dengan kode 0: 131 karya masuk, 1 ditolak (§4.4). Dari kriteria RV4 lainnya, regenerasi MANIFEST dan dokumentasi pengecualian `16_r2_rerun_check.py` sudah selesai (`c9b9087`, `055af3f`; §2.2); keluaran L1/L2 belum ada. Pembaruan status ini **tidak mengubah keputusan**.

### 9.5 Verifikasi adversarial independen pasca-keputusan

Setelah KEP, REV dan laporan ini di-*commit* (`e6a2666`), alur kerja verifikasi independen menjalankan enam agen dengan akses baca saja. Rekaman mentahnya ada di VER (commit `83ec170`). Rincian penerapannya ada di KEP §11.

| Rekaman VER | Peran | Hasil utama |
|---|---|---|
| `verify_new-prior-art.json` | Verifikasi ulang P01–P24, N33 dan N34 terhadap Crossref, OpenAlex, arXiv, DataCite dan ACL Anthology; repositori GitHub lewat `git ls-remote` dan *clone* dangkal | Ke-26 karya ada. Untuk P, menurut verifikator: 21 terkonfirmasi (termasuk P13) dan 3 dikoreksi (P09, P22, P24). Karena bentuk nama penulis P13 lalu dikoreksi di ADD3, ADD3 mencatat P13 sebagai `corrected`; ADD3 kini berisi 20 karya `confirmed` dan 4 `corrected` (P09, P13, P22, P24; §4.4). Koreksi isi: kontrol seukuran N34 ada pada test set; nol P01 bergantung pada regularisasi; P06/P13 hanya menerbitkan metode, bukan konstruk; P16 tidak mendukung klaim 1-NN. |
| `verify_eponyms-sample.json` | Eponim metode statistik, dan sampel sistematis 15 karya adendum bagian 1–2 | 8 eponim yang diminta dan 7 metode tambahan terkonfirmasi; 14 di antaranya menjadi ADD4 M01–M14 (Spearman 1904 tidak dimasukkan). Sampel: 13 dari 15 terkonfirmasi dari rekaman primer; 0 galat bibliografis berat pada 13 karya yang dapat diperiksa (batas atas Clopper–Pearson satu sisi 95% 20,6%). Selisih kecil N53 dan N64; N10 dilebih-lebihkan di matriks; N28h dan N39 (GitHub) tidak dapat diverifikasi karena HTTP 403. |
| `verify_adversary-NO-GO.json` | Peninjau adversarial yang mencari NO-GO | Putusan NO-GO; menilai REVISE "partly" dipakai untuk menghindari NO-GO; 13 butir `errors_found`. |
| `verify_adversary-against-harshness.json` | Peninjau adversarial terhadap kekerasan putusan | Putusan REVISE; C4 dinilai terlalu rendah; RFC-Bench (L094) sebagai preseden C4; 11 butir `errors_found`. |
| `verify_statistics-code.json` | Audit statistik dan kode `40_power_sim.py` | 185 angka diperiksa; tidak ada *bug* estimator. Tiga selisih pembulatan ganda (0,068, 0,071, 0,020). Masalah desain: label konfirmatori H1.1/H3.1/H5.1, daya H1.1 yang hanya NB, daya H2.2 yang optimistis, Holm yang belum dibawa ke aturan keputusan, H1.3 yang tidak buta untuk τ ≥ 0,6, dan himpunan κ pilot. |
| `verify_meta-judge.json` | Hakim meta atas kelima rekaman di atas | `decision_stands` true, `final_verdict` REVISE; 28 perubahan wajib; 8 temuan ditolak; 6 perbedaan pendapat tersisa. |

**Putusan hakim meta per kriteria** (`criteria`): G1 sebagian (celahnya cakupan pencarian, bukan *pre-emption*); G2 sebagian; G3 lulus, dengan kualifikasi bahwa premis C2 hanya didukung proksi; G4 sebagian, tidak terbukti tidak layak; G5 gagal sebagaimana dispesifikasikan, dapat diperbaiki dengan kerja CPU dan kertas; G6 lulus. Aturan REVISE dipatuhi, tetapi kriteria keluar perlu diperketat. **Keputusan tetap REVISE dengan default NO-GO.** Tidak ada yang dinaikkan menjadi GO.

**Yang berubah.** Daftar lengkap per berkas ada di KEP §11 dan [daftar-perubahan.md](daftar-perubahan.md), bagian terakhir.
- KEP:
  - alasan memilih C2 diperbaiki, karena C5 juga tidak dinilai inkremental;
  - RV1 mensyaratkan badan jurnal Jobu dan artikel Sun terbaca pada teks penuh;
  - G4 tidak dapat dinyatakan lulus di G0b;
  - RV3(e)–(i) ditambahkan: simulasi daya H2.2 sebagai dasar pilihan jalurnya, tingkat Holm untuk IK, daya H1.1 di bawah SE gabungan, pembatasan H1.3, dan sensitivitas galat asimetris H2.1;
  - aturan default: kriteria khusus inti hanya dinilai untuk inti yang dipilih di RV7(b); akibat yang lebih sempit di baris kriteria atau syarat G0b berlaku, yaitu kegagalan yang milik satu inti hanya mengakhiri inti itu, dengan satu peralihan inti sebelum tanggal batas (keputusan orkestrator, KEP §11.7); kegagalan RV2, RV3(a), RV4, RV7(a) bila jawabannya "ya", RV7(b) atau RV7(d) memberi NO-GO untuk seluruh arah (daftar diperluas oleh keputusan orkestrator, KEP §11.7); arah ini NO-GO bila tidak ada inti yang tersisa;
  - RV7(d): tanggal batas G0b, dengan NO-GO bila terlewati; tanggal itu hanya boleh diundur satu kali, dengan alasan tertulis; ditetapkan bersama pilihan inti RV7(b) sebelum RV1;
  - RV7(e): pengguna memilih jalur H2.2 setelah simulasi RV3(e), sebelum RV5 dan G0b;
  - RV8: jalur keluar untuk C4;
  - pemeriksaan ulang kriteria keluar (KEP §11.7): jalur (i) yang anggarannya tidak terkonfirmasi di RV5 diganti menjadi (ii); G0b diadakan (ulang) untuk inti baru setelah peralihan inti; L1/L2 bukan syarat G0b untuk inti mana pun; syarat tanpa [BELUM] dibatasi pada baris konfirmatori C1/C3 dan baris inti yang dipilih; G2, G3 dan G6 tidak boleh gagal di G0b, dan G2–G4 untuk C4 tidak boleh gagal di RV8; pemulihan H3.1 hanya bila MDE80 ≤ SESOI 0,10; kutipan C4 di RV2;
  - keputusan orkestrator (KEP §11.7): prinsip kegagalan per inti menggantikan pengecualian per kasus; setelah pilot gagal (pilot κ untuk C2, pilot penulisan untuk C4), inti itu berakhir, dengan peralihan hanya bila inti lain belum berakhir dan peralihan satu kali belum dipakai, di bawah tanggal batas baru menurut catatan pasca-pilot, yang bersama RV7(a), RV7(c) dan tanggal batas pilot menjadi prasyarat G0b (KEP §6, RV5, RV7, RV8); kriteria yang bukan syarat G0b diklasifikasi (L1/L2, baris C1/C3 RV3, RV6); baris C1/C3 hanya konfirmatori bila kriteria keluar RV3-nya terpenuhi dan di-*commit* sebelum hasilnya ada; klaim RV2 diperbarui setelah langkah 4, 7 dan (inti C4) 10, lalu dibekukan dengan sha256 sebelum G0b (KEP §7 langkah 3);
  - P06 sebagai preseden venue; kualifikasi G3 untuk C2; koreksi N34, P01 dan P16; Vidros 2017 dan N29 mempersempit signifikansi C2; status integritas.
- REV: label deskriptif H1.1/H3.1/H5.1; daya H1.1 dan H2.2 dari PA; pilihan desain H2.2; H4.1 diperbaiki dan H4.3 baru; H1.3 dibatasi; Holm; kutipan galat tipe I; gerbang κ-pilot; rujukan metode; tiga angka pembulatan ganda (§8).
- Data (commit `d0fa42b`): koreksi adendum bagian 1–3, bagian 4 baru (M01–M14), *override* L029, koreksi matriks, kedua skrip pembangun (§4.3–4.4).
- Langkah R6b (commit `055af3f`): `research/phase0/src/41_power_addendum.py` menulis `results/power_addendum.{json,md}` (PA). Skrip ini hanya membaca `results/power_sim.json`, tidak melatih apa pun, dan memakai pendekatan normal bentuk tertutup. PA tercantum di MANIFEST (37 entri). PA tidak menggantikan simulasi yang diminta RV3(e).
- Laporan ini, README v2, hasil-reproduksi dan daftar perubahan diperbarui sesuai keadaan di atas.

**Yang disesuaikan, bukan diterapkan apa adanya.**
- Angka daya H2.2 hakim meta (MDE80 0,104–0,123 pada α 0,025 sebelum atenuasi, faktor 0,82–0,93) adalah perkiraan kasar yang menurut hakim meta sendiri tidak ada di `results/`. Yang dipakai adalah PA, yang dihasilkan skrip yang di-*commit*. Hasilnya sejalan dengan perkiraan itu: tanpa galat label PA memberi 0,110–0,121 (hakim meta 0,104–0,123), dan setelah atenuasi MDE80 skala benar 0,129–0,141 pada κ 0,45 dengan 300 teks sah, di dalam rentang "realistis" hakim meta sekitar 0,10–0,15 (§8).
- Hakim meta menulis MANIFEST 35 entri. Setelah PA ditambahkan, MANIFEST berisi 37 entri (§2.2).

**Yang ditolak hakim meta** (`rejected_findings`, 8 butir):
1. Putusan keseluruhan NO-GO dari peninjau NO-GO. Kritik atas analogi P13 diterima, tetapi P06 menunjukkan bentuk kontribusi C2 dapat terbit.
2. "G3 hanya sebagian, jadi REVISE tidak tersedia". G3 tidak dapat menuntut pengukuran Fase 1 lebih dulu.
3. "L1/L2 tidak perlu dikerjakan karena C1 NO-GO". Ditolak sebagian: L1/L2 murah dan mendukung bab replikasi C1 serta pivot D, tetapi bukan syarat G0b untuk inti C2; KEP §6 memberlakukan hal yang sama untuk inti C4.
4. C4 sebagai inti. Pilihan inti adalah keputusan pengguna (RV7(b)); cacat strukturalnya (C4 tanpa jalur keluar) diperbaiki dengan RV8.
5. Mengimpor kontras macro-F1 ≈ +0,058 dari skrip *scratch* peninjau. Angka itu tidak ada di `results/`; sebagai gantinya RV6 mengizinkan perhitungan ulang macro-F1 dengan skrip yang di-*commit*.
6. "Daya H1.1 0,57 salah lapor". Yang terjadi adalah kelalaian, bukan salah lapor; daya di bawah SE gabungan kini dicantumkan.
7. Catatan kode kecil (interpolasi MDE, RNG, *thread pinning*). Tidak mengubah kesimpulan; ditunda ke putaran RV3.
8. N39 dan N28h yang tidak dapat diverifikasi. Diterima sebagai masalah label; NO-GO C1 bersandar pada P01, N33 dan L084.

**Perbedaan pendapat yang tersisa** (`residual_disagreements`):
1. Apakah *reviewer* di venue sumber daya akan menerima C2 sebagai lebih dari "AbuseEval untuk EMSCAD". Belum dapat dinilai sebelum ada hasil.
2. Apakah H2.2 dapat diberi daya dengan biaya anotasi yang layak. Hakim meta memperkirakan beberapa ratus sampai lebih dari seribu teks sah. PA kini menunjukkan sekitar 1.000 teks sah pada κ 0,45 (§8). Bila anggaran RV5 tidak cukup, signifikansi C2 menyusut dan G2 dapat gagal di G0b.
3. Apakah G3 untuk C2 "lulus dengan kualifikasi" (hakim meta) atau "sebagian" (peninjau NO-GO). Bedanya hanya pada label formal, bukan pada pekerjaan yang harus dilakukan.
4. C4 atau C2 sebagai inti Fase 1. Diserahkan kepada pengguna (RV7(b)), kini dengan jalur RV8.
5. Peninjau NO-GO tetap menilai REVISE ini sebagian menunda NO-GO. Kriteria keluar yang diperketat (aturan teks penuh RV1, G4 tidak dapat dinyatakan lulus, syarat daya H2.2, tanggal batas) mengurangi risiko itu, tetapi tidak menghapusnya.
6. Gerbang κ-pilot lulus dengan peluang hanya 0,41–0,42 bila κ sebenarnya 0,5 (PS §D), dan prior manusia-manusia terdekat pada lowongan adalah 0,27 lalu 0,03. Pilot itu bisa mengakhiri jalur BTDM. Risiko ini diterima, dibatasi aturan berhenti yang dikunci, dan belum terselesaikan.

**Batas verifikasi.** Verifikasi ini mengurangi risiko hakim tunggal, tetapi tidak menggantikan G0b, yang tetap mensyaratkan peninjau independen (KEP §10). Cakupannya P01–P24, N33, N34, sampel 15 karya, dan 8 + 7 eponim metode; karya lain di adendum dan inventaris tidak diverifikasi ulang.

---

## 10. Keputusan (ringkasan; teks lengkap di [keputusan-g0.md](keputusan-g0.md))

**Keputusan: REVISE (arah ini belum boleh masuk Fase 1).**

- **Penilaian kriteria** (KEP §2): G1 orisinalitas sebagian; G2 signifikansi sebagian; G3 premis empiris lulus untuk premis C1 yang direvisi, dan untuk C2 hanya pada tingkat proksi; G4 kelayakan sebagian; G5 rancangan statistik gagal dalam spesifikasi saat ini tetapi dapat diperbaiki; G6 integritas lulus.
- **Keputusan per komponen** (KEP §3):
  - C1 sebagai kebaruan: NO-GO. C1 sebagai estimasi: REVISE (replikasi non-baru).
  - C2: REVISE, kandidat inti yang direkomendasikan hakim, bersyarat. C4 adalah inti alternatif bila pengguna memilihnya (RV7(b), RV8).
  - C3 2×2: NO-GO. H3.1: deskriptif kecuali RV3 menunjukkan MDE80 ≤ SESOI 0,10 (daya ≥ 0,8 pada SESOI; kriteria keluar RV3) dan hasil itu di-*commit* sebelum hasil H3.1 ada (KEP §6).
  - C4: ditunda. C5: NO-GO sebagai uji konfirmatori.
  - Pivot A: bukan inti. Pivot B: belum terverifikasi (cadangan). Pivot C: ditunda. Pivot D: produk sampingan yang diizinkan.
- **Revisi terbatas RV1–RV8 dan gerbang G0b** (KEP §6):
  - Aturan default: kriteria khusus inti hanya dinilai untuk inti yang dipilih di RV7(b). Satu prinsip: kegagalan yang milik satu inti hanya mengakhiri inti itu. Untuk C2: RV1, RV3(d), (e) dan (i), RV5, penolakan pilot κ di RV7(c), RV7(e), pilot κ, dan setiap syarat G1–G6 yang dinilai untuk C2 di G0b; untuk C4: penolakan pilot penulisan di RV7(c), RV8, pilot penulisan, dan setiap syarat G1–G6 yang dinilai untuk C4 di G0b. Setelah satu inti berakhir, pengguna boleh mengganti RV7(b) ke inti lain satu kali untuk seluruh arah, secara tertulis, sebelum tanggal batas yang berlaku (RV7(d), atau tanggal batas baru setelah pilot gagal), bila inti lain itu belum berakhir; kriteria inti itu lalu berlaku, dan G0b diadakan (ulang) untuknya sebelum tanggal batas itu. Kegagalan kriteria yang bukan milik satu inti (RV2, RV3(a), RV4, RV7(a) bila jawabannya "ya", RV7(b) dan RV7(d), termasuk G0b yang belum diadakan pada tanggal batas yang berlaku, yaitu RV7(d) atau, setelah pilot gagal, tanggal batas baru) memberi NO-GO untuk seluruh arah. Arah ini NO-GO bila tidak ada inti yang tersisa; pivot B atau D lalu dinilai. Bukan syarat G0b untuk inti mana pun: L1/L2 (RV3(b)), RV3(c), (g) dan (h) beserta baris konfirmatori C1/C3 (konfirmatori hanya bila kriteria keluar RV3-nya terpenuhi dan di-*commit* sebelum hasilnya ada; selain itu deskriptif, terlepas dari G0b), dan RV6 (wajib sebelum pivot B dinilai). RV3(f) dinilai untuk keluarga Holm inti yang dipilih sebagai bagian dari G5.
  - RV1: badan jurnal Jobu dan artikel Sun wajib terbaca pada teks penuh; dari Lee & Cho dan Wang POM paling banyak satu boleh tetap tak terbaca. Teks berbayar dibaca lewat akses perpustakaan, atau lewat salinan dari penulis atau pembelian dengan persetujuan pengguna (KEP §8). Bila syarat teks penuh ini tidak terpenuhi, atau RV1 menemukan putusan *preempts* untuk irisan EMSCAD C2, inti C2 berakhir menurut aturan default.
  - RV3(e) dan RV7(e): setelah simulasi RV3(e) dan sebelum RV5, pengguna memilih jalur H2.2: (i) sekitar 1.000 teks sah atau (ii) H2.2 deskriptif dengan G2 untuk C2 dinilai ulang di G0b; bila G2 lalu gagal, inti C2 berakhir menurut aturan default. Bila anggaran dan tenaga jalur (i) tidak dapat dikonfirmasi di RV5, pengguna mengganti pilihannya menjadi (ii) secara tertulis sebelum RV5 ditutup. Kriteria keluar menilai H2.2 pada κ 0,45, α Holm 0,025 dan, untuk sensus, ρ 0,9; bila tidak terpenuhi, H2.2 deskriptif dan jalurnya dicatat sebagai (ii). RV3(f)–(i): tingkat Holm untuk IK, daya H1.1 di bawah SE gabungan, pembatasan H1.3, dan sensitivitas galat asimetris H2.1.
  - Untuk inti C2: G4 tetap sebagian setelah RV5 (untuk inti C4, G4 dinilai di RV8), karena κ nyata hanya dapat diketahui di pilot κ. G0b tidak dapat menyatakan G4 lulus. G2, G3 dan G6 tidak boleh dinilai gagal untuk inti yang dipilih; bila salah satunya gagal, inti itu berakhir menurut aturan default.
  - Bila jawaban pengguna untuk RV7(a) adalah "ya, kebaruan metodologis dituntut", hasilnya NO-GO. RV7(a) dan RV7(c) (persetujuan pilot untuk inti yang dipilih beserta tanggal batas pilot, dihitung sejak G0b lulus; bila pilot ditolak sebelum G0b, inti itu berakhir, dan penolakan setelah G0b dihitung sebagai pilot gagal) dicatat tertulis sebelum G0b, bersama catatan pasca-pilot. Ketiganya prasyarat G0b: tanpa itu G0b tidak diadakan, dan tanggal batas yang berlaku tetap berjalan. Setelah peralihan inti, RV7(c) dan catatan pasca-pilot dibuat ulang untuk inti baru.
  - RV7(b) dan RV7(d), sebelum RV1: pengguna memilih inti (C2 atau C4) dan menetapkan tanggal batas G0b. Bila G0b belum diadakan pada tanggal itu, NO-GO berlaku. Tanggal itu hanya boleh diundur satu kali, dengan keputusan tertulis beserta alasannya sebelum tanggal lama lewat; tanpa tanggal tertulis, RV7 tidak terpenuhi. Peralihan inti setelah satu inti berakhir mengikuti aturan default di atas.
  - RV8 (hanya bila RV7(b) = C4): penilaian G1–G6 untuk C4 tanpa penulisan item (L085 dan L094 wajib terbaca pada teks penuh; *preempts* menggagalkan G1 untuk C4; G2–G4 tidak boleh bernilai gagal), perbaikan H4.1, dan protokol penulisan di atas kertas dengan aturan henti pilot penulisan yang dikunci sebelum G0b.
  - Lulus G0b hanya mengizinkan pilot κ (inti C2, gerbang κ-pilot) atau pilot penulisan kecil (inti C4, RV8).
  - Bila pilot gagal (gerbang κ-pilot untuk C2, KEP RV5; aturan henti pilot penulisan untuk C4, KEP RV8): inti itu berakhir. Peralihan ke inti lain hanya tersedia bila inti lain belum berakhir dan peralihan satu kali belum dipakai. Pilot tanpa hasil pada tanggal batas pilot (dihitung sejak G0b lulus) dihitung gagal, begitu pula penolakan pilot setelah G0b. Catatan pasca-pilot (beralih atau tidak, dengan lama tanggal batas baru; atau "peralihan tidak tersedia") dibuat sebelum G0b sebagai prasyarat G0b. Tanggal batas baru dihitung dari saat pilot gagal dan mengikuti aturan RV7(d) (diundur paling banyak satu kali); kriteria inti baru serta G0b untuknya wajib sebelum tanggal itu, dan bila tidak, NO-GO saat tanggal itu lewat. Bila tidak beralih, atau peralihan tidak tersedia, NO-GO berlaku saat pilot gagal, dan pivot B atau D dinilai. Bab replikasi C1 dan pivot D tetap diizinkan sebagai produk sampingan non-baru dalam semua kasus (KEP §3).
  - Waktu, MANIFEST dan kasus yang tidak diatur (KEP §6): G0b diadakan pada tanggal putusan tertulis peninjau, sebelum tanggal batas yang berlaku; mengganti RV7(b) sebelum inti berakhir memakai peralihan satu kali; penarikan persetujuan RV7(c) sebelum G0b lulus adalah penolakan, dan setelahnya pilot gagal; bila inti baru berakhir sebelum tanggal batas baru, NO-GO saat itu; keluaran khusus inti (berkas `results/` dari kriteria milik satu inti, termasuk RV3(f)) yang tidak tercantum di MANIFEST atau hash-nya tidak cocok adalah kegagalan inti itu, bukan RV4; aturan yang bertentangan mengikuti butir KEP §6 yang khusus, dan selain itu, serta untuk situasi yang tidak diatur, berlaku tafsiran yang lebih cepat menuju NO-GO. Bila ringkasan ini berbeda dari KEP §6, KEP §6 yang berlaku.
- **Setelah verifikasi adversarial independen** (§9.5; KEP §11): keputusan tetap REVISE dengan default NO-GO. Jalur C2 menjadi lebih berat: H2.2 butuh sekitar 1.000 teks sah atau turun menjadi deskriptif.

---

## 11. Keterbatasan

- **Cakupan pencarian** (KEP §10; MPA §(d)): lihat §3.4. Verifikasi hakim sendiri terbatas pada abstrak P01 dan PDF P06. Karya ADD3 lain dipakai menurut tingkat baca yang tercatat.
- **Cakupan verifikasi ulang independen** (§9.5): P01–P24, N33, N34 dan sampel sistematis 15 karya adendum bagian 1–2. Hasilnya 0 galat bibliografis berat pada 13 karya sampel non-GitHub yang dapat diperiksa. Repositori GitHub dalam sampel (N28h, N39) tidak dapat diverifikasi ulang karena HTTP 403. Karya lain di inventaris dan adendum tidak diperiksa ulang.
- **Praspesifikasi tidak buta.**
  - Rencana R2 tidak buta (R4 §5).
  - Kriteria G0 ditetapkan setelah hasil Fase 0 diketahui (KEP §1).
  - Kurva PS §A2 dan potongan s < 0,3 dipilih post hoc.
  - Probe NEXT-NEAREST eksploratif.
- **Satu keluarga model, tanpa GPU** (ENV). Perilaku encoder dan perilaku terhadap parafrasa tidak diketahui. Label bukti di PS disimulasikan, dan SE klaster NEXT-NEAREST diskalakan (PS §B, *Assumptions*).
- **Interval.** Interval NB hanya mencakup pembagian ulang tingkat baris. Bootstrap klaster global menahan model tetap (§6.6).
- **Data.**
  - EMSCAD hanya diverifikasi terhadap rilis Kaggle (DP).
  - EMSCAD berisi iklan 2012–2014 tanpa tanggal, sehingga tidak ada split temporal (R2 §11).
  - Ada struktur angkatan `job_id` (RP35).
  - Label Naude tanpa lisensi dan tanpa kesepakatan (R5 §8).
  - Lisensi Mafindo hanya berupa tag dari pengunggah (KEP §2 G4).
- **Ketergantungan layanan hidup.** RP49 bergantung pada `datasets-server` Hugging Face (R4 §7 butir 5). `r2_rerun_check.json` tidak diregenerasi oleh `run_all.sh` (R4 §7 butir 7); pengecualian itu didokumentasikan di komentar `run_all.sh`.
- **Reproduksi parsial pada ulang ruang-bersih.** Hanya 233 dari 2.190 unit R2, 11 dari 139 unit R3, dan 3 dari 30 partisi R5 yang dihitung ulang dari nol. Sisanya diperiksa lewat agregat (R4 §7 butir 4).
- **Hakim tunggal.** Kerangka dan kriteria disusun oleh orkestrator yang sama, sehingga tidak independen (KEP §10). Verifikasi adversarial independen (§9.5) mengurangi risiko ini, tetapi tidak menggantikan G0b.
- **Daya H2.2 dan H1.1 dari PA** memakai pendekatan normal bentuk tertutup dengan asumsi yang disebut di PA (ρ tidak diukur, lengan sah tanpa efek desain, galat label simetris, κ 0,45 interpolasi tanpa sumber). Simulasi RV3(e) belum dijalankan.
- **Sintesis ini** tidak menjalankan model, anotasi, atau panggilan LLM. Pemeriksaan tambahannya terbatas pada `git` baca saja, `sha256sum -c`, pembangunan ulang inventaris dan adendum di salinan terpisah, dan perbaikan minimal `build_addendum.py` (§4.4). Pembaruan setelah verifikasi independen juga tidak melatih model; PA hanya membaca `power_sim.json`.

---

## 12. Langkah berikutnya

Urutan mengikuti KEP §7: butir 1–11 sama dengan langkah 1–11 di sana, dan langkah 12 KEP (pilot) digabung ke butir 11. Butir yang memerlukan persetujuan eksplisit pengguna tercantum di KEP §8.

1. **Selesai.** Orkestrator meng-*commit* artefak G0: `power_sim.*`, `src/40_power_sim.py` dan MANIFEST 35 entri di `c9b9087`; KEP, REV, adendum bagian 1–3 dan keluarannya, `tools/build_addendum.py` dan dokumen v2 ini di `e6a2666`. Setelah verifikasi independen: VER di `83ec170`, koreksi data di `d0fa42b`, PA dan MANIFEST 37 entri di `055af3f` (RV4, kecuali L1/L2).
2. **RV7(b) dan RV7(d), lebih dulu:** pengguna memilih inti Fase 1, C2 atau C4 (memilih C4 memerlukan persetujuan eksplisit, KEP §8), dan menetapkan tanggal batas G0b secara tertulis, sebelum RV1. RV1, RV3(e), RV5, RV7(e) dan RV8 bergantung pada inti yang dipilih, dan tanggal batas membatasi semua langkah berikut. Kriteria keluar RV1, RV3(d), (e) dan (i), RV7(e) dan RV5 (butir 4, 6 dan 7, serta RV3(d), (e) dan (i) di butir 5) hanya dinilai untuk inti C2; RV8 (butir 10) hanya untuk inti C4. Kegagalannya hanya mengakhiri inti itu (aturan default KEP §6). RV3(b), (c), (g), (h) dan RV6 (butir 5 dan 8) bukan syarat G0b untuk inti mana pun (C2 atau C4).
3. **RV2:** draf klaim ditulis di butir ini, lalu diperbarui setelah butir 4 (batas cakupan pencarian dan putusan *partially* RV1), setelah butir 7 (untuk inti C2, status H2.2, ko-primer atau deskriptif, mengikuti jalur yang tercatat, termasuk peralihan ke (ii) di RV5 atau oleh kriteria keluar RV3) dan, untuk inti C4, setelah butir 10 (putusan RV8). Klaim dibekukan (sha256 di-*commit*) sebelum G0b (KEP §7 langkah 3). Untuk inti C4, klaim juga mengutip L065, L205, L085 dan L094 (KEP RV2); bila inti beralih, klaim diperbarui dan dibekukan lagi untuk inti baru sebelum G0b ulangnya. Pemeriksaan `grep` atas kalimat klaim harus menemukan 0 kemunculan "pertama", "first", "protokol baru", "interaksi orisinal" atau "text-decidability" (kecuali kutipan v1). **RV3(a):** selesai; label galat tipe I diperbaiki di `40_power_sim.py` dan PS (`c9b9087`) dan dikutip benar di REV §3.3.
4. **RV1:** penutupan kebaruan untuk badan jurnal Jobu, Lee & Cho, Wang POM, artikel Sun, teks penuh P01, naskah Xiao, dan repositori N67. Jobu dan Sun wajib pada teks penuh. Teks berbayar dibaca pengguna lewat akses perpustakaan; bila tidak ada akses, lewat salinan dari penulis atau pembelian, keduanya hanya dengan persetujuan pengguna (KEP §8). Bila RV1 mengakhiri inti C2, berlaku aturan default KEP §6 (peralihan inti satu kali, sebelum tanggal batas).
5. **RV3(b)–(i):**
   - bekukan prediksi L1 dengan sha256 dan *commit* margin TOST H1.3 dari (h) sebelum L1 dijalankan, lalu jalankan L1/L2 di CPU; bila hasil L1 ada sebelum hash prediksi L1 dan margin (h) di-*commit*, H1.3 deskriptif;
   - simpan skor NEXT-NEAREST per item dan hitung SE klaster langsung;
   - simulasikan ulang H3.1 dengan E berkorelasi dengan s;
   - (d) braket proksi regex/LLM untuk π0 pada dua lebar *codebook*, dengan dan tanpa bukti-karena-ketiadaan (π0 manusia baru dapat dihitung setelah anotasi);
   - (e) simulasikan daya H2.2 (sensus berbobot teks dengan ρ_E, dan desain berbobot klaster) sebagai dasar pilihan jalur pengguna di RV7(e) (butir 6);
   - (f) tetapkan tingkat IK atau aturan nilai p untuk setiap keluarga Holm;
   - (g) daya H1.1 di bawah SE gabungan sudah dihitung di PA dan dicantumkan di REV §3.1;
   - (h) batasi H1.3 konfirmatori pada kondisi yang belum dijalankan dan hitung margin TOST yang dapat dicapai;
   - (i) simulasikan H2.1 dengan galat asimetris dalam kerangka PS §C.
6. **RV7(e)**, bila RV7(b) = C2: pengguna memilih jalur H2.2, (i) sekitar 1.000 teks sah atau (ii) H2.2 deskriptif, setelah simulasi RV3(e) dan sebelum RV5.
7. **RV5:** protokol pilot κ (gerbang κ-pilot) dan *codebook* di atas kertas (150 teks fraud, satu per klaster, plus 50 teks sah; dua anotator eksternal; κ dihitung pada 150 teks fraud), karakteristik operasi untuk prevalensi bukti 0,2, aturan NO-GO terkunci, anggaran menurut jalur H2.2 yang dipilih di RV7(e), dan rencana lisensi. Belum ada pelabelan.
8. **RV6:** penilaian meja pivot B; boleh menghitung ulang macro-F1 dari keluaran R2 dengan skrip yang di-*commit*.
9. **RV7(a) dan RV7(c):** keputusan pengguna tentang tuntutan kebaruan metodologis (bila ya, NO-GO) dan persetujuan pilot untuk inti yang dipilih (pilot κ untuk C2, pilot penulisan kecil untuk C4) beserta tanggal batas pilot (dihitung sejak G0b lulus); bila pilot ditolak sebelum G0b, inti itu berakhir. Keduanya, dan catatan pasca-pilot, dicatat sebelum G0b sebagai prasyarat G0b.
10. **RV8**, hanya bila RV7(b) = C4.
11. **G0b:** tinjauan adversarial independen, dengan putusan tertulis yang tercatat sebelum tanggal batas yang berlaku (RV7(d), atau tanggal batas baru setelah pilot gagal). Bila satu inti berakhir (di butir mana pun) dan pengguna beralih ke inti lain menurut aturan default KEP §6: kriteria khusus inti itu (C2: RV1, RV3(d), (e) dan (i), RV7(e) dan RV5 di butir 4–7; C4: RV8 di butir 10), pembaruan klaim (butir 3), RV7(c) dan catatan pasca-pilot untuk inti itu (butir 9), lalu G0b (ulang) untuk inti itu, semuanya sebelum tanggal batas yang berlaku. Bila lulus, dengan persetujuan RV7(c) yang sudah tercatat, langkah berikutnya hanya pilot κ (inti C2) atau pilot penulisan kecil (inti C4). Penolakan atau penarikan pilot setelah G0b, atau pilot tanpa hasil pada tanggal batas pilot, dihitung sebagai pilot gagal. Bila pilot gagal (gerbang κ-pilot untuk C2; aturan henti pilot penulisan untuk C4): inti itu berakhir; peralihan ke inti lain hanya bila inti lain itu belum berakhir dan peralihan satu kali belum dipakai, di bawah tanggal batas baru menurut catatan pasca-pilot, dihitung dari saat pilot gagal; bila tidak, NO-GO saat pilot gagal, dan pivot B atau D dinilai. Bab replikasi C1 dan pivot D tetap diizinkan sebagai produk sampingan non-baru (KEP §6, §3).
12. **Tambahan dari sintesis ini:**
   - angka "32/32": **selesai**; salah hitung, jumlah sebenarnya saat itu 33 (§2.2);
   - id P: **selesai**; tetap dipakai, dan `build_addendum.py` menerima id P dan M (§4.4; KEP RV4);
   - `matriks-prior-art.md`: beberapa paragraf disunting di `d0fa42b`, tetapi penyeragaman sitasi pendek di tabel MD dengan CSV masih terbuka (§4.4).
