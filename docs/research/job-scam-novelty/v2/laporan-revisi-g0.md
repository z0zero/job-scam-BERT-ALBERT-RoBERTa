# Laporan Revisi Gerbang G0: Arah Penelitian Deteksi Lowongan Kerja Palsu (v2)

Tanggal: 18 Desember 2026. Cabang: `research/job-scam-novelty`. Dokumen ini merangkum Fase 0 (gerbang G0) dan menautkan setiap angka ke berkas sumbernya. Dokumen ini tidak mengubah berkas v1, aplikasi, atau berkas hasil Fase 0, dan tidak mengubah keputusan hakim.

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
| REC | `docs/research/job-scam-novelty/v2/data/g0-agent-records/` (mis. REC `read_naude.json`) |
| V1R | `docs/research/job-scam-novelty/v2/data/v1-review-records.json` |
| R1 | `research/phase0/results/pilot_reproduction.md` |
| R2, R2-plan | `research/phase0/results/controlled_experiment.md`, `controlled_experiment_plan.md` |
| R3 | `research/phase0/results/reviewer_probes.md` (nomor RP) |
| R4 | `research/phase0/results/replication_report.md` |
| R5 | `research/phase0/results/naude_types.md` |
| PS | `research/phase0/results/power_sim.md` dan `power_sim.json` (R6) |
| P0R | `research/phase0/README.md` |
| ENV, DP, MAN | `research/phase0/results/environment.json`, `data_provenance.json`, `MANIFEST.sha256` |
| V1-README, V1-01, V1-02, V1-03 | `docs/research/job-scam-novelty/README.md`, `01-tinjauan-literatur.md`, `02-evaluasi-kandidat-novelty.md`, `03-rancangan-penelitian.md` |

---

## 1. Ringkasan eksekutif

**Keputusan G0: REVISE, dengan pemicu NO-GO yang keras** (KEP, paragraf pembuka dan §6). Sebelum Fase 1, revisi terbatas tanpa anotasi, tanpa pelatihan Transformer dan tanpa biaya harus memenuhi kriteria keluar G0b. Bila tidak terpenuhi, putusannya otomatis NO-GO. Bila tujuan tesis atau publikasi menuntut kebaruan metodologis, putusan G0b adalah NO-GO (KEP §6, RV7).

Temuan utama:

1. **Premis empiris C1 terverifikasi dan tereproduksi, tetapi C1 bukan kebaruan.**
   - Kontras primer (CONTROL-R − PURGED pada ambang 0,8, TF-IDF kata 1–2 gram + LinearSVC) adalah +0,0757 AP, NB 95% [+0,0547; +0,0967], positif di 30 dari 30 partisi. Recall pada FPR 1% +0,1095 [+0,0757; +0,1434] (R2 §1).
   - Implementasi independen memberi +0,0749 [+0,0539; +0,0959] (R4 §2).
   - **Sekitar separuh kontras itu adalah ketergantungan generik pada data latih yang mirip TEST:** +0,034 AP. Komponen spesifik near-duplicate +0,041 [+0,013; +0,069] (R4 §3). Dengan SE gabungan, IK komponen spesifik memuat 0: [−0,021; +0,103] (PS §B, tabel dekomposisi).
   - Desain C1 (test tetap, dua lengan latih berukuran dan berkomposisi kelas sama) sudah terbit dengan telaah sejawat untuk spam SMS (P01; KEP H1). Efek pada EMSCAD sudah dilaporkan karya lain (KEP §3; MPA §(c) C1).
2. **C2 adalah satu-satunya kandidat inti, dan bersyarat.** C2 adalah koding manusia ganda, independen dan buta atas BTDM pada fraud EMSCAD, dengan kategori "tidak ada bukti tekstual" dan koding posting sah untuk spesifisitas (H2.2).
   - Konstruknya sudah terbit di domain lain: bukti permukaan eksplisit/implisit pada bahasa abusif (P06) dan isyarat yang dikode buta pada phishing (P13).
   - Pada lowongan sudah ada tipologi fraud EMSCAD oleh manusia (Naude), *red flag* pada pesan rekruter BBB (SCAMBENCH), dan penjelasan manusia pada lowongan Vietnam (ViReCAX). Semuanya memotong C2 sebagian (§3).
   - Kesepakatan anotator untuk konstruk ini belum ada buktinya (KEP §2 G4).
3. **C3 (interaksi bukti × near-duplicate × recall) NO-GO.** Recall item terekspos sudah di plafon 0,991 (PS §A3). MDE80 interaksi 0,179–0,197 bahkan dengan label sempurna (KEP §3; PS §E). **C4 ditunda. C5 NO-GO sebagai uji konfirmatori** (KEP §3).
4. **Integritas lulus** (KEP §2 G6).
   - R1: 415 nilai JSON pilot v1, 404 eksak, 11 dalam toleransi, 0 *mismatch* (R1 *Summary*).
   - R3: 99 klaim penelaah v1, 80 REPRODUCED, 9 SENSITIVE, 10 NOT-REPRODUCIBLE (R3, baris status).
   - R4: ulang ruang-bersih identik byte demi byte untuk 27 berkas (R4 §1).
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
| Status cabang | `HEAD` lokal = `origin/research/job-scam-novelty` = `dbe8397…f056`. | V |
| Artefak G0 yang belum di-*commit* | KEP, REV, `power_sim.{json,md}`, `src/40_power_sim.py`, adendum bagian 1–3 dan keluarannya, `tools/build_addendum.py`; perubahan pada `matriks-prior-art.csv`, `research/phase0/README.md` dan `run_all.sh` (`git status`). Orkestrator yang meng-*commit* (KEP §7 butir 1). | V |

### 2.2 Pemeriksaan integritas sebelum hasil dipakai ulang

- **Dataset.** CSV EMSCAD (Kaggle) dikunci dengan sha256 `59253295…5e62bf60`, 50.061.601 byte, 17.880 × 18, 866 fraud. Nilai ini diperiksa setiap kali skrip memuat data (P0R "Data provenance").
  - Sembilan salinan dari tiga host cocok; satu salinan GitHub hanya berbeda akhir baris, dengan sel yang identik setelah *parsing*.
  - MD5 arsip zip Kaggle cocok (`720b8717…8031`; P0R "Data provenance"; DP).
  - **Belum diverifikasi terhadap berkas asli University of the Aegean.** Sertifikat HTTPS host tidak cocok, dan Wayback Machine tidak terjangkau (P0R "Data provenance"; R4 §7 butir 6).
- **MANIFEST.**
  - Catatan orkestrator: "32/32 berkas terverifikasi" (O).
  - Pemeriksaan hakim (KEP H4) dan pemeriksaan ulang 2026-12-18 (V): MAN berisi **33** entri, semuanya OK.
  - `results/` memuat 36 berkas: 33 entri, `MANIFEST.sha256` sendiri, serta `power_sim.json` dan `power_sim.md` yang **tidak tercantum**.
  - MAN pada commit `dbe8397` juga berisi 33 baris (V). Angka "32" belum dapat dijelaskan dari berkas dan dicatat sebagai pertanyaan terbuka.
- **Urutan rencana R2.** Waktu berkas `controlled_experiment_plan.md` (07:00:33 UTC) mendahului unit model R2 pertama (07:14:07 UTC) (O; R4 §5 menyebut waktu rencana 2026-12-18 07:00). Ini hanya menunjukkan bahwa rencana mendahului putaran R2 sendiri. **Rencana itu tidak buta** (§6.5).
- **R4 ulang ruang-bersih.** 27 berkas hasil identik byte demi byte. Satu-satunya selisih adalah *kernel build string* di `environment.json` (`6.18.44-fc-v2771` lawan `-v2836`). Implementasi independen cocok dengan FULL/PURGED pada 30 partisi, dengan selisih maksimum 5e-7 (R4 §1–2).
- **Data pihak ketiga per baris tidak masuk `results/`.** Pemetaan Naude per baris dan baris Mafindo tetap di `data/` dan `artifacts/` yang di-*ignore* git (P0R "Exploratory: Naude"; R5 §8 butir 6) (O, sesuai dokumentasi).
- **v1 dan aplikasi tidak berubah.** `git diff 22e6c82` atas berkas v1, `app.py`, `src/`, `tests/` dan *notebook* kosong (V).
- **Lingkungan.** CPython 3.13.18; numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, scikit-learn 1.10.0; 4 CPU; tanpa GPU (ENV).
  - Panduan repositori menetapkan CPython 3.12 untuk aplikasi karena *wheel* Torch. Fase 0 tidak memakai Torch dan belum dijalankan ulang di 3.12 (P0R "Environment").
- **Masih terbuka** (KEP §2 G6):
  - MANIFEST belum mencakup `power_sim.*`;
  - label galat tipe I keliru di PS (REV §3.3 sudah diberi catatan satu sisi/dua sisi oleh kritikus akhir; `40_power_sim.py` belum diperbaiki);
  - RP49 bergantung pada layanan daring;
  - `r2_rerun_check.json` tidak diregenerasi oleh `run_all.sh` (R4 §7 butir 5 dan 7).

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

Karya berikut ditemukan oleh perburuan *prior art* dan panel G0. Tingkat bacanya sesuai ADD3. Hakim sendiri hanya memverifikasi P01 (abstrak OpenAlex) dan P06 (PDF) (KEP H1–H2, §10).

| Karya (ADD3/MPA) | Tingkat baca | Yang dipotong |
|---|---|---|
| P01 Li 2026, ISPDS (spam SMS) | `abstract_only`, diverifikasi hakim | Inti desain C1: satu test set tetap 2.064 pesan, dua lengan latih dengan ukuran dan jumlah per kelas identik, 5.159 pesan terdedup, koreksi untuk 18 perbandingan. Efek primer nol setelah koreksi (ADD3 P01; KEP H1). Teks penuh belum dibaca, jadi belum diketahui apakah P01 juga membuang near-duplicate dari item uji (KEP §4 butir 1). |
| P05 Mayilvahanan dkk. 2024, ICLR | `abstract_only` | Kontrol yang dipadankan kemiripan (*similarity-matched pruning*), yaitu bentuk revisi C1 dengan NEXT-NEAREST atau L1/L2 (ADD3 P05). |
| P04 Kambhatla dkk. 2023, Findings ACL; P16 Opitz 2023 | `partial_full_text` | Pengamatan bahwa *lookup* 1-NN hampir menyamai pengklasifikasi sudah terbit sebagai fenomena umum (ADD3 P04, P16). |
| P06 Caselli dkk. 2020, LREC | `partial_full_text`, diverifikasi hakim | Konstruk "ada/tidaknya bukti permukaan" dengan multi-anotator (bahasa abusif). Kappa 0,61 berasal dari anotator yang juga penulis, putaran pertama. Tabel 7 adalah klasifikasi tiga kelas, bukan kinerja detektor menurut kelas bukti (KEP §4 butir 2). |
| P08 Wiegand dkk. 2019, NAACL | `partial_full_text` | Struktur C3 pada tingkat dataset (abuse implisit/eksplisit dan bias data) (ADD3 P08). |
| P10 Ott dkk. 2011, ACL | `partial_full_text` | Juri manusia mendekati tebakan (Fleiss kappa antarjuri 0,11), sementara pengklasifikasi hampir 90% akurat. Ketiadaan BTDM tidak berarti tidak ada sinyal yang dapat dipakai mesin (ADD3 P10). |
| P13 Bustio-Martínez dkk. 2026, *Data in Brief* (SpaPhish) | `abstract_only` | Anotasi *triple-blind* ada/tidaknya isyarat pada pesan phishing **dan** pesan sah (ADD3 P13). |
| P22 bangla-sms-fraud-reeval (GitHub) | `code_or_data_archive_only` | *Cluster bootstrap* atas grup near-duplicate untuk IK selisih model (ADD3 P22). |
| N33, N34 (grey); L084 (telaah sejawat), L209, L253, N39 | sesuai MPA | Efek near-duplicate pada EMSCAD sudah dilaporkan (KEP §3; MPA §(c) C1). |
| L165, L232 | sesuai MPA | Sebagian struktur C3 (KEP §2 G1; MPA §(c) C3). |

### 3.3 Status per klaim

| Klaim | MPA (sebelum panel) | Setelah panel dan hakim (KEP §2–3) |
|---|---|---|
| C1 | Tidak ada *pre-emption* penuh; 14 karya memotong sebagian; bukti ketiadaan lemah. | NO-GO sebagai kontribusi orisinal (P01, P05, N33, N34, L084, L209, L253, N39). Dipertahankan sebagai replikasi non-baru. |
| C2 | 10 karya memotong sebagian; bukti ketiadaan lemah. | Kandidat inti satu-satunya, bersyarat. Kebaruannya hanya pada objek (lowongan/EMSCAD). |
| C3 | 4 karya, satu sumbu masing-masing; "hidup". | NO-GO: struktur sudah ada (P08; L165; sebagian P06), dan interaksinya tidak teridentifikasi di plafon. |
| C4 | 5 karya di luar lowongan; transfer domain. | Ditunda. |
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
- **Sampel acak** 30 dari 280 karya `confirmed`, diurutkan menurut `sha256("20261217|<pengenal>")`: 0 galat substantif, 1 selisih kecil (L029). Batas atas satu sisi 95% laju galat substantif sekitar 9,5%. Sampel ini tidak membuktikan bahwa seluruh entri bebas galat.
- Pemeriksaan otomatis 257 karya ber-DOI/arXiv terhadap OpenAlex dan API arXiv: tidak ada judul atau penulis pertama yang tidak cocok. Ada 18 selisih tahun yang dijelaskan.
- `tools/build_inventory.py`, dijalankan di salinan terpisah pada 2026-12-18, menghasilkan CSV dan MD yang identik byte demi byte dengan berkas repositori (sha256 CSV `0375a391…5baa`, MD `a166b66b…f790`).

### 4.4 Adendum G0 (ADD) dan perbaikan skrip

- **Total adendum** (ADD "Cakupan", "Ringkasan"):
  - 68 baris N matriks (N01–N68), dipecah menjadi 92 karya.
  - 26 karya di luar matriks: P01–P24 dari panel *prior-art killer*, serta X01 (tesis BRAC prekursor Jobu) dan X02 (paket replikasi Sun).
  - **117 karya masuk; 1 ditolak sebagai duplikat** (N28e = L234).
- **Status × kedalaman baca.**
  - confirmed 98: full 3, partial 41, abstrak 29, metadata 12, arsip kode/data 13.
  - corrected 18: 1, 2, 14, 1, 0.
  - not_found 1: N19, partial.
  - Total per kedalaman: full 4, partial 44, abstrak 43, metadata 13, arsip kode/data 13.
- **Jenis sumber dan telaah sejawat.** Jurnal 26, konferensi 31, *workshop* 4, pracetak 16, tesis 3, kartu dataset/model 18, repositori kode 18, lainnya 1. Telaah sejawat: yes 44, no 54, unclear 19.
- **Peringatan, bukan penolakan:** judul ternormalisasi N28f sama dengan L232, dan N63 sama dengan L202 (ADD "Duplikat yang ditolak"). Keduanya perlu diperiksa manual.
- **Perbaikan skrip (pembaruan atas KEP §5.2 R-b).**
  - KEP mencatat bahwa ADD3 belum dapat dibangun karena `build_addendum.py` hanya menerima id N/X. Pada sintesis ini, menjalankan skrip atas bagian 1–3 memang gagal: 48 galat, dua per karya P01–P24 ("matrix_id=None bukan id N" dan "matrix_id None tidak ada di matriks").
  - Perbaikannya minimal: fungsi `is_extra` kini menerima pola `[XP]\d{2,}`. Teks "Tujuan" dan "Cakupan" di keluaran menjelaskan id P, dan pesan galat menyebut "X/P".
  - sha256 skrip berubah dari `e724c694…e14f2` menjadi `6b4e08c4…73cf3`. Salinan cadangan versi lama disimpan di *scratchpad* sesi.
  - Hasilnya, skrip dijalankan dua kali (tanpa opsi dan dengan `--strict`), keduanya keluar dengan kode 0. Keluaran identik: CSV `297dd5bb…bbf3b`, MD `fb9b1a5b…2d3d`.
  - **Penyimpangan dari RV4** (KEP §6: "Petakan id P → X di ADD3"): id P dipertahankan karena KEP dan laporan panel merujuk P01–P24 di seluruh teks. Mengganti nama akan memutus jejak rujukan. Kriteria keluar RV4 untuk `--strict` (kode keluar 0) terpenuhi.
  - Regenerasi MANIFEST yang mencakup `power_sim.*` **masih terbuka**.
- **Koreksi sel matriks.** Adendum bagian 2 mengoreksi 19 sel di `matriks-prior-art.csv` (18 baris; sitasi bibliografis dan satu `doi_or_url` N09). Kolom putusan C1–C5 tidak diubah (ADD "Koreksi pada matriks prior-art"). `matriks-prior-art.md` tidak dibangun ulang, sehingga sitasi pendek lama masih muncul di tabel MD.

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
- **Dengan SE gabungan,** MDE80 naik menjadi 0,068 AP untuk kontras bersih dan 0,089 AP untuk komponen spesifik (PS §B; REV §0 butir 1).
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
- **C1** menjadi H1.1 (konfirmatori hanya untuk encoder atau dataset baru, dibekukan sebelum dijalankan), H1.2 (estimasi EMSCAD-linear dengan IK NB dan IK gabungan), dan H1.3 (prediksi invariansi, bersyarat eksperimen L1) (REV §3.1).
- **C2** menjadi H2.1 (prevalensi π0) dan H2.2 (spesifisitas, yaitu BTDM pada posting sah); keduanya bersyarat gerbang G1 (REV §3.2).
- **Kendala utama C2 adalah kesepakatan, bukan jumlah butir.** Pada κ 0,27–0,31, π0 bias sampai sekitar ±0,05 ke arah 0,5, dan bias itu tidak turun dengan menambah butir (REV §0 butir 3; PS §C).
- **Gerbang G1 revisi:** batas bawah satu sisi 95% κ ≥ 0,40. Dengan n = 150, gerbang lulus dengan peluang 0,41–0,42 bila κ sebenarnya 0,5, dan paling tinggi 0,06 bila κ 0,4 (PS §D; KEP §2 G4). Aturan v1 κ̂ ≥ 0,6 seperti lempar koin pada κ 0,6: 0,48–0,51 (PS §D; KEP §5.1 F3).
- **C3.** H3.1 menjadi satu-satunya uji konfirmatori C3; H3.2 dan H3.P eksploratif (REV §3.3). MDE80 H3.1 0,17–0,28 menurut κ (REV §0 butir 4; PS §E).
- **C4 dan C5.** H4.1, H4.2 dan H5.1; tidak dapat diuji di Fase 0 (REV §3.4–3.5).
- **Eksperimen L1/L2** (REV §3.7) dispesifikasikan tetapi **belum dijalankan**.

**Koreksi hakim atas REV/PS** (KEP §2 G5, §4, §6 RV3):

1. **H1.1 (NEXT-NEAREST − PURGED) tidak diagnostik.** Kedua himpunan baris yang dihapus berbeda kemiripannya, sehingga efek positif sudah terprediksi dari ketergantungan bertingkat. H1.1 diturunkan menjadi estimasi.
2. **Daya H1.3 belum dihitung**; REV §4 masih memuat [BELUM].
3. **H3.1** punya MDE80 0,172–0,281, jauh di atas SESOI 0,10. Strata rendahnya terkonfon kemiripan sisa: recall 0,411 / 0,800 / 0,933 pada bin s [0; 0,1), [0,1; 0,2) dan [0,2; 0,3) (PS §A2). H3.1 turun menjadi deskriptif kecuali RV3 menunjukkan daya ≥ 0,8.
4. **Label galat tipe I keliru.** Angka 0,014–0,046 (PS §E; REV §3.3) adalah laju satu sisi. Laju dua sisi menurut pemeriksaan hakim (KEP H3; `power_sim.json` `E.main`): H3.1 rata-rata 0,054, maksimum 0,078; H3.P 0,078 / 0,108; H3.2 0,091 / 0,148; interaksi 0,054 / 0,076. Labelnya belum diperbaiki di PS maupun REV (RV3(a)).
5. **REV §0 "C1: GO sebagai estimasi"** dibaca hakim sebagai "boleh dilaporkan sebagai replikasi non-baru", bukan GO untuk kontribusi (KEP §9).

**Asumsi tenaga** (REV §5, belum diukur): pilot G1 sekitar 13–27 jam, anotasi utama sekitar 68–135 jam, keduanya ditambah adjudikasi. Penulisan varian C4 sekitar 100–150 jam.

---

## 9. Hasil telaah adversarial

### 9.1 Pokok per lensa

Laporan keempat lensa diteruskan orkestrator ke hakim dan sintesis ini; laporan itu tidak tersimpan sebagai berkas di repositori. Penimbangan hakim tercatat di KEP §4 dan §9. Angka lensa yang tidak tereproduksi di `results/` atau tidak berasal dari sumber primer yang dikutip **tidak dipakai** (KEP §4 butir 5).

- ***Prior-art killer*** (rekomendasi REVISE; NO-GO bila kebaruan metodologis dituntut):
  - C1 inkremental: P01, N33, N34, dan karya EMSCAD di MPA §(c) C1. Revisi C1 pun sudah punya preseden: P05 untuk kontrol yang dipadankan kemiripan dan P22 untuk *cluster bootstrap*.
  - C2 sempit tetapi orisinal (P06, P13; P10 sebagai bantahan konstruk).
  - C3 inkremental (P08; P06 Tabel 7).
  - Temuan 1-NN sudah terbit sebagai fenomena (P04, P16). M4 tetap mengikuti M1 juga pada PURGED (0,8340 lawan 0,8529; R2 §5).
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
  - Label galat tipe I keliru (O2; diverifikasi KEP H3).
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
| F3 "text-decidability" sebagai konstruk pusat; Modul A/B | **Terbantah** (konstruk); **melemah** (modul) | Konstruk sudah ada sejak P06; P10. Aturan H2 v1 hampir tidak dapat lulus: P(terdukung) 0,000 / 0,097 / 0,828 pada κ 0,27 / 0,45 / 0,6 (PS §C). |
| F4 R-a sampai R-f | **Melemah** | Pencarian R-a melewatkan P01, P04, P05, P06, P08 dan P13. R-e3 masih melebih-lebihkan spesifisitas. |
| F5 kesimpulan agen *prior art* | **Melemah** | "Tidak ada *pre-emption* penuh" hanya untuk klaim yang dibatasi ke EMSCAD. Angka "10–15%" dibuang. |
| F6 rencana R2 konfirmatori; pemeriksaan ketahanan sebagai konfirmasi independen | **Ditegakkan (koreksi R4 berlaku)** | Rencana tidak buta; variasi ketahanan berbagi partisi; EQUALISED adalah kontras primer dengan satu *draw* (R4 §5–6). |

### 9.3 Di mana lensa berbeda pendapat (KEP §9)

| Isu | Posisi lensa | Penimbangan hakim |
|---|---|---|
| Putusan keseluruhan | Keempatnya REVISE; *prior-art killer* menambah syarat NO-GO. | Syarat itu diadopsi sebagai pemicu RV7(a). |
| Calon inti | *Steelman*: S*. Signifikansi: catatan "membaca skor EMSCAD". *Prior-art killer* dan validitas: C2. | C2 dipilih, karena hanya C2 yang tidak dinilai inkremental oleh lensa mana pun. S* dan catatan EMSCAD diizinkan sebagai bab non-baru (pivot A, D). |
| F2 | Dua lensa: ditegakkan. Dua lensa: melemah. | Sebagian ditegakkan; pilihan pusat C2 atau C4 diserahkan kepada pengguna. |
| Kelayakan C2 | Validitas: prior κ 0,03–0,31. *Prior-art killer*: P06 κ 0,61. | Kedua prior lemah. Yang dipakai adalah gerbang pilot dengan NO-GO terkunci (RV5). |
| P06 dan C3 | *Prior-art killer*: Tabel 7 = kinerja detektor menurut kelas bukti. | Dikoreksi (tiga kelas). NO-GO C3 tetap atas dasar P08 dan plafon. |
| EMSCAD | Signifikansi: tidak mewakili penipuan masa kini. | Diterima sebagai batas eksternal; tidak menggagalkan G2 untuk C2. |

### 9.4 Catatan sintesis

Di titik-titik berikut, bukti di berkas lebih kuat atau berbeda dari klaim panel maupun dokumen G0:

- **Kebaruan NEXT-NEAREST.** "NEXT-NEAREST tidak ditemukan di tempat lain" (*steelman*) adalah pernyataan pencarian. Bentuk kontrol yang dipadankan kemiripan sudah terbit (P05), sehingga kebaruan NEXT-NEAREST paling jauh berupa transfer domain.
- **P06 sebagai prior κ.** κ 0,61 dari *prior-art killer* bukan prior yang sah untuk anotator eksternal yang buta (KEP §4 butir 2).
- **Angka 32 di catatan orkestrator** tidak cocok dengan berkas: MANIFEST berisi 33 entri (§2.2).
- **R-b.** KEP §5.2 menyatakan ADD3 belum dapat dibangun. Setelah perbaikan skrip, ADD3 kini dapat dibangun (§4.4), tetapi kriteria RV4 lainnya (regenerasi MANIFEST, keluaran L1/L2, `16_r2_rerun_check.py`) belum terpenuhi. Pembaruan status ini **tidak mengubah keputusan**.

---

## 10. Keputusan (ringkasan; teks lengkap di [keputusan-g0.md](keputusan-g0.md))

**Keputusan: REVISE (arah ini belum boleh masuk Fase 1).**

- **Penilaian kriteria** (KEP §2): G1 orisinalitas sebagian; G2 signifikansi sebagian; G3 premis empiris lulus; G4 kelayakan sebagian; G5 rancangan statistik gagal dalam spesifikasi saat ini tetapi dapat diperbaiki; G6 integritas lulus.
- **Keputusan per komponen** (KEP §3):
  - C1 sebagai kebaruan: NO-GO. C1 sebagai estimasi: REVISE (replikasi non-baru).
  - C2: REVISE, kandidat inti satu-satunya, bersyarat.
  - C3 2×2: NO-GO. H3.1: deskriptif kecuali daya ≥ 0,8.
  - C4: ditunda. C5: NO-GO sebagai uji konfirmatori.
  - Pivot A: bukan inti. Pivot B: belum terverifikasi (cadangan). Pivot C: ditunda. Pivot D: produk sampingan yang diizinkan.
- **Revisi terbatas RV1–RV7 dan gerbang G0b** (KEP §6):
  - Aturan bawaan: bila satu kriteria keluar wajib tidak terpenuhi, putusan G0b adalah NO-GO.
  - Bila RV1 menemukan putusan *preempts* untuk irisan EMSCAD C2, hasilnya NO-GO.
  - Bila jawaban pengguna untuk RV7(a) adalah "ya, kebaruan metodologis dituntut", hasilnya NO-GO.
  - Lulus G0b hanya mengizinkan pilot G1.

---

## 11. Keterbatasan

- **Cakupan pencarian** (KEP §10; MPA §(d)): lihat §3.4. Verifikasi hakim sendiri terbatas pada abstrak P01 dan PDF P06. Karya ADD3 lain dipakai menurut tingkat baca yang tercatat.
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
- **Ketergantungan layanan hidup.** RP49 bergantung pada `datasets-server` Hugging Face (R4 §7 butir 5). `r2_rerun_check.json` tidak diregenerasi oleh `run_all.sh` (R4 §7 butir 7).
- **Reproduksi parsial pada ulang ruang-bersih.** Hanya 233 dari 2.190 unit R2, 11 dari 139 unit R3, dan 3 dari 30 partisi R5 yang dihitung ulang dari nol. Sisanya diperiksa lewat agregat (R4 §7 butir 4).
- **Hakim tunggal.** Kerangka dan kriteria disusun oleh orkestrator yang sama, sehingga tidak independen (KEP §10). Laporan lensa panel tidak tersimpan sebagai berkas repositori (§9.1).
- **Sintesis ini** tidak menjalankan model, anotasi, atau panggilan LLM. Pemeriksaan tambahannya terbatas pada `git` baca saja, `sha256sum -c`, pembangunan ulang inventaris dan adendum di salinan terpisah, dan perbaikan minimal `build_addendum.py` (§4.4).

---

## 12. Langkah berikutnya

Urutan mengikuti KEP §7. Butir yang memerlukan persetujuan eksplisit pengguna tercantum di KEP §8.

1. **Orkestrator** meng-*commit* artefak G0 (KEP, REV, `power_sim.*`, `src/40_power_sim.py`, adendum bagian 1–3 dan keluarannya, `tools/build_addendum.py`, keempat dokumen v2 ini) dan meregenerasi MANIFEST agar mencakup `power_sim.*` (RV4).
2. **RV2:** tulis ulang klaim. Pemeriksaan `grep` atas kalimat klaim harus menemukan 0 kemunculan "pertama", "first", "protokol baru", "interaksi orisinal" atau "text-decidability" (kecuali kutipan v1). **RV3(a):** perbaiki label galat tipe I di `40_power_sim.py` dan REV.
3. **RV1:** penutupan kebaruan untuk badan jurnal Jobu, Lee & Cho, Wang POM, artikel Sun, teks penuh P01, naskah Xiao, dan repositori N67. Teks berbayar dibaca pengguna lewat akses perpustakaan, tanpa membeli.
4. **RV3(b)–(d):**
   - bekukan prediksi L1 dengan sha256, lalu jalankan L1/L2 di CPU;
   - simpan skor NEXT-NEAREST per item dan hitung SE klaster langsung;
   - simulasikan ulang H3.1 dengan E berkorelasi dengan s;
   - hitung π0 untuk sekurang-kurangnya dua lebar *codebook*.
5. **RV5:** protokol pilot G1 dan *codebook* di atas kertas (150 teks fraud, satu per klaster, plus 50 teks sah; dua anotator eksternal), aturan NO-GO terkunci, dan rencana lisensi. Belum ada pelabelan.
6. **RV6:** penilaian meja pivot B. **RV7:** keputusan pengguna tentang kebaruan metodologis, pusat C2 atau C4, dan persetujuan pilot G1.
7. **G0b:** tinjauan adversarial independen. Bila lulus dan disetujui pengguna, langkah berikutnya hanya pilot G1.
8. **Tambahan dari sintesis ini:**
   - jelaskan angka "32/32" atau perbaiki catatannya;
   - putuskan apakah id P tetap dipakai (perluasan skrip) atau dipetakan ke X sesuai teks RV4;
   - bangun ulang `matriks-prior-art.md` agar sitasinya sama dengan CSV yang sudah dikoreksi.
