# Matriks Prior Art Fase 0 (G0), versi v2

Tanggal penyusunan: 2026-12-18. Berkas data: `matriks-prior-art.csv` (107 baris, 26 kolom). Rekaman sumber: `data/g0-agent-records/` (`read_*.json`, `hunt_*.json`, `residual_A.json`, `residual_B.json`) dan `inventaris-literatur-v2.csv`.

Matriks ini hanya menilai **kebaruan** klaim C1 sampai C5. Matriks ini tidak menilai hasil eksperimen Fase 0.

## Ringkasan status per klaim

| Klaim | Pre-emption penuh ditemukan? | Karya yang memotong sebagian | Kekuatan bukti ketiadaan | Status |
|---|---|---|---|---|
| C1 near-duplicate, test tetap, kontrol seukuran, pemisahan eksak/near (EMSCAD) | Tidak | 14 karya (1 telaah sejawat: Zeng 2026; selebihnya grey atau metode dari domain lain) | telaah sejawat: sedang; grey: lemah; **keseluruhan: lemah** | Hidup hanya sebagai **konjungsi terkendali**. Setiap komponennya sudah terbit di suatu tempat. |
| C2 anotasi manusia ganda/buta atas bukti tekstual, dengan hasil "tidak ada bukti tekstual" | Tidak | 10 karya | **lemah** (tiga teks penuh yang menentukan belum terbaca) | Hidup hanya dalam bentuk sempit. "Anotasi/tipologi pertama EMSCAD" gugur. |
| C3 recall × (bukti manusia) × (near-duplicate di data latih) | Tidak | 4 karya (satu sumbu masing-masing) | **sedang**: bergantung logis pada C2, dan tidak ada karya yang memiliki label bukti manusia per item | Hidup. Satu sumbu sudah diterbitkan grey. |
| C4 set kontras tulisan tangan + kontrol tiruan benign + false-flip rate | Tidak | 5 karya (semuanya di luar posting lowongan) | **lemah** | Hidup sebagai transfer domain. Fenomena "LLM over-flag" bukan temuan baru. |
| C5 cek fakta lowongan palsu Indonesia: kepalsuan ditetapkan di luar teks | Tidak | 4 karya (metode atau analog; tidak satu pun khusus lowongan Indonesia) | **lemah** | Hidup dalam irisan sempit. Murah, dan hasilnya mungkin tidak mengejutkan. |

Tidak ada klaim yang ditandai `preempts` oleh rekaman mana pun. Ini **bukan** bukti bahwa klaim baru: alasannya ada di bagian (c) dan (d).

---

## (a) Metode penyusunan matriks dan legenda

### Sumber dan cakupan baris

1. **Satu baris per karya yang dinilai** oleh sekurang-kurangnya satu rekaman G0 terhadap C1–C5. Sumbernya 7 rekaman `read_*`, 4 rekaman `hunt_*`, dan dua rekaman residual (A: Jobu/Lee & Cho/Xiao; B: Wang/Sun plus *sweep* karya baru). Karya yang hanya disebut sebagai konteks dan tidak dinilai (misalnya Gong dkk. 2025 L026, DIFrauD L022) tidak dimasukkan.
2. **Pengecualian, satu baris:** L239 (Fraud Dataset Benchmark) dimasukkan karena putusan getSTEAV di `hunt_leakage-dedup.json` menyatakan test set tetap C1 harus diposisikan terhadap split FDB. Putusan C1 untuk baris ini (`no`) ditetapkan penyusun matriks dari `key_findings` v1, bukan oleh agen G0. Hal ini dicatat di kolom `source_record`.
3. **Deduplikasi** dilakukan menurut DOI, URL, lalu judul.
   - Karya berjudul sama digabung. Contoh: jurnal Array, preprint SSRN, dan tesis BRAC Jobu dkk. menjadi satu baris L028. Artikel Sun dkk. dan paket replikasinya menjadi satu baris L030, dengan atribusi paket yang disimpulkan.
   - Butir kelompok di residual B dipecah per karya bila tiap karya punya DOI atau URL sendiri (N48–N61, N62–N64).
   - Hanya dua baris kelompok yang tetap: N28 (sembilan entri EMSCAD yang hanya menerapkan protokol: delapan repositori GitHub dan satu model HF; model HF N28b berasal dari repositori N28d, jadi proyeknya delapan) dan N65 (salinan dan model HF tanpa isi relevan).
   - Pemeriksaan otomatis memastikan tidak ada URL ganda antarbaris.
4. **ID.** `Lnnn` adalah ID inventaris v2 bila karya itu ada di inventaris (39 baris). `Nnn` adalah ID baru untuk karya di luar inventaris (68 baris). Nomor `N` ditetapkan saat penyusunan dan tidak berurutan rapat.
5. **Literatur grey diperlakukan sebagai prior art** untuk kebaruan: repositori GitHub, kartu model/dataset HF, Zenodo, dan arXiv. Statusnya ditandai di kolom `peer_reviewed`:
   - `no` untuk grey dan preprint;
   - `unclear` untuk jurnal tingkat rendah tanpa bukti telaah, tesis, dan poster.

### Aturan penyelesaian konflik putusan

- **R1.** Rekaman yang lebih baru *dan* dengan akses lebih dalam menang. Residual A dan B lebih baru daripada semua rekaman `read_`/`hunt_`.
- **R2.** Bila tingkat aksesnya sama, diambil putusan yang **lebih konservatif bagi kebaruan**, yaitu pre-emption yang lebih kuat.
- **R3.** `n.a.` berarti rekaman tidak menilai klaim itu karena karya berada di luar lingkup klaim. `n.a.` tidak sama dengan `no`.

| Karya | Klaim | Rekaman yang bertentangan | Dipakai | Aturan |
|---|---|---|---|---|
| Jobu dkk. (L028) | C1 | `hunt_citation-graph` partially (abstrak); `read_jobu`, `hunt_leakage-dedup` cannot_tell (abstrak + probe indeks); residual A cannot_tell (teks penuh tesis prekursor) | cannot_tell | R1 |
| Jobu dkk. (L028) | C2 | `read_jobu` cannot_tell; `hunt_citation-graph` partially; residual A partially (tesis terbaca: 33 FN dikode penulis, 6 kategori kamuflase, tanpa kesepakatan) | partially | R1 |
| SCAMBENCH (L133) | C3 | `read_scambench` no (teks penuh); `hunt_human-evidence` partially (teks penuh) | partially | R2 |
| SCAMBENCH (L133) | C4 | `hunt_citation-graph` partially (abstrak); `read_scambench` no (teks penuh) | no | R1 (akses lebih dalam) |
| ViReCAX (L244) | C3 | `hunt_human-evidence` cannot_tell (README + 10 baris sampel); `read_virecax` no (seluruh arsip kode) | no | akses lebih dalam |
| Sun dkk. (L030) | C1–C4 | `read_sun` cannot_tell (abstrak); residual B: C1 no, C2 partially, C3 no, C4 no (paket replikasi) | residual B | R1 |
| Nanath & Olney (N01) | C2 | `hunt_citation-graph` no; `hunt_human-evidence` partially (keduanya teks penuh) | partially | R2 |
| Lee & Cho (N02) | C2 | `hunt_citation-graph` no; `hunt_human-evidence` partially; residual A partially (semuanya abstrak) | partially | R1/R2 |
| Gupta (N06) | C4 | `hunt_citation-graph` no; `hunt_contrast-indonesia` partially (keduanya abstrak) | partially | R2 |
| Shi dkk. 2021 (N41) | C1 | `hunt_leakage-dedup` mengutipnya hanya untuk asumsi IID; residual B mengoreksi: fake_job_postings2 = EMSCAD yang dideduplikasi eksak pada 5 kolom (15.907 baris, 689 fraud; direproduksi lokal oleh agen) | no (dengan koreksi fakta) | R1 |

### Tingkat akses (`access_level`)

Nilai yang dicatat adalah tingkat terdalam yang dicapai rekaman mana pun, termasuk klaim kedalaman baca v1 di inventaris. Nilai itu tidak pernah dinaikkan. Kosakata yang dipakai:

- `full_text`;
- `partial_full_text`;
- `code_or_data_archive_only` (kode, data, README, atau kartu terbaca; naskah tidak);
- `abstract_only`;
- `metadata_only`.

Bila sumbernya bercampur, keterangannya ditulis di sel. Contoh:

- L028: "partial_full_text (tesis prekursor terbaca penuh; badan jurnal belum terbaca)";
- L030: paket replikasi `code_or_data_archive_only`, artikel `abstract_only`;
- L032 Rahman: `full_text` menurut v1, sedangkan G0 hanya `metadata_only`.

### Legenda putusan (kolom C1–C5)

| Nilai | Arti |
|---|---|
| `preempts` | Karya sudah melakukan klaim seperti yang dirumuskan |
| `partially` | Sebagian komponen klaim, idenya, atau fenomenanya sudah terbit. Klaim harus mengutip karya itu dan dipersempit. |
| `no` | Dinilai, dan tidak memotong klaim |
| `cannot_tell` | Bagian yang menentukan belum terbaca |
| `n.a.` | Tidak dinilai, karena di luar lingkup klaim |

### Legenda fitur komponen (`yes` / `no` / `unknown`)

Nilai `yes` diberikan hanya bila karya itu sendiri melakukannya, menurut bagian yang terbaca. Nilai `unknown` dipakai bila akses tidak cukup. Nilai `no` dipakai bila bagian yang terbaca menunjukkan ketiadaan, atau bila jenis karya tidak memungkinkan fitur itu.

| Fitur | Definisi |
|---|---|
| `fixed_test_set` | Test set yang sama dipakai lintas lengan pembanding (asli vs dedup/purged), atau evaluasi sisi uji dengan model tetap |
| `purged_training` | Item latih yang mirip item uji dibuang, lalu model dilatih ulang |
| `size_matched_control` | Ada lengan pembuangan acak berukuran (dan berkomposisi kelas) sama |
| `exact_vs_near_split` | Efek atau porsi duplikat eksak dilaporkan terpisah dari near-duplicate. Juga `yes` bila hanya efek dedup-eksak yang diukur (jobsjis, iammarsaeed). |
| `near_dup_stratified_recall` | Kinerja/recall dilaporkan per keberadaan tetangga dekat di data latih |
| `human_annotation_of_fraud_text` | Manusia menilai atau mengode teks penipuan/scam. Ini mencakup penilaian awam, validasi satu penilai, dan anotasi pakar. |
| `agreement_reported` | Ada statistik kesepakatan, termasuk manusia-vs-AI (Sun dkk.) atau anotasi tumpang-tindih (Lewis dkk.) |
| `no_evidence_category` | Ada kategori "tidak ada bukti/indikator" atau "bukti tidak cukup". Contoh: hasil 0-flag LLM pada Sun dkk.; kelas *Suspicious* "insufficient evidence" pada Moyo. |
| `red_flag_typology` | Tipologi sinyal atau indikator: red flag, jenis penipuan, kamuflase, aspek, atau teknik psikologis |
| `contrast_or_minimal_pairs` | Pasangan suntingan minimal, kontras, atau rewrite berpasangan |
| `benign_controls` | Kontrol benign tiruan atau *hard negatives* dengan FPR dilaporkan |
| `indonesian_or_factcheck` | Data berbahasa Indonesia atau korpus cek fakta |

### Celah inventaris yang ditemukan

68 karya di matriks tidak ada di `inventaris-literatur-v2.csv`. Yang paling penting:

- N01 Nanath & Olney 2023;
- N02 Lee & Cho 2025;
- tesis BRAC Jobu dkk. (digabung ke L028);
- paket replikasi Sun dkk. (digabung ke L030);
- N22 Moyo 2024;
- N29 kartu Fernandosr85;
- N33 Larson & Leach;
- N34 leakcheck;
- N39 cudapuca0;
- N40 iammarsaeed;
- N41 Shi dkk. 2021.

Dua pernyataan residual tentang isi inventaris **tidak cocok** dengan CSV:

1. Residual A menyebut repositori samaardeepsingh1806 "sudah di inventaris". Pencarian menemukan 0 hit. Yang cocok dengan kata "Duplicate-Aware" adalah L238, karya *spam botnet* yang berbeda.
2. Residual B menyebut inventaris memuat cermin brkom, Gigvo, adapter Fernandosr85, dan haoxianc. Pencarian menemukan 0 hit untuk keempatnya. Kartu Fernandosr85 hanya ada di `hunt_leakage-dedup.json`.

Penambahan ke inventaris tidak dilakukan di sini. Pekerjaan ini hanya diizinkan menulis berkas matriks dan residual.

---

## (b) Tabel ringkas: 30 karya paling relevan

Singkatan:

- Putusan: P = preempts, **s** = partially, t = no, ? = cannot_tell, – = n.a.
- PR (telaah sejawat): Y = ya, T = tidak, ~ = tidak jelas.
- Akses: FT = full_text, PFT = partial_full_text, K = arsip kode/data/kartu, A = abstrak, M = metadata.

| ID | Karya (DOI/URL) | PR | Akses | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|---|---|---|
| L209 | Xiao dkk. 2026, arsip Zenodo BERT+TextCNN (https://doi.org/10.5281/zenodo.24492547) | T | K | **s** | t | t | t | t |
| N39 | cudapuca0 2026, group split "operations" EMSCAD (https://github.com/cudapuca0/fraud-job-postings-detection) | T | K | **s** | t | t | t | t |
| N40 | iammarsaeed 2026, ablasi dedup-eksak (https://github.com/iammarsaeed/emscad-fraud-detection) | T | K | **s** | t | t | t | t |
| L253 | revaljonathan 2026, jobsjis (https://github.com/revaljonathan/jobsjis) | T | FT | **s** | – | – | – | – |
| L227 | yugvyas 2026, veridyx (https://github.com/yugvyas/veridyx) | T | FT | **s** | – | – | – | – |
| L232 | sandeep-136 2026, fake-job-detector (https://github.com/sandeep-136/fake-job-detector) | T | FT | **s** | – | **s** | – | – |
| L233 | getSTEAV 2026, kartu model FDB (https://huggingface.co/getSTEAV/system-one-fdb-fakejob) | T | FT | **s** | – | **s** | – | – |
| L084 | Zeng dkk. 2026, *Information* 17(11):1091 (https://doi.org/10.3390/info17111091) | Y | FT | **s** | – | – | t | – |
| L028 | Jobu dkk. 2026, *Array* 31:101191 + tesis BRAC (https://doi.org/10.1016/j.array.2026.101191 ; https://hdl.handle.net/10361/31836) | Y | PFT | ? | **s** | t | t | t |
| N33 | Larson & Leach 2026, arXiv:2610.39351 (https://arxiv.org/abs/2610.39351) | T | PFT | **s** (metode) | – | – | – | – |
| N34 | aaditripi18 2026, leakcheck (https://github.com/aaditripi18/leakcheck) | T | PFT | **s** (metode) | – | – | – | – |
| N41 | Shi dkk. 2021, fake_job_postings2 (https://arxiv.org/abs/2111.02705) | Y | FT | t | t | t | t | t |
| L011 | Naudé dkk. 2023, *AI & Society* (https://doi.org/10.1007/s00146-022-01469-0) | Y | FT | t | **s** | t | t | t |
| L030 | Sun dkk. 2026, *J. Crim. Justice* + paket replikasi (https://doi.org/10.1016/j.jcrimjus.2026.102692 ; https://github.com/AnonymousAuthor333/EMSCAD-Fraud-Detection-Replication) | Y | K/A | t | **s** | t | t | t |
| L133 | Li dkk. 2026, SCAMBENCH (https://doi.org/10.18653/2026.findings-emnlp.404) | Y | FT | t | **s** | **s** | t | t |
| L244 | Nguyen dkk. 2026, ViReCAX (https://doi.org/10.1007/s00521-026-12153-5) | Y | K | t | **s** | t | t | t |
| N22 | Moyo 2024, tesis DPhil Oxford (https://doi.org/10.5287/ora-zog2a2rk9) | ~ | PFT | – | **s** | t | – | – |
| N01 | Nanath & Olney 2023 (https://doi.org/10.1016/j.jjimei.2023.100167) | Y | FT | – | **s** | t | – | – |
| N02 | Lee & Cho 2025, *New Media & Society* (https://doi.org/10.1177/14614448251377994) | Y | A | t | **s** | ? | ? | t |
| N29 | Fernandosr85 2026, kartu adapter EMSCAD (https://huggingface.co/Fernandosr85/emscad-employment-scam-detection-adapter) | T | FT | t | **s** | **s** | – | – |
| L029 | Wang dkk. 2026, *POM* (https://doi.org/10.1177/10591478261457242) | Y | A | ? | ? | ? | ? | t |
| L203 | Tuzhykov 2026, SITO (https://arxiv.org/abs/2610.27178) | T | FT | – | – | – | **s** | – |
| N10 | Xu dkk. 2026, arXiv:2608.10239 (https://arxiv.org/abs/2608.10239) | T | PFT | – | t | – | **s** | – |
| L085 | Attanti & Shreya 2026, Bharat-Scam-X (https://doi.org/10.5281/zenodo.22867073) | T | A | – | – | – | **s** | – |
| L207 | cycloevan 2026, youth-job-scam-eval (https://huggingface.co/datasets/cycloevan/youth-job-scam-eval) | T | K | – | – | – | **s** | – |
| N06 | Gupta 2026, GroundLM (https://doi.org/10.18653/2026.groundlm-1.79) | Y | A | – | – | – | **s** | – |
| N15 | Rodríguez-Fernández dkk. 2026, *Rev. Comunicación* (https://doi.org/10.26441/rc-2025.1-2026-4171) | Y | PFT | – | – | – | – | **s** |
| N16 | Glockner dkk. 2022, arXiv:2210.13865 (https://arxiv.org/abs/2210.13865) | Y | PFT | – | t | – | – | **s** |
| N13 | Isnaini dkk. 2026, *GLLR* (https://doi.org/10.70062/gllr.v2i2.307) | ~ | A | – | – | – | – | **s** |
| L249 | UMN Cyber 2024, umn-cyber/mafindo-2024 (https://huggingface.co/datasets/umn-cyber/mafindo-2024) | T | K | – | – | – | – | t |

---

## (c) Analisis per klaim

### C1: efek penghapusan near-duplicate pada EMSCAD (test tetap, kontrol seukuran, porsi eksak dipisah)

**Karya terdekat.**

- **Xiao dkk. (L209)**, arsip Zenodo; naskahnya tidak ditemukan. Arsip ini sudah memuat:
  - desain test tetap dengan pembuangan item latih sekomponen-kemiripan (*purged training*), dilatih ulang untuk SVM, LR, dan satu *seed* BERT-TextCNN;
  - audit tetangga-terdekat per item uji;
  - pernyataan penulis bahwa selisih acak-vs-klaster bukan efek kebocoran neto.

  Keterbatasannya:
  - korpusnya gabungan EMSCAD dan 6.062 posting Tiongkok yang terkonfon label;
  - pembuangan berangkat dari split yang sudah *cluster-disjoint*;
  - tidak ada kontrol seukuran;
  - tidak ada pemisahan eksak/near.
- **cudapuca0 (N39).** Dengan StratifiedGroupKFold per "operation" (TF-IDF cos ≥ 0,9 + profil/kontak sama), PR-AUC turun dari 0,97 ke 0,68 untuk linear SVM. Sebanyak 70% fraud uji pada split acak punya "ring" di data latih. Kedua test set berbeda isinya, dan tidak ada kontrol.
- **jobsjis (L253) dan iammarsaeed (N40).** Keduanya mengukur efek dedup-eksak untuk LR:
  - jobsjis: PR-AUC 0,950 → 0,886 → 0,663 pada tangga asli → dedup → grup;
  - iammarsaeed: 0,907 → 0,879 dengan CV 5-fold.

  Test set berbeda antarlengan dan hanya satu model yang diuji.
- **sandeep-136 (L232) dan getSTEAV (L233).** Keduanya evaluasi sisi uji pada split tetap, dengan kinerja dengan/tanpa *near-twin* di data latih.
- **Zeng dkk. 2026 (L084)**, satu-satunya yang ditelaah sejawat. Partisi EMSCAD *company-disjoint*: recall fraud 0,625 pada unit deskripsi vs 0,475 pada unit perusahaan.
- **Jobu dkk. (L028).** Versi jurnal memakai "corrected, deduplicated evaluation split". Badan jurnal belum terbaca. Tesis prekursornya tidak melakukan dedup teks ("none found").
- **Shi dkk. 2021 (N41).** fake_job_postings2 adalah EMSCAD yang dideduplikasi eksak pada 5 kolom, dan sudah dipakai sejak 2021 (OpenML 46655, MulTaBench) tanpa pengukuran efeknya.
- **Metode di domain lain.**
  - Larson & Leach 2026 (N33): test tetap + *purged training* + kontrol acak seukuran. leakcheck (N34): test tetap + *purged training*; kontrol acak seukuran dan sekomposisi kelasnya (E10) diterapkan pada **test set**, bukan pada data latih (`experiments/e9_controls.py`, `docs/FINDINGS.md` §26; koreksi verifikasi ulang 2026-12-18, `data/g0-agent-records/verify_new-prior-art.json`).
  - Feldman & Zhang 2020 (N35): logika kontrol subset acak seukuran.
  - Allamanis 2019 (N36), Elangovan dkk. 2021 (L164), Lewis dkk. 2021 (L165), Kapoor & Narayanan 2023 (L167), dan Chun & To 2026 (L235): desain asli vs dedup-near vs grup pada domain misinformasi.

**Komponen yang sudah terbit.**

| Komponen C1 | Sudah ada di |
|---|---|
| Kebocoran ada; skor acak > grup/klaster pada EMSCAD | N39, L227, L253, L226, N27, L241, L084 (telaah sejawat), L209 |
| Efek dedup-eksak saja pada EMSCAD | L253, N40 (test berbeda, satu model); mungkin L028 versi jurnal (belum terbaca) |
| Test tetap + *purged training* | L209 (berangkat dari split yang sudah disjoint; korpus gabungan) |
| Evaluasi sisi uji per keberadaan *near-twin* | L232, L233 |
| Kontrol acak seukuran (dan sekomposisi kelas) pada data latih | N33, N35, P01 (spam SMS; ditemukan panel G0), semuanya di luar teks lowongan. N34 menerapkan kontrol seukuran pada test set, bukan data latih (koreksi 2026-12-18). |
| Dedup/grouping sebagai praktik rutin | N28 (9 entri, 8 proyek), N44, L243, N08, N30, N31, L115, N41 |
| Preskripsi "kelompokkan near-duplicate sebelum split" | L032 (Rahman, tanpa pengukuran) |

**Yang belum ditemukan terbit**, sejauh penelusuran:

- konjungsi berikut pada **EMSCAD saja**: satu test set tetap; pembuangan near-duplicate item uji dari data latih yang **semula di-split acak** (bocor); lengan kontrol pembuangan acak dengan ukuran dan komposisi kelas yang sama; dan porsi duplikat-eksak yang dipisahkan dalam test yang sama;
- beberapa *seed*/split untuk lengan test tetap.

**Kekuatan bukti ketiadaan.**

- Telaah sejawat: **sedang**. Graf sitasi Vidros/Naudé/DIFrauD/Jobu disaring (280 karya; 225 karya 2023–2026), ditambah probe indeks teks penuh OpenAlex.
- Grey: **lemah**.
- Keseluruhan: **lemah**.

Sumber yang tidak terjangkau atau tidak dicari:

- Google Scholar, Scopus, WoS, teks penuh IEEE Xplore/ACM, ProQuest/NDLTD, CNKI, Garuda/SINTA, OpenReview, SSRN, TechRxiv;
- pencarian kode GitHub (API diblokir; hanya raw README), notebook dan diskusi Kaggle (perlu autentikasi), Semantic Scholar snippet (HTTP 429), DBLP (bot check);
- badan jurnal Jobu (ScienceDirect 403);
- naskah Xiao (tidak ditemukan).

Estimasi agen: 10–15% sudah ada karya telaah sejawat yang melakukan C1 persis, dan lebih dari 50% *reviewer* akan menyebut C1 inkremental. Peringatan dari leakcheck (H14): kontrol seukuran dapat menyerap porsi nyata dari efek kebocoran yang tampak.

**Rumusan tersempit yang dapat dipertahankan.**

> "Pada EMSCAD saja, dengan satu test set tetap, kami mengestimasi perubahan kinerja detektor linear TF-IDF ketika near-duplicate leksikal dari item uji dihapus dari data latih yang semula di-split acak. Perubahan itu dibandingkan dengan kontrol penghapusan acak yang berukuran dan berkomposisi kelas sama, dan porsi duplikat-eksak dilaporkan terpisah. Ini adalah replikasi terkendali yang mempertajam temuan Zeng dkk. (2026), Xiao dkk. (2026), jobsjis, iammarsaeed, dan cudapuca0, dengan desain yang dipinjam dari Larson & Leach (2026), Feldman & Zhang (2020), dan Elangovan dkk. (2021)."

Rumusan ini tidak boleh menyebut "menemukan kebocoran", "protokol baru", "pertama mengevaluasi secara group-disjoint", ataupun "memorisasi". Gunakan istilah *sensitivity to near-duplicate removal*.

### C2: anotasi manusia ganda dan buta atas bukti tekstual yang dapat diamati manusia, termasuk "tidak ada bukti tekstual"

**Karya terdekat.**

- **Naudé dkk. 2023 (L011).** Ke-866 fraud EMSCAD dikode berdasarkan kriteria teks (pencurian identitas, pencurian identitas korporat, MLM), dan labelnya publik. Jumlah pengode tidak disebut, tidak ada kesepakatan, dan tidak ada kelas "tidak ada".
- **Sun dkk. 2026 + paket replikasi (L030).** Delapan red flag tekstual dinilai oleh agen GPT-4o pada 8.781 posting EMSCAD-AS (556 fraud). Ada hasil 0-flag (469 posting, 15 fraud). Satu penilai manusia yang buta memvalidasi 50 posting (kappa per flag 0,31–0,92 terhadap AI). Tidak ada penilai manusia kedua.
- **Jobu dkk. (L028, tesis).** Penulis mengode 33 *false negative* DistilBERT-hybrid ke dalam 6 "strategi kamuflase" dan mengklaim "first qualitative characterisation of false negatives on EMSCAD". Tidak ada kesepakatan dan tidak ada kelas "tidak ada bukti".
- **SCAMBENCH (L133).** Red flag dengan rentang bukti pada 566 pesan scam lowongan dari BBB (bukan posting, bukan EMSCAD). Sebagian besar dilabeli LLM, dengan kode ganda manusia hanya pada 6 item.
- **ViReCAX (L244).** 12.054 posting Vietnam dengan kesepakatan 0,6/0,59 dan penjelasan berbasis aspek.
- **Moyo 2024 (N22).** Dua pakar, kappa 0,27 lalu 0,03, dengan kelas *Suspicious* "insufficient evidence". Ini juga peringatan kelayakan.
- **Studi deteksi manusia pada EMSCAD:** Nanath & Olney 2023 (N01; 100 penilai awam, 1.000 posting) dan Lee & Cho 2025 (N02; survei N = 635, abstrak saja).
- **Fernandosr85 (N29)** menyatakan secara publik bahwa "EMSCAD's fraud label encodes provenance, not text", tetapi tanpa pengukuran.
- **Wang & Liu 2022 (N21):** kata kunci hasil *crowdsourcing*; abstrak saja.
- **Preseden protokol:** ScamWeb (N42; dua pakar + adjudikasi, halaman web), SCAMBRIDGE (N43), JABD (N07; anotasi span bias pada EMSCAD, dengan kesepakatan).
- **Tesis umum "teks tidak cukup":** Mukherjee dkk. 2013 (N24), Volodko dkk. 2019 (L125), Giommoni 2024 (N23), Velutharambath dkk. (N09), Loconte dkk. 2026 (N04).

**Komponen yang sudah terbit.**

- Penilaian manusia atas posting EMSCAD: N01, N02.
- Tipologi berbasis teks untuk seluruh fraud EMSCAD: L011.
- Tipologi red flag per posting EMSCAD dengan hasil "0 flag", oleh mesin: L030.
- Koding manusia atas fraud EMSCAD yang lolos model: L028.
- Anotasi ganda dengan kesepakatan pada iklan lowongan: L244 (Vietnam), N22 (trafficking).
- Kelas "bukti tidak cukup": N22.
- Ide bahwa fraud EMSCAD sering tak dapat dibedakan dari teks oleh manusia: N29 (informal).

**Yang belum ditemukan terbit:**

- koding manusia **ganda dan independen** (buta terhadap keluaran model dan terhadap pengode lain), dengan kesepakatan **manusia-manusia**;
- atas **setiap** posting fraud EMSCAD atau **setiap klaster kemiripan leksikal**, bukan hanya galat model;
- tentang **ada/tidaknya** bukti tekstual yang dapat diamati manusia beserta jenisnya, dengan kategori eksplisit "tidak ada bukti tekstual".

**Kekuatan bukti ketiadaan: lemah.** Agen berburu sendiri menilai ketiadaan ini lemah, meskipun estimasinya 70–80% bahwa tidak ada preseden persis. Tiga teks penuh yang menentukan belum terbaca: Lee & Cho (SAGE 403), Wang dkk. POM (SMU InK bot-wall), dan artikel Sun dkk. (Elsevier tertutup). Wang & Liu 2022 dan Boumber dkk. IWSPA 2024 juga hanya abstrak. Sumber yang tidak terjangkau: Semantic Scholar snippet (429), DBLP, IEEE/ACM teks penuh, CNKI, ProQuest, Google Scholar, dan Scopus.

**Rumusan tersempit yang dapat dipertahankan.**

> "Kami melaporkan koding manusia ganda dan independen, buta terhadap keluaran model, dengan kesepakatan antaranotator manusia, atas setiap posting penipuan EMSCAD (atau setiap klaster kemiripan leksikal). Yang dikode adalah ada/tidaknya bukti tekstual yang dapat diamati manusia (human-observable textual evidence) dan jenisnya, termasuk kategori eksplisit 'tidak ada bukti tekstual'. Ini melengkapi tipologi Naudé dkk. (2023; satu tahap, tanpa kesepakatan), red flag berbasis LLM Sun dkk. (2026; validasi satu penilai), dan review false negative Jobu dkk. (2025/2026; hanya galat model)."

Rumusan ini tidak boleh menyebut "anotasi manusia pertama atas EMSCAD", "tipologi pertama", atau "studi manusia pertama". Catatan: anotasi manusia tidak boleh dijalankan pada Fase 0. Rumusan ini adalah rancangan.

### C3: recall detektor × (bukti tekstual manusia ada/tidak) × (near-duplicate di data latih ada/tidak)

**Karya terdekat.**

- **Sumbu near-duplicate saja:** sandeep-136 (L232; recall fraud 0,789 pada test penuh vs 0,655 tanpa *near-twin*) dan getSTEAV (L233).
- **Sumbu bukti, lewat intervensi:** SCAMBENCH (L133; recall LLM turun ketika isyarat dihapus, misalnya lowongan 0,837 → 0,352). Fernandosr85 (N29) menafsirkan selisih TF-IDF vs LLM sebagai kosakata templat, tanpa label per item.
- **Analog metode:** Zavrak 2026 (L201; penghapusan kalimat bukti vs penghapusan acak) dan Lewis dkk. 2021 (L165; properti item uji anotasi manusia × status tumpang-tindih).
- **Belum terbaca, bisa memotong:** Lee & Cho (N02; akurasi manusia per iklan vs isyarat model?), Wang dkk. POM (L029), Wang & Liu (N21).

**Yang sudah terbit:** satu sumbu per karya (near-duplicate: L232, L233; isyarat lewat intervensi: L133) dan tafsiran kualitatifnya (N29).

**Yang belum ditemukan terbit:** persilangan 2×2 kedua sumbu, dengan label bukti **manusia** per item pada data berlabel perilaku (EMSCAD).

**Kekuatan bukti ketiadaan: sedang.** Penilaian ini tidak hanya bertumpu pada ketiadaan hit. Ada juga argumen ketergantungan logis: persilangan ini membutuhkan label bukti manusia per item EMSCAD, dan tidak ada karya yang ditemukan memilikinya (lihat C2). Risiko sisa ada pada teks penuh Lee & Cho dan Wang dkk. yang belum terbaca. Sumber yang diblokir sama dengan C2.

**Rumusan tersempit.**

> "Hubungan deskriptif antara recall detektor dan sel (bukti tekstual manusia ada/tidak) × (near-duplicate di data latih ada/tidak) pada EMSCAD. Sumbu near-duplicate telah dilaporkan secara terpisah (sandeep-136, getSTEAV), dan ketergantungan pada isyarat telah ditunjukkan lewat intervensi (SCAMBENCH)."

Klaim ini bergantung pada C2, sehingga tidak dapat dijalankan pada Fase 0.

### C4: set kontras tulisan tangan yang menyisipkan konten scam ke posting sah, dengan kontrol tiruan benign (false-flip rate)

**Karya terdekat.**

- **SITO (L203).** 171 kontras suntingan-minimal yang tidak berbahaya + 624 *hard negative*, termasuk kategori rekrutmen *money-mule*. Positif palsu terkonsentrasi pada kontras (5,8%).
- **Bharat-Scam-X (L085).** 143 pasangan suntingan-minimal pembalik label. Model n-gram menandai 50,7% advisori asli sebagai serangan.
- **cycloevan (L207).** Uji *false alarm* pada 40 teks lowongan sah yang membingungkan (Korea, dibuat oleh LLM): LLM 67,5%, encoder 22,5%.
- **Xu dkk. 2026 (N10).** LLM berlebihan menandai interaksi pencarian kerja yang sah (probe tambahan 100 kasus, hanya 20 kasus sah; Tabel 14). Penulis secara eksplisit tidak membuat klaim isyarat permukaan untuk domain kerja (koreksi verifikasi ulang 2026-12-18, `data/g0-agent-records/verify_eponyms-sample.json`).
- **Gupta 2026 (N06).** FPR sebagai *endpoint* primer pada SMS finansial, termasuk 72 item scam yang diubah menjadi aman.
- **MechScam (N11)** memakai istilah *benign look-alikes*. **Zeng dkk. (L084)** melaporkan FPR benign dan *append attack*.
- **SCAMBENCH (L133)** melakukan rewrite ke arah sebaliknya (scam → scam yang lebih tersamar).
- **Tesis Jobu (L028)** menyebut posting evasif sebagai *future work*.
- **Asal metode** (inventaris v1, tidak dinilai ulang oleh G0): Gardner dkk. 2020, *contrast sets* (L065, https://doi.org/10.18653/v1/2020.findings-emnlp.117), dan HateCheck (L205, https://doi.org/10.18653/v1/2021.acl-long.4).
- **RFC-Bench (L094; ACL 2026 *long*, https://doi.org/10.18653/v1/2026.acl-long.492).** Tolok ukur deteksi kontrafaktual berpasangan (masukan asli lawan terperturbasi) di ranah keuangan. Ada di inventaris v2 tetapi terlewat dari matriks ini; abstraknya diverifikasi lewat OpenAlex oleh peninjau adversarial 2026-12-18 (`data/g0-agent-records/verify_adversary-against-harshness.json`). Ini preseden desain terdekat dengan telaah sejawat untuk C4, dan sekaligus bukti bahwa tolok ukur kontrafaktual khusus ranah diterima di venue utama. Status C4 tidak berubah: transfer domain, belum ter-*pre-empt* untuk posting lowongan.

**Yang sudah terbit:**

- pola desain pasangan suntingan-minimal + *hard negative* benign + FPR sebagai *headline*, untuk teks scam/fraud (L203, L085, N06);
- *false alarm* pada teks lowongan sah yang membingungkan (L207, N10).

**Yang belum ditemukan terbit:** konjungsi berikut:

- ditulis tangan;
- berformat posting lowongan berbahasa Inggris;
- arah **penyisipan** konten scam ke posting sah;
- tiruan benign berpasangan (misalnya penyebutan biaya, KTP, atau rekening yang sah);
- dievaluasi pada detektor yang **dilatih di EMSCAD**, dengan *false-flip rate* sebagai metrik utama.

**Kekuatan bukti ketiadaan: lemah.** Hanya satu perburuan khusus yang dijalankan (`hunt_contrast-indonesia`). GitHub, Kaggle, IEEE Xplore, Semantic Scholar, dan Google Scholar tidak dapat dicari untuk klaim ini. Benchmark lowongan skala hobi muncul hampir tiap minggu di HF (contoh: JobKavach, N12, dimodifikasi 2026-12-17). PDF Bharat-Scam-X dan teks penuh Gupta belum dibaca.

**Rumusan tersempit.**

> "Set kontras tulisan tangan berformat posting lowongan (sisip-scam vs tiruan benign berpasangan) untuk detektor yang dilatih di EMSCAD, dengan false-flip rate sebagai metrik utama. Ini adalah transfer domain dari praktik contrast set/HateCheck/SITO."

"LLM/detektor berlebihan menandai isyarat benign" tidak boleh disajikan sebagai temuan baru.

### C5: cek fakta lowongan palsu Indonesia, seberapa sering kepalsuan ditetapkan di luar teks

**Karya terdekat.**

- **Rodríguez-Fernández dkk. 2026 (N15):** 630 cek fakta Spanyol bertanda scam. Bantahan organisasi terdokumentasi pada 52,6%. Ini preseden metodologis terdekat.
- **Glockner dkk. 2022 (N16):** koding strategi sanggahan. Sekitar dua pertiga bergantung pada jaminan sumber. Klaim scam/impostor justru dikecualikan.
- **Rahmawan dkk. 2024 (N14):** sumber verifikasi Mafindo 2015–2020, terutama artikel berita. Abstrak saja.
- **Isnaini dkk. 2026 (N13):** evidensialitas dan peran sumber pada TurnBackHoax 2024. Abstrak saja.
- **Hartono dkk. 2026 (N17):** strategi *debunking*, κ = 0,82, tidak membahas lowongan.
- **Data siap pakai:**
  - umn-cyber/mafindo-2024 (L249): 244 cek fakta lowongan hingga September 2024. Probe kata kunci kasar menunjukkan sekitar 84% memakai bahasa bantahan/kanal resmi, tetapi probe itu tidak tervalidasi. Tag lisensi MIT dipasang oleh pengunggah, sehingga hak pakai perlu dicek.
  - nlp-brin-id (L250): data tergerbang.
- **Lain-lain:** Wagino dkk. 2026 (N18, audit *shortcut* hoaks Indonesia), Simanjuntak dkk. 2025 (N19), Perangin-angin & Tarigan (N20), Triana dkk. 2026 (N59, kajian hukum normatif).

**Yang sudah terbit:**

- metode koding dasar sanggahan cek fakta (N16);
- proporsi bantahan organisasi untuk cek fakta scam di Spanyol (N15);
- koding sumber verifikasi dan evidensialitas Mafindo lintas topik (N14, N13).

**Yang belum ditemukan terbit:** proporsi cek fakta lowongan palsu **Indonesia** yang kepalsuannya ditetapkan di luar teks (bantahan pemberi kerja atau kanal resmi), dibandingkan dengan yang ditetapkan dari isi teks.

**Kekuatan bukti ketiadaan: lemah.** Sumber yang tidak terjangkau atau tidak dicari:

- Garuda dan SINTA (tak terjangkau, atau tanpa pencarian dokumen), Google Scholar dan BASE (*bot check*), onesearch/moraref/rama (koneksi gagal), Neliti (403 setelah satu kueri);
- teks penuh Isnaini dkk. dan Rahmawan dkk. (403), sehingga rincian per topik lowongan belum dapat dikesampingkan;
- arsip TurnBackHoax langsung (tidak di-*crawl*) dan BRIN Dataverse.

**Rumusan tersempit.**

> "Analisis pendukung berskala kecil: pada cek fakta lowongan palsu Mafindo/TurnBackHoax, proporsi yang kepalsuannya ditetapkan dengan bukti di luar teks iklan. Metode mengikuti Glockner dkk. (2022) dan Rodríguez-Fernández dkk. (2026)."

C5 tidak layak menjadi kontribusi utama, karena hasilnya kemungkinan besar tidak mengejutkan.

---

## (d) Karya yang isi menentukannya belum terbaca, dan dampak potensialnya

| Prioritas | Karya | Bagian yang belum terbaca | Yang bisa berubah |
|---|---|---|---|
| 1 | Jobu dkk. 2026, badan jurnal *Array* (https://doi.org/10.1016/j.array.2026.101191). Akses terhalang ScienceDirect 403; tesis sudah terbaca. | Aturan dedup (eksak/near; kolom), jumlah yang dibuang, delta asli-vs-dedup, revisi review FN (pengode, kriteria, penyebut 61,9%), angka DIFrauD | Bila ada delta asli-vs-dedup, kata "pertama" untuk porsi dedup-eksak C1 harus dibuang. Bila review FN diperluas dengan kesepakatan atau kelas "tanpa bukti", C2 menyempit lagi. |
| 2 | Lee & Cho 2025 (https://doi.org/10.1177/14614448251377994). SAGE 403, tidak ada salinan repositori. | Identitas korpus, jumlah dan sampling stimulus, akurasi manusia per iklan, kaitan dengan keluaran model atau isyarat | Bila akurasi manusia per iklan dikaitkan dengan model, C3 (sumbu bukti) dan sudut "human-observable" C2 menyempit. C4 bisa terpotong bila stimulusnya hasil suntingan. |
| 3 | Wang dkk. 2026 *POM* (https://doi.org/10.1177/10591478261457242). Naskah diterima ada di SMU InK, tetapi terhalang bot-wall; perlu manusia dengan peramban. | Identitas dua testbed, validasi manusia atas fitur IDT hasil ChatGPT dan kesepakatannya, split/dedup, uji robustnes | C2 (validasi manusia atas isyarat), C1/C3/C4 (masih cannot_tell) |
| 4 | Sun dkk. 2026, artikel (https://doi.org/10.1016/j.jcrimjus.2026.102692) dan `results/summary_means.csv` (404) | Cara penulis menggambarkan cek manusia, alasan pemilihan subset AS, metrik detektor; atribusi paket replikasi belum terbukti | Kekuatan putusan C2 partially. Bila ada validasi manusia ganda, C2 menyempit. |
| 5 | Naskah Xiao dkk. "Fraudulent Job Advertisement Detection Using Domain Adapted BERT and TextCNN". Tidak ditemukan; arsip https://doi.org/10.5281/zenodo.24492547 | Klaim prosa di luar arsip | Begitu terbit, naskah ini menjadi tetangga telaah sejawat terdekat C1. Periksa ulang lewat judul dan ORCID 0000-0003-2149-8269 sebelum memakai kata "pertama". |
| 6 | samaardeepsingh1806/Fake-Job-Detection-and-Duplicate-Aware-Evaluation (https://github.com/samaardeepsingh1806/Fake-Job-Detection-and-Duplicate-Aware-Evaluation). Ditandai sejak `read_xiao`, belum pernah dibuka. | Seluruh isi | Bisa memuat evaluasi *duplicate-aware* EMSCAD; C1 masih cannot_tell. |
| 7 | iammarsaeed, naskah yang belum terbit | Prosa dan desain final | Bisa menambah kontrol seukuran atau near-duplicate pada C1. |
| 8 | Wang & Liu 2022 ICAIBD (https://doi.org/10.1109/icaibd55127.2022.9820055) | Korpus, jumlah pekerja *crowd*, kesepakatan, cakupan kata kunci | C2 (anotasi rasional *crowd*) dan C3 |
| 9 | Boumber dkk. 2024 IWSPA (https://doi.org/10.1145/3643651.3659898). ACM 403, tidak ada arXiv. | Apakah *manual inspection* mencakup job scam DIFrauD | C2 (cannot_tell) |
| 10 | ViReCAX, badan artikel (https://doi.org/10.1007/s00521-026-12153-5) | Dedup saat pengumpulan, cara split, pedoman anotasi, kemungkinan kelas "tanpa bukti" | C2 (saat ini partially) |
| 11 | Isnaini dkk. 2026 dan Rahmawan dkk. 2024, teks penuh (403) | Rincian per topik (penipuan/lowongan) dan kategori sumber verifikasi | C5 bisa ter-*pre-empt* untuk irisan lowongan Indonesia. |
| 12 | PDF Bharat-Scam-X; teks penuh Gupta (GroundLM); benchmark impersonasi rekruter Zenodo 23716570 | Apakah ada keluarga serangan lowongan; apakah pasangan ditulis tangan | C4 menyempit lebih jauh. |
| 13 | Proyek GitHub tak teridentifikasi di balik ringkasan web "79/162 (48,77%) fraud uji dengan kemiripan latih ≥ 0,90; test bebas near-duplicate 2.121 baris" | Sumber dan isi | Bisa menjadi tetangga C1 yang lain. |
| 14 | Notebook dan diskusi Kaggle EMSCAD, pencarian kode GitHub, Google Scholar, Scopus, CNKI, Garuda/SINTA | Belum dicari sama sekali | Semua klaim, terutama C1 (grey) dan C5 (Indonesia) |

Karya inventaris v1 yang bersinggungan tetapi **tidak dinilai ulang** oleh G0 terhadap C1–C5:

- L102 proyek kuliah teamnoname2-0 (span bukti dari model, bukan anotasi manusia);
- L208 Sanjeevs239 (robustnes parafrase AI pada EMSCAD, *label-preserving*);
- L065 Gardner dkk. (*contrast sets*);
- L205 HateCheck;
- L100 Thivaios dkk. 2026 dan L057/L099 (deteksi duplikat lowongan);
- L238 Widodo dkk. 2026 (protokol *duplicate-aware*, *spam botnet*);
- L237 TurkPhish v2 (audit kebocoran);
- L031, L033, L034, L119.

Karya-karya ini disarankan diperiksa singkat bila suatu klaim dipertahankan untuk naskah. Berdasarkan ringkasan v1, tidak satu pun yang tampak memotong klaim lebih dari karya di tabel (b).
