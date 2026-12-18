# Revisi Konstruk dan Rancangan Statistik (R-e, R-f) dengan Analisis Daya Berbasis Simulasi

Fase 0 (gerbang G0), v2. Tanggal: 18 Desember 2026. Cabang `research/job-scam-novelty`. Dimutakhirkan pada tanggal yang sama setelah verifikasi adversarial independen pasca-keputusan ([keputusan-g0.md](keputusan-g0.md) §11); daftar perubahannya ada di akhir §0.

**Penamaan gerbang.** "G1" dalam dokumen ini hanya berarti kriteria orisinalitas G0. Gerbang kesepakatan pada pilot anotasi disebut **gerbang κ-pilot** (dahulu "gerbang G1").

**Status dokumen.** Dokumen ini adalah rancangan, bukan laporan hasil. Fase 0 tidak menjalankan anotasi manusia, tidak melatih atau menjalankan Transformer, dan tidak memanggil LLM. Semua label bukti dalam analisis daya **disimulasikan**. Tidak ada angka di sini yang memperkirakan berapa banyak fraud EMSCAD yang memuat bukti tekstual yang dapat diamati manusia.

**Sumber angka.** Setiap angka menunjuk ke berkas dan bagian atau kunci. Singkatan berkas:

- `PS` = `research/phase0/results/power_sim.json` (bagian A–F; versi Markdown `power_sim.md` dengan nomor bagian yang sama). Dihasilkan oleh `research/phase0/src/40_power_sim.py`.
- `PA` = `research/phase0/results/power_addendum.json` (kunci `H2_2`, `H1_1`; versi Markdown `power_addendum.md`). Adendum daya bentuk tertutup (pendekatan normal) yang dihasilkan `research/phase0/src/41_power_addendum.py` (langkah R6b di `run_all.sh`) dari PS saja, setelah verifikasi independen.
- `R2` = `research/phase0/results/controlled_experiment.md`; `R2-plan` = `controlled_experiment_plan.md`.
- `R4` = `research/phase0/results/replication_report.md`; `R4-json` = `replication_independent.json`.
- `R3` = `research/phase0/results/reviewer_probes.md` (nomor RP).
- `R5` = `research/phase0/results/naude_types.md`.
- `MPA` = `docs/research/job-scam-novelty/v2/matriks-prior-art.md`.
- `AR/<nama>` = `docs/research/job-scam-novelty/v2/data/g0-agent-records/<nama>.json`.
- `V1R` = `docs/research/job-scam-novelty/v2/data/v1-review-records.json`.
- `V1` = `docs/research/job-scam-novelty/03-rancangan-penelitian.md` (dokumen v1; hanya dikutip, tidak diubah).

**Istilah.** Dalam dokumen ini dipakai tiga istilah pengganti:

- *bukti tekstual yang dapat diamati manusia* (BTDM; *human-observable textual evidence*);
- *klaster kemiripan leksikal* (*lexical similarity cluster*);
- *sensitivitas terhadap penghapusan near-duplicate* (*sensitivity to near-duplicate removal*).

Istilah lama ("text-decidability", "kampanye", "memorisasi") hanya muncul bila mengutip atau menggambarkan v1.

**Batas cakupan penelusuran pustaka.** Tidak menemukan karya terdahulu bukan bukti bahwa karya itu tidak ada. Garuda, SINTA, dan Google Scholar tidak terjangkau. ScienceDirect mengembalikan 403 untuk badan artikel jurnal Jobu. Artikel Wang dkk. (POM) hanya terbaca abstraknya. Karya berstatus `not_found` (L063, L258) tidak dikutip (MPA §(a), §(d)).

---

## 0. Ringkasan keputusan

**1. C1 pada EMSCAD dengan model linear hanya dapat menjadi estimasi, bukan konfirmasi.**
- Rencana R2 tidak buta (R4 §5).
- Interval Nadeau–Bengio (NB) hanya mencakup pembagian ulang tingkat baris (R4 §6).
- Ketidakpastian tingkat klaster untuk rata-rata 30 partisi sekitar 2,1 kali SE NB. SE klaster 0,0217 AP lawan SE NB 0,0103 (PS `B.global_cluster_bootstrap.table["delta_leak_R|ap"]`).
- Akibatnya MDE80 naik:
  - kontras bersih dari penghapusan acak: dari 0,030 menjadi 0,0675 AP;
  - komponen spesifik near-duplicate: menjadi 0,089 AP (PS `B.decomposition_next_nearest.table.ap`, `mde80_combined`).
- Dengan SE gabungan, IK 95% komponen spesifik memuat 0: [−0,021; +0,103]. Angka ini memakai asumsi skala SE klaster (PS §B).

**2. Ambang biner 0,8 bukan titik istimewa.** Ini temuan eksploratif dan post hoc (PS §A2).
- Dalam setiap bin kemiripan latih, recall pada FPR 1% hampir sama di FULL, PURGED@0,8, dan CONTROL-R@0,8. Rentang terbesar antarkondisi adalah 0,050, di bin [0; 0,1).
- Pola ini konsisten dengan penjelasan bahwa penghapusan bekerja terutama dengan menggeser item uji ke kemiripan latih rendah. Penjelasan itu belum diuji (§3.7).
- Kemiripan latih harus diperlakukan sebagai kovariat kontinu dan spesifik-kondisi.

**3. Kendala utama C2 adalah kesepakatan antaranotator, bukan jumlah butir.**
- Pada κ di rentang bukti terdahulu (0,27–0,31), estimasi π0 bias sampai sekitar ±0,05 ke arah 0,5. Cakupan IK 95% hanya 0,34–0,54 bila π0 = 0,3 atau 0,7 (PS §C, sensus, ρ = 0,9).
- Bias ini tidak turun dengan menambah butir.
- Pada κ ≥ 0,6, |bias| ≤ 0,013 dan cakupan 0,92–0,96.
- Bahkan sensus 713 teks unik dengan label sempurna memiliki setengah-lebar sekitar 0,041–0,054 untuk populasi super (PS §C).

**4. Interaksi C3 bukan kontribusi orisinal yang layak dijadikan pusat, dan dayanya rendah.**
- Recall item terekspos di FULL sudah di plafon (0,991; PS `A.strata`). Karena itu interaksi risk-difference praktis sama dengan selisih bukti di strata kemiripan rendah.
- Strata itu hanya berisi 281 teks fraud dalam 270 klaster (PS `E.calibration`).
- MDE80 untuk selisih recall menurut bukti (H3.1):
  - 0,17–0,20 dengan label sempurna;
  - 0,19–0,24 pada κ 0,4–0,6;
  - 0,25–0,28 pada κ 0,27.
- Hasil "tidak ada efek" (margin ±0,10) praktis tidak tercapai: P ≤ 0,022 (PS §E).
- H3.2 (penghapusan × bukti) tidak mencapai daya 80% bahkan pada θ = 0,30.
- **Putusan: NO-GO untuk C3 sebagai klaim konfirmatori pusat.** C3 dipertahankan sebagai satu uji konfirmatori untuk efek besar (H3.1), bersyarat pada gerbang κ-pilot, plus deskripsi.

**5. Putusan per klaim.** Dari sisi rancangan statistik, satu-satunya klaim yang masih dapat diuji secara buta pada EMSCAD adalah yang bergantung pada label manusia yang belum ada (C2, H3.1). Keduanya bersyarat pada gerbang κ-pilot, dan bukti terdahulu tentang kesepakatan semacam itu lemah.

| Klaim | Putusan |
|---|---|
| C1 | GO sebagai estimasi; NO-GO sebagai konfirmasi pada EMSCAD-linear |
| C2 | GO bersyarat (gerbang κ-pilot) |
| C3 | Turun menjadi sekunder |
| C4, C5 | Tidak dapat diuji di Fase 0 |

Keputusan G0 secara keseluruhan bukan wewenang dokumen ini. Namun bukti di sini tidak mendukung kerangka yang menempatkan interaksi C3 sebagai inti kebaruan.

**Catatan setelah keputusan G0.** Tabel dan butir 4 di atas adalah usulan dokumen ini sebelum hakim memutus. Yang berlaku adalah [keputusan-g0.md](keputusan-g0.md) §3: keputusan keseluruhan REVISE; C1 NO-GO sebagai kontribusi orisinal dan REVISE sebagai estimasi pendukung (replikasi non-baru); C2 REVISE sebagai kandidat inti bersyarat (RV1, H2.2 ko-primer berdaya atau deskriptif menurut RV3(e), gerbang κ-pilot); interaksi C3 NO-GO; H3.1 turun menjadi deskriptif kecuali RV3 menunjukkan MDE80 ≤ SESOI 0,10 dan hasil itu di-*commit* sebelum hasil H3.1 ada (daya ≥ 0,8 pada SESOI; kriteria keluar RV3); C4 ditunda; C5 NO-GO sebagai uji konfirmatori.

**Pembaruan setelah verifikasi adversarial independen (2026-12-18).** Keputusan tetap REVISE dengan default NO-GO; rinciannya di [keputusan-g0.md](keputusan-g0.md) §11. Yang berubah di dokumen ini:

- **H1.1, H3.1 dan H5.1 berlabel deskriptif** (§3.1, §3.3, §3.5, §3.6, §4). H1.1 diturunkan menjadi estimasi tanpa syarat daya, karena kontrasnya tidak diagnostik (KEP RV3(b), §2 G5). H5.1 deskriptif karena KEP §3 menetapkan C5 NO-GO sebagai uji konfirmatori. Hanya H3.1 yang dapat dipulihkan bila RV3 menunjukkan MDE80 ≤ SESOI dan hasil itu di-*commit* sebelum hasil H3.1 ada (KEP §3, §6). Ketiganya kini punya MDE80 di atas SESOI. Daya H1.1 pada SESOI untuk uji sebagaimana dispesifikasikan (SE gabungan, IUT) hanya 0,155 AP dan 0,166 recall (PA `H1_1`).
- **H2.2 kurang daya pada 300 teks sah.** MDE80 pada skala benar (setelah atenuasi galat label, α Holm 0,025) 0,129–0,141 pada κ 0,45 dan 0,118–0,130 pada κ 0,6, di atas SESOI 0,10 (PA `H2_2`). Angka lama 0,088–0,102 (PS §F, p 0,3–0,5; 0,077–0,102 bila p 0,2 ikut) terlalu optimistis. Pada κ 0,45, MDE80 ≤ 0,10 baru tercapai dengan sekitar 1.000 teks sah, untuk estimand berbobot klaster (0,097) atau untuk sensus bila ρ sekitar 0,5 (0,100); dengan ρ 0,9 tidak tercapai bahkan dengan 2.000 teks sah (0,107). Pengguna memilih desain itu atau H2.2 deskriptif di KEP RV7(e), sebelum G0b (KEP RV3(e); §3.2, §5); bila anggaran desain berdaya tidak dapat dikonfirmasi di RV5, pilihannya diganti menjadi deskriptif. Karena ρ_E belum dapat diukur sebelum anotasi, kriteria keluar KEP RV3 menilai sensus pada ρ 0,9.
- **Gerbang κ-pilot** menggantikan nama "gerbang G1". Akibat kegagalannya kini dikutip sesuai aturan yang dikunci di KEP RV5, termasuk peralihan ke C4 hanya bila C4 belum berakhir dan peralihan inti satu kali belum dipakai, dengan tanggal batas baru menurut catatan pasca-pilot, yang dibuat sebelum G0b sebagai prasyarat G0b; bila catatan berbunyi tidak beralih atau peralihan tidak tersedia, NO-GO saat pilot gagal (keputusan orkestrator; §3.2; KEP §6).
- **Galat tipe I** (§3.3) kini mengutip kunci dua sisi dan satu sisi PS §E yang sudah diperbaiki (commit `c9b9087`).
- **H4.1** memakai aturan ko-primer flip(+) dan false-flip(h), ditambah H4.3; bagian C4 hanya berlaku bila RV7(b) = C4 (KEP RV8; §3.4).
- **H1.3 konfirmatori** dibatasi pada kondisi yang belum ada di R2 (§3.1, §3.7), dan hanya bila hash prediksi L1 dan RV3(h) terpenuhi dan di-*commit* sebelum hasil L1 ada; selain itu deskriptif (KEP §6). Tingkat Holm untuk IK ditetapkan di RV3(f) (§3.6).
- **Rujukan metode** ditambahkan (§6), dan tiga angka yang dibulatkan dua kali dikutip dengan presisi PS (§0 butir 1, §3.1).

---

## 1. Evaluasi rekomendasi R-a sampai R-f

### 1.1 Tabel putusan

| Rekomendasi | Putusan | Bukti (berkas + bagian/kunci) | Catatan dan bantahan |
|---|---|---|---|
| **R-a** Verifikasi Naudé 2023, Jobu 2026, ViReCAX, SCAMBENCH, Wang, Sun, Xiao dari sumber primer; buru karya pembunuh-kebaruan | **Terima** (sudah dijalankan) | `AR/read_naude`, `read_jobu`, `read_virecax`, `read_scambench`, `read_wang`, `read_sun`, `read_xiao`, `residual_A`, `residual_B`; MPA §(c)–(d) | Modifikasi: daftar sisa yang belum terbaca tetap menjadi risiko (badan jurnal Jobu dkk., Lee & Cho, artikel Sun dkk., Wang dkk. POM; MPA §(c) C2, §(d)). Kekuatan bukti ketiadaan: C1, C2, C4, C5 lemah; C3 sedang (MPA, Ringkasan status). |
| **R-b** Audit ulang inventaris (286 vs 284, dedup, tingkat verifikasi, transparansi SLR) | **Terima** (sudah dijalankan) | `AR/inventory-audit` (`discrepancy_explanation`, `unique_works`); MPA §(a) "Celah inventaris" | Modifikasi: 68 karya di matriks belum masuk `inventaris-literatur-v2.csv` (MPA §(a) butir 4 dan "Celah inventaris"). Inventaris belum dapat disebut lengkap. Pembaruan: karya matriks N01–N68 kini tercatat di adendum inventaris (`inventaris-literatur-v2-addendum.csv`; 131 karya bersama P01–P24, X01, X02 dan M01–M14; `--strict` keluar 0 di commit `d0fa42b`; KEP §5.2 R-b). Inventaris utama tetap 301 karya. |
| **R-c** Reproduksi pilot dan probe reviewer yang hilang dengan data berchecksum dan skrip yang dapat dijalankan ulang | **Terima** (sudah dijalankan) | `research/phase0/README.md` ("Reproduction of the v1 pilot"); R3 (80 REPRODUCED / 9 SENSITIVE / 10 NOT-REPRODUCIBLE, dikoreksi di R4 §4) | Modifikasi: angka NOT-REPRODUCIBLE tidak boleh dipakai. Angka SENSITIVE hanya dilaporkan sebagai rentang (misalnya RP98: "tanpa isyarat" 68,0–78,8%). RP49 bergantung pada layanan hidup (R4 §7 butir 5). |
| **R-d** Eksperimen linear terkendali dengan TEST/VAL tetap dan kendali jumlah per kelas, kondisi FULL / EXACT-DEDUP / CONTROL / PURGED | **Terima dengan modifikasi** (dijalankan sebagai R2) | R2 §1, §9; R4 §3, §5, §6; PS §B | Tiga kekurangan:<br>(i) rencana tidak buta (R4 §5);<br>(ii) kontrol acak tidak menyamakan kemiripan terhadap TEST, sehingga sekitar separuh kontras primer bersifat generik (R4 §3);<br>(iii) ketidakpastian hanya tingkat baris, padahal SE klaster sekitar 2,1 kali SE NB (PS `B.global_cluster_bootstrap`).<br>Modifikasi: kontrol yang dipadankan kemiripan (NEXT-NEAREST dan varian padanan-distribusi), ketidakpastian tingkat klaster, kemiripan latih kontinu, dan status estimasi (bukan konfirmasi) untuk EMSCAD-linear. |
| **R-e1** "Bukti tekstual yang dapat diamati manusia" menggantikan "text-decidability" | **Terima dengan modifikasi** | §1.2(d); PS §C, §D; `AR/hunt_human-evidence`, `residual_B`, `read_virecax`, `read_naude`; R3 RP71 | Konstruk baru lebih jujur karena tidak mengklaim apa yang "dapat diputuskan". Namun belum ada bukti bahwa ia dapat dianotasi dengan kesepakatan memadai. Wajib: daftar kategori isyarat berjangkar-rentang, kategori "tidak ada bukti tekstual", koding butir sah untuk mengukur spesifisitas, dan gerbang κ-pilot berbasis batas bawah κ. |
| **R-e2** "Klaster kemiripan leksikal" menggantikan "kampanye" | **Terima**; kekhawatiran *chaining* dibantah untuk klaster fraud | §1.2(a); PS `A.chaining` | Klaster dipakai sebagai unit resampling, unit pengelompokan split, dan deskriptor. Klaster tidak dipakai sebagai aktor dan tidak dipakai sebagai ukuran paparan. |
| **R-e3** "Sensitivitas terhadap penghapusan near-duplicate" menggantikan "memorisasi" | **Terima dengan modifikasi** | §1.2(b)–(c); R4 §3; PS §A2, §B | Bahkan "bersih dari penghapusan acak" masih melebih-lebihkan spesifisitas. Komponen harus dinamai terpisah: total, ukuran, generik-kemiripan-TEST, spesifik-near-duplicate (§2.7). Kemiripan latih bersifat kontinu dan spesifik-kondisi. |
| **R-f** Konsistenkan hipotesis, IK, daya, multiplisitas, unit analisis; uji orisinalitas interaksi C3 secara adversarial | **Terima**; bantah kerangka "interaksi C3 = kontribusi orisinal" | §1.3; §3; §4; PS §E | Interaksi praktis identik dengan selisih bukti bersyarat karena plafon. Desain analognya sudah ada. Dayanya rendah. Yang baru, bila ada, adalah label manusia (C2), bukan persilangannya. |

### 1.2 Pemeriksaan butir R-e

#### (a) Apakah klaster single-linkage masuk akal mengingat *chaining*?

*Chaining* memang ada, tetapi tidak pada klaster yang memuat fraud (PS `A.chaining`).

- Komponen terbesar di 0,8 berisi 417 baris tanpa fraud. Kosinus berpasangan minimumnya 0,737, dan hanya 0,9% pasangan di bawah 0,8.
- Komponen 199 baris (juga tanpa fraud) adalah contoh *chaining* nyata: minimum 0,467, dan 52,6% pasangan di bawah 0,8.
- Dari 2.216 klaster multi-baris, 206 memuat pasangan di bawah 0,8 dan hanya 1 memuat pasangan di bawah 0,5.

Untuk 126 klaster dengan dua atau lebih baris fraud, kosinus berpasangan minimum antaranggota fraud adalah:

| Kuantil | Nilai |
|---|---|
| Minimum | 0,634 |
| Kuantil 5% | 0,790 |
| Median | 0,962 |

Delapan klaster memuat pasangan di bawah 0,8, dan tidak satu pun di bawah 0,6. Klaster fraud praktis merupakan *near-clique*.

**Kesimpulan.** Klaster single-linkage pada 0,8 layak sebagai unit resampling dan pengelompokan untuk fraud. Pemeriksaan sensitivitas dengan ambang 0,9 atau *complete-linkage* tetap dianjurkan untuk unit resampling, karena klaster legit besar dapat menggabungkan baris yang tidak mirip langsung. Klaster tidak boleh ditafsirkan sebagai satu pelaku atau satu operasi penipuan, yaitu tafsiran yang dipakai v1 dengan istilah "kampanye". Tafsiran itu tidak diukur oleh data apa pun di Fase 0.

#### (b) Apakah potongan paparan biner pada kosinus 0,8 dapat dipertahankan?

Tidak, bila dipakai sebagai ukuran paparan. Ia masih dapat dipakai sebagai definisi operasional near-duplicate untuk intervensi penghapusan.

- R4 §3 menunjukkan bahwa menghapus baris paling mirip *di bawah* 0,8 (NEXT-NEAREST) menurunkan recall item *tak terekspos* dari 0,812 ke 0,658.
- PS §A2 (eksploratif) menunjukkan kurva recall menurut kemiripan latih yang hampir tidak berubah antarkondisi:

| Bin kemiripan latih | FULL | PURGED | CONTROL-R |
|---|---|---|---|
| [0; 0,1) | 0,411 | 0,369 | 0,419 |
| [0,1; 0,2) | 0,800 | 0,802 | 0,777 |
| [0,2; 0,3) | 0,933 | 0,960 | 0,936 |
| ≥ 0,3 | ≥ 0,94 | ≥ 0,94 | ≥ 0,94 |

- PURGED menaikkan jumlah observasi di bin [0; 0,1) dari 401 ke 1.083 (PS `A.recall_by_train_similarity`).
- Strata "tak terekspos" di 0,8 mencampur dua kelompok yang sangat berbeda (PS `A.strata`):
  - item berkemiripan menengah [0,3; 0,8): recall 0,972, di plafon;
  - item berkemiripan rendah (< 0,3): recall 0,672.

Karena itu, untuk C3, faktor kemiripan dirumuskan ulang sebagai kemiripan latih kontinu dengan strata "rendah" (< 0,3). Potongan 0,3 dipilih dari profil recall FULL, sebelum label bukti ada (PS, Asumsi). Paparan 0,8 dipertahankan hanya sebagai deskriptor sekunder.

#### (c) Apakah "sensitivitas terhadap penghapusan near-duplicate (bersih dari penghapusan acak)" masih melebih-lebihkan spesifisitas?

Ya. Dekomposisi AP dengan kontrol NEXT-NEAREST (R4 §3; PS `B.decomposition_next_nearest.table.ap`):

| Komponen | Estimasi AP | IK NB 95% | IK SE gabungan 95% |
|---|---|---|---|
| Bersih dari acak (CONTROL-R − PURGED) | +0,075 | [+0,054; +0,096] | [+0,028; +0,122] |
| Generik-kemiripan-TEST (CONTROL-R − NEXT-NEAREST) | +0,034 | [+0,022; +0,045] | [+0,008; +0,060] |
| Spesifik-near-duplicate (NEXT-NEAREST − PURGED) | +0,041 | [+0,013; +0,069] | [−0,021; +0,103] |

Sekitar 45% kontras bersih-dari-acak bersifat generik. Komponen spesifik hanya 1,4 kali MDE NB kontras primer, 0,030 (R4 §3, §6); terhadap MDE80 NB komponen itu sendiri, 0,039, rasionya sekitar 1,0 (PS §B). Dengan ketidakpastian tingkat klaster, IK-nya memuat 0. Angka gabungan memakai asumsi bahwa rasio SE klaster/NB sama dengan kontras primer (PS §B, catatan asumsi).

Selain itu, kurva PS §A2 konsisten dengan penjelasan bahwa yang tampak "spesifik" berasal dari seberapa jauh kemiripan latih item terekspos turun ketika near-duplicate-nya dihapus. Jadi "spesifik-near-duplicate" hanya berarti "melekat pada baris paling mirip". Istilah ini tidak berarti ada sesuatu yang istimewa pada near-duplicate di luar kemiripannya. Bacaan ini eksploratif dan perlu diuji secara terdaftar (§3.7).

#### (d) Dapatkah BTDM dianotasi dengan kesepakatan memadai?

Belum diketahui, dan bukti terdahulu tidak menggembirakan. Nilai-nilai berikut diverifikasi dari rekaman agen sebelum dipakai:

| Sumber | Kesepakatan yang dilaporkan | Catatan | Rekaman |
|---|---|---|---|
| Moyo 2024 (tesis, iklan lowongan mencurigakan untuk perdagangan orang) | κ 0,27 ("fair level of agreement"), lalu 0,03 pada iterasi kedua ("slight agreement") | Label akhirnya diselesaikan lewat tujuh lokakarya konsensus. Satu pakar memakai pengetahuan di luar teks. | `AR/hunt_human-evidence` `finds[3]` |
| Sun dkk. 2026, paket replikasi | κ per flag 0,834; 0,565; 0,922; 0,635; 0,394; 0,308; 0,559; 0,623 (rentang 0,31–0,92) | Hanya satu penilai manusia buta, pada 50 posting (28 fraud, 22 sah). Kesepakatan ini manusia-lawan-GPT-4o; tidak ada penilai manusia kedua. | `AR/residual_B` `items[1].findings` |
| ViReCAX | 0,6 dan 0,59 untuk tugas klasifikasi | Jenis koefisien tidak dikonfirmasi. | `AR/read_virecax` `annotation_process`, `verbatim_quotes` |
| Naudé dkk. 2023 | Tidak ada statistik kesepakatan ("NONE REPORTED") | Tidak ada kelas "tidak ada". | `AR/read_naude` `annotation_process` |

Tidak satu pun sumber melaporkan kesepakatan manusia-manusia untuk keberadaan bukti tekstual pada lowongan palsu. Isyarat regex juga lemah spesifisitasnya. Lima keluarga isyarat cocok pada 226 dari 866 baris fraud dan 3.460 dari 17.014 baris sah, yaitu sekitar 26% lawan 20% (R3 RP71, hitungan REPRODUCED). Jadi "bukti" yang tidak diuji pada posting sah belum tentu bukti penipuan.

Konsekuensi rancangan:

- gerbang κ-pilot dengan batas bawah κ (§3.2);
- koding posting sah untuk spesifisitas (H2.2);
- kategori "bukti karena ketiadaan" (misalnya profil perusahaan kosong) dipisahkan dari bukti positif;
- laporan κ, Gwet AC1, PABAK, serta kesepakatan spesifik positif dan negatif.

### 1.3 R-f: orisinalitas interaksi C3 (evaluasi adversarial)

**(1) Secara statistik, interaksi bukan besaran terpisah.**
- Recall item terekspos di FULL 0,991 dan di CONTROL-R 0,980 (PS `A.strata`).
- Selisih bukti di strata terekspos karena itu hampir nol. Interaksi risk-difference ("selisih bukti di strata rendah dikurangi selisih bukti di strata terekspos") praktis sama dengan selisih bukti di strata rendah.
- Simulasi menegaskan hal ini. MDE80 interaksi 0,179–0,197, hampir sama dengan H3.1 0,172–0,195 (κ = 1; PS `E.mde`).
- Pada skala logit, interaksi akan didominasi oleh perilaku di dekat plafon. Skala itu tidak informatif di sini.

**(2) Desain analognya sudah terbit.**
- Stratifikasi item uji menurut tumpang-tindih dengan data latih × properti item hasil anotasi manusia: Lewis dkk. 2021 (L165).
- Sumbu near-duplicate pada EMSCAD: sandeep-136 (L232), getSTEAV (L233).
- Ketergantungan pada isyarat lewat intervensi: SCAMBENCH (L133).
- Semuanya tercatat di MPA §(c) C3.
- Yang belum ditemukan hanyalah persilangan dengan label bukti **manusia** per item EMSCAD. Itu bergantung sepenuhnya pada C2.

**(3) Daya rendah, dan "tidak ada efek" tak tercapai** (§0 butir 4; PS §E).

**(4) Kebaruan, bila ada, terletak pada pengukuran (C2).** Yang belum ditemukan terbit (bukti ketiadaan lemah; batas cakupan di [keputusan-g0.md](keputusan-g0.md) §10) adalah label manusia ganda, buta, dengan kesepakatan dan kategori "tidak ada bukti tekstual", serta keterkaitannya dengan deteksi. Persilangan itu sendiri bukan kebaruan.

Putusan: kerangka "interaksi C3 sebagai kontribusi orisinal" **ditolak**.

### 1.4 Catatan atas asumsi F1–F6

- **F1.** Skor 6,6 adalah perkiraan kasar juri untuk proyek gabungan, dan juri sendiri menyebutnya belum melalui telaah adversarial (V1R `judge.recommended`). Skor kandidat yang dinilai adalah 6,43, dengan orisinalitas dibatasi 5,5 (V1R `judge.scores[0]`). Kedua angka itu bukan bukti kelayakan. Temuan §1.3 menurunkan bobot orisinalitas lebih jauh.
- **F2.** Penurunan prioritas "Counterfactual Job Scam Detection" konsisten dengan satu fakta Fase 0: pasangan kontrafaktual alami hampir tidak ada. Hanya 10 dari 866 baris fraud yang memiliki tetangga sah ≥ 0,8, yaitu 1,2% (R5 §4). Karena itu kontrafaktual harus dikonstruksi (C4). Apakah C4 layak menjadi pusat tidak dapat diputuskan dari data Fase 0, sebab ia membutuhkan penulisan (§5).
- **F3.** "Text-decidability" diganti oleh BTDM (§2.2). Modul A/B dipertahankan sebagai C4/C5 dengan status sekunder.
- **F4.** Dievaluasi di §1.1–1.3.
- **F5.** Kesimpulan agen prior-art dipakai dengan batas cakupan di atas. Untuk C3, "persilangan 2×2 belum ditemukan" benar sebagai pernyataan pencarian. Namun bantahan §1.3 berlaku: persilangannya analog dengan desain yang sudah ada.
- **F6.** Saya sepakat bahwa rencana R2 tidak buta dan pemeriksaan ketahanannya bukan konfirmasi independen (R4 §5–6). Tambahan dari dokumen ini: interval NB juga terlalu sempit sekitar 2 kali terhadap populasi klaster (PS §B).

---

## 2. Definisi konstruk revisi dan operasionalisasinya

### 2.1 Label fraud

**Definisi.** Nilai kolom `fraudulent` = 1 pada rilis Kaggle EMSCAD (17.880 baris, 866 fraud; sha256 diperiksa oleh `common.load_dataset`).

Label ini adalah atribut sumber data. Ia bukan pernyataan bahwa teks menunjukkan penipuan. Proses pelabelan asli tidak terdokumentasi di rilis ini (`research/phase0/README.md`, "Data provenance").

**Operasionalisasi.**
- Teks = lima bidang teks digabung, huruf kecil, spasi diringkas (`common.concat_text`).
- *Teks fraud unik* = kelompok teks ternormalisasi identik. Ada 713 teks unik untuk 866 baris (PS `A.texts`).
- Tidak ada kelompok identik yang terbelah ke dua klaster (PS `A.texts.exact_groups_spanning_clusters` = 0).

### 2.2 Bukti tekstual yang dapat diamati manusia (BTDM)

**Definisi.** Sebuah teks posting memiliki BTDM bila seorang pembaca terlatih menandai setidaknya satu **rentang teks** sebagai milik salah satu kategori isyarat yang ditetapkan sebelumnya. Pembaca:
- membaca teks rilis apa adanya (termasuk *placeholder* anonimisasi);
- tidak melakukan penelusuran eksternal;
- buta terhadap label dan keluaran model.

Kategori disusun dari pustaka, bukan dari data EMSCAD, dan dibekukan setelah pilot. Contoh calon kategori:
- permintaan pembayaran oleh pelamar;
- permintaan data identitas atau rekening;
- kontak di luar platform;
- imbalan tak wajar terhadap beban kerja;
- tekanan waktu;
- ketidaksesuaian peran dan persyaratan.

**Kategori hasil.**
- E = 1: ada rentang bukti positif.
- E = 0: "tidak ada bukti tekstual".
- Dicatat terpisah, *tidak* dihitung sebagai bukti pada definisi primer: "bukti karena ketiadaan" (profil perusahaan kosong, informasi pemberi kerja hilang). Alasannya, profil kosong adalah sifat metadata, bukan rentang teks, dan jauh lebih sering pada fraud (67,8%) daripada pada sah (16,0%; R5 §6). Menggabungkannya dengan bukti positif akan mencampur dua konstruk.

**Operasionalisasi.**
- Dua anotator independen; peneliti yang telah melihat keluaran model tidak menganotasi (V1 §1, K13).
- Set campuran fraud dan sah dalam urutan acak.
- Satu adjudikator untuk ketidaksepakatan.
- Dua definisi pita dihitung dari label pra-adjudikasi:
  - *ketat*: E = 0 hanya bila keduanya menyatakan "tidak ada";
  - *longgar*: E = 0 bila salah satu menyatakan "tidak ada".

**Validitas.**
- Spesifisitas: proporsi teks sah dengan E = 1 (H2.2).
- Rentang yang dianonimkan tidak dapat diamati. Maka konstruk ini menyangkut teks rilis, bukan iklan asli (V1 §Ancaman terhadap Validitas).

**Reliabilitas.** κ Cohen, AC1, PABAK, kesepakatan spesifik positif/negatif, masing-masing dengan IK bootstrap klaster.

### 2.3 Kemiripan latih (paparan), kontinu dan berbin

**Definisi.** Untuk item uji *i* dan kondisi pelatihan *c*:

s_c(i) = maks kosinus TF-IDF kata 1–2 gram (vektorisasi dipasang pada seluruh korpus, tanpa label; `common.similarity_matrix`) antara *i* dan baris latih kondisi *c*.

Varian lain: s^f_c(i), yaitu kemiripan terhadap baris latih **fraud** saja (PS §A2, kolom terakhir).

**Sifat penting.**
- s_c bergantung pada kondisi. PURGED menurunkan s untuk item yang semula terekspos: 55,6% observasi terekspos jatuh di bawah 0,3 di PURGED (PS `E.calibration.high_obs_low_under_purged`).
- Kemiripan ini bersifat leksikal saja; TF-IDF tidak melihat parafrase (R4 §7 butir 3).

**Bentuk yang dipakai.**
- *Primer, kontinu*: s_c sebagai kovariat dalam kurva recall–kemiripan (§3.7).
- *Berbin untuk deskripsi*: [0; 0,1), [0,1; 0,2), [0,2; 0,3), [0,3; 0,8), [0,8; 1] (PS §A2).
- *Strata C3*: "rendah" = s_c < 0,3, ditetapkan sekarang, sebelum label bukti ada. Untuk FULL ada 1.029 observasi, 287 item, 281 teks, 270 klaster (PS `A.strata`).
- *Paparan 0,8 (sekunder)*: bendera R2 `exp::test_exposed@0.8` (baris kumpulan FULL ≥ 0,8, label apa pun). Bendera ini dihitung ulang tanpa satu pun ketidaksesuaian (PS `A.score_checks.exposure_flag_disagreements` = 0).
- Sekitar 21,6% item berpindah strata antarpartisi (PS `A.strata`). Strata adalah sifat (item, partisi), bukan sifat item.

### 2.4 Klaster kemiripan leksikal

**Definisi.** Komponen terhubung dari graf atas 17.880 baris dengan sisi antara pasangan berkosinus ≥ 0,8, yaitu single-linkage (`common.similarity_clusters`; artefak `artifacts/r2/clusters_word12_t80.npy`). Ada 11.244 klaster; 519 memuat fraud (PS `A.chaining`).

**Dipakai untuk:**
1. unit resampling dalam bootstrap klaster (semua IK C1–C3);
2. unit pengelompokan untuk split kelompok;
3. deskriptor ukuran dan struktur.

**Tidak dipakai untuk:**
- ukuran paparan (itu peran s_c, §2.3);
- satuan pelaku atau operasi penipuan (tafsiran "kampanye" pada v1).

**Ketahanan.** Unit resampling alternatif berupa klaster pada 0,9 (C1–C3), dilaporkan sebagai sensitivitas.

### 2.5 Near-duplicate

**Definisi.** Pasangan baris berkosinus ≥ 0,8 dengan teks ternormalisasi yang tidak identik. Item uji *memiliki near-duplicate di data latih* bila ada baris latih seperti itu.

Ambang 0,8 adalah definisi operasional intervensi PURGED, bukan batas alami (§1.2(b)).

### 2.6 Duplikat eksak

**Definisi.** Teks ternormalisasi identik (`artifacts/r2/exact_groups.npy`).

Kondisi EXACT-DEDUP-T menghapus duplikat eksak item TEST dari data latih. Porsi penurunan FULL→PURGED (AP) yang sudah muncul di bawah EXACT-DEDUP-T adalah 0,32 (R2 §6.1). Ini porsi deskriptif, bukan dekomposisi kausal (R4 §8).

### 2.7 Komponen sensitivitas terhadap penghapusan near-duplicate

Untuk metrik M (AP atau recall pada FPR 1%), dirata-ratakan berpasangan dalam partisi:

| Komponen | Rumus | Makna | AP (R4-json, K = 30) | Status |
|---|---|---|---|---|
| Total | M(FULL) − M(PURGED) | penurunan dari menghapus near-duplicate dan duplikat eksak TEST | +0,088 | deskriptif |
| Ukuran | M(FULL) − M(CONTROL-R) | efek kehilangan jumlah baris yang sama secara acak | +0,013 | deskriptif |
| Bersih dari acak | M(CONTROL-R) − M(PURGED) | kontras primer R2 (bukan "kebocoran") | +0,075 | estimasi |
| Generik-kemiripan-TEST | M(CONTROL-R) − M(NEXT-NEAREST) | efek kehilangan baris paling mirip TEST di bawah 0,8 | +0,034 | estimasi |
| Spesifik-near-duplicate | M(NEXT-NEAREST) − M(PURGED) | selisih antara menghapus near-duplicate dan menghapus baris paling mirip berikutnya dalam jumlah sama | +0,041 | estimasi; primer untuk konfirmasi pada model/data baru |
| Porsi eksak | Δ(FULL → EXACT-DEDUP-T) / Total | porsi penurunan yang sudah muncul dari duplikat eksak | 0,32 (R2 §6.1) | deskriptif |

Identitas aritmetika: Total = Ukuran + Generik + Spesifik. Identitas ini bukan dekomposisi kausal (R4 §7 butir 2).

Nilai dan SD per komponen ada di PS `B.decomposition_next_nearest.table`. Nama `delta_leak` tidak dipakai (R4 §5).

---

## 3. Klaim, pertanyaan penelitian, dan hipotesis revisi

### 3.0 Aturan umum

**Empat hasil keputusan** untuk setiap uji konfirmatori:

| Hasil | Aturan |
|---|---|
| *Didukung* | batas bawah IK 95% > 0 (atau > ambang arah yang dinyatakan) |
| *Terbalik* | batas atas IK 95% < 0 |
| *Tidak ada (≥ m)* | IK 90% (TOST) berada di dalam ±m |
| *Inkonklusif* | selain ketiganya |

**Margin m.**
- m harus **dapat dicapai**: m ≥ margin TOST yang memberi daya 80% pada efek nol menurut desain.
- Bila SESOI lebih kecil dari margin yang dapat dicapai, hasil "tidak ada" dilaporkan sebagai "tidak ada efek ≥ m_capai". Kalimatnya harus eksplisit bahwa efek sebesar SESOI tidak dapat disingkirkan.
- Pada v1, wilayah "tidak ada" tidak tercapai karena margin ±0,01 AP membutuhkan SD < 0,0087 (R4 §6).

**Kebutaan.**
- Uji konfirmatori hanya untuk data yang hasilnya **belum ada** saat rencana dibekukan: label manusia (C2, C3, C5), keluaran encoder (C1 pada encoder), dan kontras tulisan (C4).
- Rencana, kode analisis, dan berkas ini dibekukan dengan sha256 sebelum data itu ada.
- Semua analisis atas hasil linear EMSCAD yang sudah dilihat adalah **estimasi**.

**Unit dan resampling.**
- Unit pengamatan C1 adalah partisi (berpasangan).
- Unit pengamatan C2 adalah teks unik.
- Unit pengamatan C3 adalah pasangan (item, partisi), dikelompokkan per teks.
- Unit resampling C1–C3 adalah klaster kemiripan leksikal 0,8.
- Partisi yang tumpang-tindih tidak dihitung sebagai informasi independen. Korelasi deteksi item yang sama antarpartisi adalah 0,81–0,88 (PS `A.consistency`).

### 3.1 C1: sensitivitas deteksi terhadap penghapusan near-duplicate

**Klaim revisi.**
> Dengan TEST tetap, penghapusan near-duplicate item uji dari data latih menurunkan kinerja deteksi lebih besar daripada penghapusan acak dalam jumlah sama. Sekitar separuh penurunan bersih itu juga muncul bila sejumlah sama baris paling mirip TEST di bawah 0,8 yang dihapus. Penurunan mengikuti kemiripan latih secara bertingkat.

Status: estimasi untuk EMSCAD-linear; konfirmatori hanya untuk model atau data baru.

**RQ1.** Seberapa besar komponen total, ukuran, generik, dan spesifik (§2.7), dan apakah komponen spesifik masih positif untuk model selain TF-IDF+LinearSVC?

**H1.1 (per encoder baru atau dataset baru; dibekukan sebelum dijalankan) [estimasi/deskriptif menurut KEP RV3(b) dan §2 G5].**

Label ini berlaku untuk EMSCAD-linear dan untuk encoder. KEP RV3(b) menurunkan H1.1 menjadi estimasi tanpa syarat daya, karena kontras NEXT-NEAREST − PURGED tidak diagnostik (KEP §2 G5); daya yang lebih besar tidak memperbaiki hal itu. Spesifikasi di bawah dipertahankan sebagai catatan desain. Pemulihan menjadi uji tidak tersedia di G0b; hanya H3.1 yang dapat dipulihkan (KEP §3; §0). Uji H1.1 di masa depan memerlukan praregistrasi baru dengan kontras yang diagnostik (L1/L2, §3.7) dan daya yang cukup.

| Elemen | Isi |
|---|---|
| Estimand | Rata-rata berpasangan Δ_spesifik = M(NEXT-NEAREST) − M(PURGED), ko-primer AP dan recall pada FPR 1% |
| Arah | > 0 |
| Unit | lipatan/partisi berpasangan |
| Resampling | pembagian ulang dan klaster |
| Uji dan IK | IK 95% dari SE gabungan: SE NB untuk variasi pembagian ulang, ditambah kuadratik SE bootstrap klaster dengan model tetap untuk variasi populasi uji (PS §B). Bootstrap klaster bersarang dengan pelatihan ulang lebih disukai, tetapi belum dikalibrasi (§3.7, eksperimen L2). |
| Aturan IUT | kedua metrik harus "didukung"; tidak perlu koreksi |
| SESOI | 0,03 AP dan 0,05 recall (dasar di bawah) |

Dasar SESOI 0,03 AP / 0,05 recall:
- sekitar dua kali SD FULL antarpartisi (0,0141 AP; 0,0235 recall; PS `B.decomposition_next_nearest.sesoi_basis_full_sd_across_partitions`);
- setara dengan ambang "terbantah" v1 (V1, H1a).

**Daya H1.1.**
- Model linear, K = 30, NB saja: MDE80 0,039 AP; daya pada SESOI 0,57 (PS `B.decomposition_next_nearest.table.ap`, komponen spesifik).
- Dengan SE gabungan: MDE80 0,089 AP (0,0892; recall 0,1416).
- Daya pada SESOI untuk uji sebagaimana dispesifikasikan (SE gabungan, IUT dua metrik, ekor atas): ≈ 0,155 AP dan ≈ 0,166 recall; daya gabungan IUT ≤ 0,155 (PA `H1_1`). Angka 0,57 di atas berlaku untuk NB saja dan AP saja; untuk recall NB saja 0,621 (PS §B).
- Encoder 3 × 5-lipatan, NB saja, SD sama dengan linear: MDE80 0,041 AP; dengan SD 2×: 0,082 (PS `B.encoder_planning`). Komponen klaster untuk encoder **belum ditetapkan**.
- Kesimpulan: dengan desain apa pun yang terjangkau, efek spesifik sebesar SESOI tidak dapat dideteksi dengan daya 80%. "Didukung" hanya realistis untuk efek ≥ sekitar 0,04–0,09 AP.

**Margin "tidak ada" yang dapat dicapai (TOST 80%)** (PS `tost_margin80_nb`, `tost_margin80_combined`):

| Komponen | NB saja | SE gabungan |
|---|---|---|
| Spesifik | 0,041 AP | 0,093 AP |
| Bersih-dari-acak | 0,031 AP | 0,0705 AP |

Semua margin ini lebih besar dari SESOI. Maka hasil "tidak ada" hanya dinyatakan sebagai "tidak ada efek ≥ m_capai".

**H1.2 (estimasi untuk EMSCAD-linear).** Dilaporkan dengan IK NB dan IK gabungan (PS §B):

| Komponen | AP (IK gabungan 95%) | Recall pada FPR 1% (IK gabungan 95%) | Sumber rasio SE klaster |
|---|---|---|---|
| Total | 0,088 [0,040; 0,135] | 0,130 [0,053; 0,207] | bootstrap klaster sendiri |
| Ukuran | 0,013 [0,006; 0,020] | 0,0195 [0,008; 0,031] | bootstrap klaster sendiri |
| Bersih-dari-acak | 0,075 [0,028; 0,122] | 0,111 [0,035; 0,186] | bootstrap klaster sendiri |
| Generik | 0,034 [0,008; 0,060] | 0,059 [0,006; 0,111] | rasio kontras bersih (asumsi) |
| Spesifik | 0,041 [−0,021; 0,103] | 0,052 [−0,047; 0,151] | rasio kontras bersih (asumsi) |
| Porsi eksak | 0,32 (R2 §6.1) | 0,34 (R2 §6.1) | tanpa IK |

Estimasi titik dan SD per komponen berasal dari R4-json. Kunci IK: PS `B.decomposition_next_nearest.table.<metrik>.<komponen>.ci95_combined`, dengan sumber rasio di `cluster_ratio_from`.

Untuk kontras primer R2, IK persentil bootstrap klaster global 95% adalah [0,036; 0,120] AP (PS `B.global_cluster_bootstrap.table["delta_leak_R|ap"].cluster_percentile_95`). Tanda kontras bersih-dari-acak tetap positif di bawah ketidakpastian klaster.

**H1.3 (prediksi invariansi; konfirmatori hanya bila prediksi L1 (§3.7) dan margin RV3(h) terpenuhi dan di-*commit* sebelum hasil L1 ada; selain itu deskriptif, KEP §6).**
- Hipotesis: recall per kondisi baru dapat diprediksi dari distribusi s_c kondisi itu dan kurva recall–kemiripan FULL.
- Selisih teramati − prediksi berada dalam ±0,02 recall (TOST 90%).
- Bila terdukung, komponen "spesifik" tidak memerlukan penjelasan di luar kemiripan.
- Daya H1.3: **belum ditetapkan** (membutuhkan simulasi bootstrap atas eksperimen L1). Margin TOST yang dapat dicapai harus dihitung sebelum ±0,02 dibekukan (KEP RV3(h)).
- Konfirmatori hanya untuk kondisi yang belum ada di R2: NEXT-NEAREST(τ) untuk semua τ, serta PURGED/CONTROL-R untuk τ ∈ {0,3; 0,4; 0,5}. Kondisi τ ≥ 0,6 untuk PURGED/CONTROL-R sudah dijalankan di R2 (R2 §6.2), jadi tidak buta dan hanya eksploratif.

**Multiplisitas C1.** Satu uji konfirmatori per model/dataset baru (IUT atas dua metrik). Antar-model: Holm dalam keluarga C1. Semua kontras lain (τ, model M2–M4, char5, EQUALISED) adalah ketahanan tanda, bukan konfirmasi (R4 §6).

### 3.2 C2: prevalensi BTDM di antara fraud EMSCAD

**Klaim revisi.**
> Kami mengestimasi, dengan presisi yang dinyatakan, proporsi teks fraud EMSCAD yang tidak memuat BTDM (π0), berdasarkan anotasi manusia ganda, independen, dan buta. Kami juga mengestimasi spesifisitas bukti itu terhadap posting sah.

Rumusan "anotasi/tipologi pertama" dilarang (MPA §(c) C2).

**RQ2.** Berapa π0 (berbobot teks dan berbobot klaster)? Apakah BTDM lebih sering pada fraud daripada pada posting sah?

**Gerbang κ-pilot (prasyarat, bukan hipotesis; dahulu "gerbang G1").**
- Pilot n = 150 teks, satu teks per klaster, dua anotator.
- Lulus bila batas bawah satu sisi 95% κ (SE Fleiss–Cohen–Everitt) ≥ 0,40. κ̂, AC1, dan PABAK dilaporkan.
- Bila gerbang κ-pilot lulus tetapi κ̂ < 0,60, uji arah H2.1 tetap dijalankan, karena galat simetris membuatnya konservatif. Estimasi titik π0 lalu dilaporkan bersama pita ketat–longgar dan peringatan bias: pada κ 0,45 dan π0 0,7, bias −0,024 dan cakupan 0,85 (PS §C).
- Bila gerbang κ-pilot gagal setelah satu revisi *codebook*, C2 dan C3 tidak diuji secara konfirmatori. Menurut aturan yang dikunci di KEP RV5, arah BTDM (C2, C3, dan κ pengode C5) lalu NO-GO, dan inti C2 berakhir. Peralihan ke C4 hanya tersedia bila C4 belum berakhir dan peralihan inti satu kali belum dipakai (KEP §6, butir "Setelah pilot gagal"). Tanggal batas baru menurut catatan pasca-pilot (prasyarat G0b) dihitung dari saat pilot gagal dan mengikuti aturan RV7(d); RV8 serta G0b untuk inti C4 wajib sebelum tanggal itu (§3.4). Bila peralihan tidak tersedia atau tidak dipilih, arah ini NO-GO saat pilot gagal; bila RV8 atau G0b inti C4 tidak selesai sebelum tanggal batas baru, NO-GO saat tanggal itu lewat; bila inti C4 berakhir lebih awal, NO-GO saat itu. Pada NO-GO, pivot B atau D dinilai. Pilot tanpa hasil pada tanggal batas pilot (KEP RV7(c)) dihitung gagal. Bab replikasi C1 dan pivot D tetap diizinkan sebagai produk sampingan non-baru dalam semua kasus (KEP §3).
- Himpunan tempat κ dihitung harus dinyatakan di protokol (KEP RV5). Karakteristik operasi di bawah dihitung untuk 150 teks fraud yang independen (satu per klaster), dengan prevalensi bukti 0,35 dan 0,5 (PS §D). Pilot berisi 200 teks termasuk 50 teks sah, dan prevalensi bukti 0,2 belum ada di grid PS §D.

Karakteristik operasi gerbang (PS §D, n = 150):

| κ sejati | Aturan revisi (batas bawah ≥ 0,40): P(lulus) | Aturan v1 (κ̂ ≥ 0,60): P(lulus) |
|---|---|---|
| 0,4 | 0,06 | — |
| 0,5 | 0,41–0,42 | 0,07–0,08 |
| 0,6 | 0,87–0,90 | 0,50 (lempar koin) |
| 0,7 | 1,00 | 0,95 |

Pada n = 100 dan κ 0,6, aturan revisi lulus 0,76–0,78.

**H2.1 (konfirmatori, bersyarat gerbang κ-pilot).**

| Elemen | Isi |
|---|---|
| Estimand | π0 berbobot teks pada label teradjudikasi, dengan sensus 713 teks |
| Arah | π0 > 0,5 (dipertahankan dari v1 H2) |
| Unit | teks |
| Resampling | klaster |
| Uji dan IK | IK 95% bootstrap klaster |
| Keputusan | didukung bila batas bawah > 0,50; terbalik bila batas atas < 0,50; inkonklusif selainnya; pita ketat–longgar dilaporkan sebagai sensitivitas |
| SESOI | ±0,10 di sekitar 0,5 |

Alasan memakai ambang 0,5: kesalahan klasifikasi simetris dan non-diferensial menarik estimasi ke 0,5. Maka uji terhadap 0,5 konservatif terhadap galat ini. Kesalahan asimetris dapat melanggarnya; analisis sensitivitasnya disimulasikan di KEP RV3(i) sebelum G0b, lalu diperiksa lagi di pilot.

Alasan SESOI ±0,10: "mayoritas" bermakna praktis bila π0 ≥ 0,6 atau ≤ 0,4. Hasil "didukung" dengan batas bawah > 0,60 dilaporkan sebagai mayoritas yang bermakna praktis; batas bawah antara 0,50 dan 0,60 dilaporkan sebagai mayoritas yang belum tentu bermakna praktis. Rentang heuristik terdahulu sangat lebar:
- regex "tanpa isyarat" 68,0–78,8% (R3 RP98, SENSITIVE);
- LLM 0-flag pada 15 dari 556 fraud (`AR/residual_B` `items[1]`).

Wilayah "tidak ada" tidak relevan untuk uji arah ini.

Mengapa aturan v1 diubah. Aturan v1 mensyaratkan batas bawah > 0,5 pada definisi ketat **dan** longgar (V1 H2). Pada π0 = 0,7, peluang "didukung" menurut aturan itu (PS §C, sensus ρ = 0,9):

| κ | P("didukung") aturan v1 |
|---|---|
| 0,27 | 0,000 |
| 0,45 | 0,097 |
| 0,6 | 0,828 |

Pada π0 = 0,7, aturan revisi memberi P(IK > 0,5) = 1,000 untuk semua κ ≥ 0,27. Pada π0 = 0,5, nilainya 0,01–0,04, yaitu galat tipe I satu sisi (PS §C).

**Presisi H2.1.** Pada κ ≥ 0,6, sensus memberi setengah-lebar 0,041–0,054 (ρ 0,5–0,9) dan cakupan 0,92–0,96 (PS §C). Desain lain (PS §C, tabel desain, π0 = 0,5, κ = 1):

| Desain | Setengah-lebar |
|---|---|
| Sampel acak 300 teks | 0,063–0,069 |
| Sampel acak 500 teks | 0,051–0,059 |
| Wakil klaster 300 | 0,057 |
| Wakil klaster 519 | 0,043 (berbobot klaster) |

Pada κ 0,27–0,31, bias −0,045 sampai −0,051 dan cakupan 0,36–0,51 bila π0 = 0,7. Menambah butir tidak memperbaikinya.

**H2.2 (konfirmatori, bersyarat gerbang κ-pilot; spesifisitas). Dengan 300 teks sah, H2.2 kurang daya; desainnya dipilih pengguna di KEP RV7(e), sebelum G0b (lihat "Daya H2.2" dan "Pilihan desain H2.2" di bawah).**

| Elemen | Isi |
|---|---|
| Estimand | P(E = 1 \| fraud) − P(E = 1 \| sah) |
| Arah | > 0 |
| Unit | teks |
| Resampling | klaster (fraud), teks (sah) |
| IK | bootstrap klaster 95% |
| SESOI | 0,10 |
| Keputusan | empat hasil; "tidak ada" hanya sebagai "tidak ada efek ≥ m_capai" (0,124–0,151 pada 300 sah, κ 0,45; §3.0); aturan IK ⊂ ±0,10 hanya dapat dipakai bila jalur (i) dipilih dan simulasi RV3(e) menunjukkan margin yang dapat dicapai ≤ 0,10 pada tingkat IK menurut RV3(f) |

Pembanding untuk SESOI 0,10: selisih regex lima keluarga sekitar 0,06 (R3 RP71).

**Daya H2.2** (pendekatan normal, PA `H2_2`; harus diganti simulasi RV3(e)). Asumsi PA: π0 = 0,5; lengan sah berupa sampel acak sederhana dengan efek desain 1 (asumsi, tidak dimodelkan); galat label simetris dengan akurasi teradjudikasi PS §C pada kedua lengan, sehingga selisih teramati = (2a − 1) × selisih benar; ρ (korelasi dalam-klaster label bukti) belum diukur.

- **n fraud efektif.** Untuk estimand berbobot teks (sensus 713 teks), n efektif 474 pada ρ 0,5 dan 329 pada ρ 0,9, dengan pita pembulatan 323–485. Angka ini diturunkan dari setengah-lebar dengan label benar di PS §C (`halfwidth_truth_labels` 0,045 dan 0,054). Satu teks per klaster (519 teks) memberi n efektif 519 berapa pun ρ, tetapi estimandnya lain: proporsi klaster, bukan proporsi teks.
- **Atenuasi 2a − 1:** 0,748 (κ 0,31), 0,856 (κ 0,45; skenario κ 0,45 adalah interpolasi tanpa sumber di PS §C), 0,93 (κ 0,6), 1,0 (tanpa galat label).
- **MDE80 pada skala benar, 300 teks sah, α Holm 0,025** (langkah pertama keluarga C2 dua uji):

| κ | Sensus, ρ 0,5 | Sensus, ρ 0,9 | Berbobot klaster (519) |
|---|---|---|---|
| 0,45 | 0,131 | 0,141 | 0,129 |
| 0,6 | 0,120 | 0,130 | 0,118 |
| Tanpa galat label | 0,112 | 0,121 | 0,110 |

- Pada α 0,05 tanpa galat label: 0,102 / 0,110 / 0,100. Angka lama di dokumen ini, MDE80 0,088–0,102 untuk 519–713 teks fraud dan 300 teks sah pada p 0,3–0,5 (PS `F.two_proportion_mde80`; 0,077–0,102 bila p 0,2 ikut), karena itu terlalu optimistis: angka itu memakai n efektif 519–713 dan mengabaikan Holm serta galat label.
- **MDE80 ≤ SESOI 0,10 pada α 0,025** membutuhkan sekitar 1.000 teks sah pada κ 0,45, untuk sensus dengan ρ 0,5 (0,100, tepat di batas; pita pembulatan PA 0,099–0,101) maupun untuk desain berbobot klaster (0,097). Pada κ 0,6, 1.000 teks sah memberi 0,092 / 0,105 / 0,089 (sensus ρ 0,5 / sensus ρ 0,9 / berbobot klaster). Untuk sensus dengan ρ 0,9 pada κ 0,45, SESOI tidak tercapai bahkan dengan 2.000 teks sah (0,107; batas bawah dengan teks sah tak terbatas 0,099). Pada κ 0,31 dan ρ 0,9 batas bawahnya 0,114, jadi SESOI tidak dapat dicapai.
- **Margin "tidak ada" yang dapat dicapai** (TOST, daya 80% pada selisih nol), 300 teks sah, κ 0,45: 0,124–0,136 untuk IK 90% (α 0,05) dan 0,137–0,151 untuk IK 95% (α 0,025). Semuanya di atas SESOI 0,10, jadi hasil "tidak ada" hanya dapat dinyatakan sebagai "tidak ada efek ≥ m_capai" (§3.0).

**Pilihan desain H2.2** (dipilih pengguna di KEP RV7(e), sebelum G0b; KEP RV3(e)):

- **(i) H2.2 berdaya.** Sekitar 1.000 teks sah, ditambah estimand berbobot klaster atau sensus berbobot teks yang lolos pada ρ 0,9, dengan biaya yang dikonfirmasi di RV5. Bila anggaran dan tenaga untuk jalur ini tidak dapat dikonfirmasi di RV5, pengguna mengganti pilihannya menjadi (ii) secara tertulis sebelum RV5 ditutup (KEP RV7(e)). Bila simulasi RV3(e) tidak memberi MDE80 ≤ 0,10 dengan n sah dalam anggaran itu, jalurnya juga dicatat sebagai (ii) (kriteria keluar KEP RV3). ρ_E baru dapat diukur setelah anotasi: pilot κ hanya memuat satu teks per klaster (KEP RV5), dan §3.3 memeriksanya pada 50 klaster dengan dua anggota yang dianotasi. Karena itu sebelum G0b sensus dinilai pada ρ 0,9. Pada κ 0,45 sensus ρ 0,9 tidak mencapai 0,10 bahkan dengan 2.000 teks sah, sehingga menurut PA jalur ini praktis berarti desain berbobot klaster. Aritmetika dengan asumsi §5 (2–4 menit per teks, 2 anotator): 713 + 1.000 = 1.713 teks ≈ 114–228 jam; 519 + 1.000 = 1.519 teks ≈ 101–203 jam; lawan 68–135 jam pada rencana 713 + 300. Semuanya ditambah adjudikasi. Bila hanya 519 wakil klaster yang dianotasi, H2.1 juga menjadi berbobot klaster (§5, catatan desain hemat).
- **(ii) H2.2 deskriptif.** G2 untuk C2 lalu dinilai ulang di G0b, karena signifikansi C2 hanya bertumpu pada H2.1 dan deskripsi π0.
- Dalam kedua pilihan, simulasi RV3(e) tetap wajib, karena PA hanya pendekatan normal. Jalur (i) menambah beban anotasi; jalur (ii) melemahkan alasan signifikansi C2. Tidak ada pilihan yang membuat C2 lebih mudah lolos G0b.

**Multiplisitas C2.** H2.1 dan H2.2 dalam satu keluarga Holm (dua uji). Langkah pertama Holm memakai α 0,025; daya H2.2 di atas sudah dihitung pada tingkat itu. Tingkat IK yang sesuai untuk aturan keputusan belum ditetapkan (KEP RV3(f); §3.6).

**Deskriptif C2.**
- Jenis bukti per kategori.
- π0 berbobot klaster.
- Pita ketat–longgar.
- "Bukti karena ketiadaan".
- Stratifikasi menurut tipe Naudé (eksploratif; R5 tidak memiliki statistik kesepakatan).

### 3.3 C3: deteksi menurut BTDM dan kemiripan latih

**Klaim revisi.**
> Di antara item fraud uji yang kemiripan latihnya rendah (s < 0,3), recall pada FPR 1% lebih tinggi untuk teks dengan BTDM daripada tanpa BTDM.

Hubungan dengan penghapusan near-duplicate dan interaksi dilaporkan secara deskriptif.

**RQ3.** Apakah deteksi berbasis TF-IDF di luar wilayah kemiripan tinggi berasosiasi dengan keberadaan BTDM?

**H3.1 (satu-satunya uji C3 yang dispesifikasikan sebagai konfirmatori; bersyarat gerbang κ-pilot) [deskriptif menurut KEP §3/RV3 kecuali RV3 menunjukkan MDE80 ≤ SESOI dan hasil itu di-*commit* sebelum hasil H3.1 ada].**

MDE80 0,172–0,281 berada jauh di atas SESOI 0,10 (tabel daya di bawah). Spesifikasi dipertahankan agar dapat dipulihkan bila simulasi ulang RV3(c) menunjukkan MDE80 ≤ SESOI 0,10 dan hasil itu di-*commit* sebelum hasil H3.1 ada (KEP §3, §6; kriteria keluar RV3).

| Elemen | Isi |
|---|---|
| Estimand | recall(E = 1) − recall(E = 0) di antara observasi FULL dengan s_FULL < 0,3 (recall rata-rata 0,672; 281 teks dalam 270 klaster; PS `A.strata`, `E.calibration`) |
| Arah | > 0 |
| Unit | (item, partisi), dikelompokkan per teks |
| Resampling | klaster |
| Uji dan IK | IK 95% bootstrap klaster (B ≥ 2.000); SE linearisasi divalidasi terhadap bootstrap dengan rasio rata-rata 1,005 (PS `E.linearisation_check`) |
| SESOI | 0,10 (ambang v1 H3a) |
| Keputusan | empat hasil |

SESOI 0,10 sama dengan sekitar 3,4 item uji per partisi (34,3 observasi per partisi; PS `A.strata`).

**Daya H3.1** (PS `E.mde`, `E.type1_error_alpha05_main_grid`, `E.upper_tail_rate_alpha05_main_grid`):

| κ | MDE80 (π1 0,2–0,65) |
|---|---|
| 1,0 | 0,172–0,195 |
| 0,8 | 0,177–0,202 |
| 0,6 | 0,188–0,220 |
| 0,4 | 0,215–0,241 |
| 0,27 | 0,250–0,281 |

- Setengah-lebar IK sekitar 0,11–0,15.
- Galat tipe I dua sisi (nominal 0,05): 0,032–0,078, rata-rata 0,054 (`E.type1_error_alpha05_main_grid`). Laju satu sisi, hanya batas bawah > 0 (nominal 0,025): 0,014–0,046 (`E.upper_tail_rate_alpha05_main_grid`). Uji pendekatan normal sedikit liberal ketika bukti jarang: pada π1 = 0,2 laju dua sisinya 0,060–0,078 (PS `E.main`, `h31.p_reject_two_sided` pada θ = 0).
- P(tidak ada, ±0,10) ≤ 0,022 di seluruh grid.

Konsekuensinya, efek sebesar SESOI (0,10) hanya punya daya 0,18–0,39, atau 0,25–0,39 bila κ ≥ 0,6 (PS `E.main`, θ = 0,10). Hasil inkonklusif adalah hasil paling mungkin bila selisih sebenarnya sekitar 0,10. Hasil "tidak ada" harus dilaporkan sebagai batas atas IK, bukan sebagai temuan nol.

**Desain anotasi untuk H3.1** (PS §E, skenario samping, θ = 0,2, κ = 1):

| Desain | Teks dibaca | Daya H3.1 |
|---|---|---|
| Sensus | 713 | 0,922 |
| Wakil klaster dengan propagasi | 519 | 0,898 |
| Tertarget (wakil klaster + semua teks berkemiripan rendah) | sekitar 618 | 0,892 |
| Sampel 300 | 300 | 0,606 |

Wakil klaster dengan propagasi bergantung pada asumsi bahwa label bukti homogen dalam klaster (ρ_E). Asumsi itu harus diperiksa pada 50 klaster dengan dua anggota yang dianotasi. Rekomendasi: sensus, atau desain tertarget bila anggaran terbatas.

**H3.2 (eksploratif; diturunkan dari konfirmatori).**
- Di antara observasi terekspos: [(CONTROL-R − PURGED) | E = 0] − [(CONTROL-R − PURGED) | E = 1].
- Hanya 55,6% observasi terekspos benar-benar turun ke s < 0,3 di PURGED. Efek sejati karena itu terencerkan sekitar 0,56θ.
- MDE80 > 0,30 untuk semua skenario.
- Galat tipe I dua sisi 0,070–0,148, rata-rata 0,092 (`E.type1_error_alpha05_main_grid`); satu sisi sampai 0,12 bila bukti jarang (sel kecil; `E.upper_tail_rate_alpha05_main_grid`).

**H3.P (eksploratif).**
- Selisih bukti di antara observasi PURGED dengan s_PURGED < 0,3 (418 teks, 332 klaster).
- Dayanya justru lebih rendah dari H3.1 (MDE80 0,26–0,28 pada κ = 1). Penjelasan yang mungkin: teks yang semula terekspos terkonsentrasi di sedikit klaster (316 teks dalam 130 klaster; PS `A.strata`), sehingga bobot observasinya timpang. Penjelasan ini tidak diuji terpisah.

**Interaksi (deskriptif).** Selisih bukti strata rendah dikurangi strata terekspos. Praktis sama dengan H3.1 karena plafon (§1.3).

**Perancu yang harus dilaporkan.**
- Item strata rendah lebih pendek (median 179 kata lawan 304 di strata menengah).
- 89,2% memiliki profil kosong (PS `A.strata`).
- Selisih bukti dapat mencerminkan panjang atau metadata. Laporkan selisih terstratifikasi menurut tersil panjang (eksploratif; padanan V1 H3b).

**Multiplisitas C3.** Satu uji konfirmatori (H3.1), sehingga tidak ada koreksi dalam keluarga. Bila H3.2 dipertahankan sebagai konfirmatori, Holm dua uji. Daya H3.1 pada α 0,025 ditunjukkan di PS `E.mde` (kolom .025); MDE80 naik 0,012–0,037.

**Encoder.** Recall encoder di strata rendah tidak diketahui, sehingga daya H3.1 untuk encoder **belum ditetapkan**.

### 3.4 C4: set kontras tulisan tangan dengan kontrol tiruan benign

**Klaim revisi.**
> Pada set kontras yang ditulis tangan, yaitu posting sah yang disisipi konten scam (+) dan tiruan benign (h) dari penulis yang sama, detektor terlatih EMSCAD jarang berubah keputusan pada sisipan scam. LLM lebih sering berubah keputusan pada sisipan scam, tetapi juga pada tiruan benign.

Status: tidak dapat diuji di Fase 0 karena membutuhkan penulisan. **Bagian ini berlaku hanya bila RV7(b) = C4, dan diperbaiki di RV8** (KEP §6). G2–G4 untuk C4 belum dinilai.

**H4.1 (per detektor, konfirmatori; diperbaiki setelah verifikasi independen).**

Estimand lama, flip bersih = flip(+) − flip(h) dengan aturan "didukung bila batas atas < 0,20", tidak dapat membedakan detektor yang buta dari detektor yang berubah keputusan pada semua varian: keduanya memberi flip bersih rendah. Karena itu:

| Elemen | Isi |
|---|---|
| Estimand | flip(+) dan false-flip(h) per detektor, ko-primer |
| Arah | keduanya rendah, < 0,20 |
| Unit | posting benih; varian bersarang |
| Resampling | benih |
| IK | bootstrap benih 95% |
| SESOI | 0,20 (ambang v1 H4a) |
| Keputusan | aturan gabungan: didukung bila batas atas flip(+) < 0,20 **dan** batas atas false-flip(h) < 0,20. Aturan "terbantah" dan daya untuk ICC 0,1–0,5 ditetapkan di RV8 **[BELUM]** |

**H4.3 (baru).** Kontras berpasangan encoder − linear dalam flip(+), pada false-flip yang dikendalikan, dengan bootstrap klaster benih. Daya **[BELUM]** (RV8).

**H4.2.**

| Elemen | Isi |
|---|---|
| Estimand | false-flip LLM pada tiruan benign |
| Arah | > 0,05 |
| Unit | tiruan benign, bersarang dalam benih |
| Resampling | benih |
| IK | Clopper–Pearson 95% bila satu tiruan per benih; bootstrap benih bila lebih |
| SESOI | 0,05 (ambang v1 H4b) |
| Keputusan | didukung bila batas bawah > 0,05; terbantah bila deteksi sisipan ≥ 0,90 dan batas atas false-flip < 0,05 (v1 H4b); inkonklusif selainnya |

**Presisi** (PS §F):
- 450 varian dalam 150 benih × 3 keluarga: efek desain 1,2–2,0 untuk ICC 0,1–0,5; n efektif 225–375; setengah-lebar Wilson pada p = 0,05 adalah 0,022–0,029.
- Tanpa kejadian pada 150 tiruan: batas atas 97,5% Clopper–Pearson 0,024.
- Tanpa kejadian pada 450: batas atas 0,008.

Ukuran efek dan ICC sebenarnya **belum ditetapkan**.

**Multiplisitas C4.** Holm atas semua uji per-detektor dalam keluarga C4. Apakah H4.3 masuk keluarga konfirmatori ditetapkan di RV8.

### 3.5 C5: lowongan palsu Indonesia yang kepalsuannya ditetapkan di luar teks

**Klaim revisi.**
> Pada cek fakta lowongan palsu Indonesia, proporsi butir yang kepalsuannya ditetapkan pemeriksa fakta lewat bantahan pemberi kerja atau kanal resmi, dan teksnya tanpa BTDM, diestimasi dengan presisi yang dinyatakan.

**Data.**
- 254 butir lowongan Mafindo (R3 RP51).
- 142 tampak verbatim; 106 di antaranya ≥ 30 kata (RP52).
- Heuristik regex: 81,1% bertumpu pada klarifikasi atau kanal resmi (RP55). Ini bukan koding manusia.

**H5.1 (bersyarat κ pengode) [deskriptif; KEP §3 menetapkan C5 NO-GO sebagai uji konfirmatori].**

Label ini tidak bergantung pada daya: kerangka sampel C5 dipilih menurut hasil (KEP §3). MDE80-nya juga di atas SESOI. Dengan pendekatan normal satu sampel, MDE80 ≈ (1,960 + 0,842) × 0,5 / √n, yaitu 0,118 pada n = 142 dan 0,136 pada n = 106, di atas SESOI 0,10 (aritmetika; nilai z baku untuk α 0,05 dua sisi dan daya 0,8).

| Elemen | Isi |
|---|---|
| Estimand | proporsi butir dengan kepalsuan ditetapkan di luar teks dan E = 0 |
| Arah | > 0,5 |
| Unit | butir cek fakta (butir duplikat digabung) |
| Resampling | butir |
| Uji dan IK | arah terhadap 0,5; Wilson 95% |
| SESOI | ±0,10 (alasan sama dengan H2.1) |
| Keputusan | didukung bila batas bawah > 0,5; terbalik bila batas atas < 0,5; inkonklusif selainnya |

**Presisi** (PS §F; R3 RP61):

| n | Setengah-lebar pada p = 0,5 |
|---|---|
| 254 | 0,061 |
| 142 | 0,081 |
| 106 | 0,094 |

Proporsi yang dikode manusia **belum ditetapkan**.

### 3.6 Keluarga multiplisitas

- Setiap klaim (C1–C5) adalah keluarga terpisah dengan sumber data terpisah. Holm diterapkan dalam keluarga.
- Uji konfirmatori:

| Keluarga | Uji yang dispesifikasikan sebagai konfirmatori | Status setelah verifikasi independen |
|---|---|---|
| C1 | H1.1 per model baru, IUT atas dua metrik; H1.3 | H1.1: [estimasi/deskriptif menurut KEP RV3(b) dan §2 G5]; H1.3: konfirmatori hanya bila hash prediksi L1 dan RV3(h) terpenuhi dan di-*commit* sebelum hasil L1 ada, selain itu deskriptif (KEP §6) |
| C2 | H2.1, H2.2 | H2.2 kurang daya pada 300 teks sah; pengguna memilih H2.2 berdaya (sekitar 1.000 teks sah) atau deskriptif di KEP RV7(e), sebelum G0b (§3.2; KEP RV3(e)) |
| C3 | H3.1 | [deskriptif menurut KEP §3/RV3 kecuali RV3 menunjukkan MDE80 ≤ SESOI dan hasil itu di-*commit* sebelum hasil H3.1 ada] |
| C4 | H4.1 per detektor, H4.2 (H4.3 menurut RV8) | hanya bila RV7(b) = C4; diperbaiki di RV8 |
| C5 | H5.1 | [deskriptif; KEP §3 menetapkan C5 NO-GO sebagai uji konfirmatori] |

- Sebagai sensitivitas untuk penelaah, juga dilaporkan Holm atas semua uji konfirmatori sekaligus. Itu satu keluarga sekitar 6 + k uji, dengan k = jumlah model baru di C1 dan C4.
- **Holm belum diterapkan pada aturan keputusan.** Keluarga Holm dinyatakan, tetapi aturan keputusan §3.0 masih memakai IK 95%, dan sebagian besar MDE dihitung pada α 0,05. Pengecualiannya H2.2 (PA, α 0,025) dan H3.1 (PS `E.mde`, kolom .025). Untuk setiap keluarga, tingkat IK yang disesuaikan (misalnya 97,5% untuk langkah pertama dari dua) atau aturan berbasis nilai p ditetapkan di RV3(f), lalu MDE80 dihitung pada α itu (KEP §6).
- Semua yang lain eksploratif dan diberi label demikian: H1.2 pada EMSCAD-linear, H3.2, H3.P, interaksi, kontras τ dan model linear lain, tipe Naudé.

### 3.7 Eksperimen linear yang menentukan (spesifikasi; tidak dijalankan di Fase 0)

**L1. Penghapusan bertingkat dengan prediksi invariansi.**
- Untuk τ ∈ {0,3; 0,4; 0,5; 0,6; 0,7}, jalankan PURGED(τ), NEXT-NEAREST(τ), dan CONTROL-R(τ) untuk M1 pada 30 partisi R2. Kondisi τ ≥ 0,6 untuk PURGED/CONTROL sudah ada di R2; NEXT-NEAREST(τ) belum.
- H1.3 konfirmatori hanya untuk kondisi yang belum ada di R2, dan hanya bila hash prediksi L1 dan RV3(h) terpenuhi dan di-*commit* sebelum hasil L1 ada (selain itu deskriptif; KEP §6); kondisi τ ≥ 0,6 untuk PURGED/CONTROL-R bersifat eksploratif.
- Sebelum menjalankan, bekukan prediksi recall per kondisi:

  r̂(c) = Σ_bin n_bin(c) · r_FULL(bin) / Σ n_bin(c)

  dengan r_FULL dari PS §A2. Bin s_c dihitung dari baris latih kondisi c, tanpa melatih model.
- Uji H1.3: |teramati − r̂| ≤ 0,02 (TOST 90%, bootstrap klaster).
- Hasil yang menentukan:
  - Bila H1.3 terdukung untuk PURGED dan NEXT-NEAREST, istilah "spesifik-near-duplicate" kehilangan isi substantif: kemiripan latih menjelaskan semuanya.
  - Bila tidak, ada komponen di luar kemiripan.
- Biaya CPU sebanding dengan langkah R2 dan R4. Langkah 90 sekitar 1,5 menit per partisi (`research/phase0/run_all.sh`, komentar R4).

**L2. Bootstrap klaster bersarang dengan pelatihan ulang.**
- Untuk B = 200 sampel ulang klaster (semua baris satu klaster ikut bersama), jalankan FULL, PURGED, CONTROL-R, NEXT-NEAREST pada satu partisi tetap.
- Tujuan: mengkalibrasi SE tingkat klaster untuk komponen spesifik, menggantikan asumsi skala di PS §B.
- Hasilnya menentukan apakah IK gabungan [−0,021; +0,103] terlalu lebar atau terlalu sempit.

---

## 4. Tabel konsistensi

Penanda **[BELUM]** berarti sel belum dapat ditetapkan dengan bukti yang ada.

| RQ | Hipotesis | Estimand | Unit (resampling) | Uji | IK | SESOI | Daya / MDE80 | Keluarga | Aturan keputusan |
|---|---|---|---|---|---|---|---|---|---|
| RQ1 | H1.1 (model/data baru) [estimasi/deskriptif menurut KEP RV3(b) dan §2 G5] | Δ_spesifik, AP dan rec@FPR1% | partisi/lipatan berpasangan (pembagian ulang + klaster) | IUT dua metrik | SE NB ⊕ SE klaster; bootstrap bersarang lebih disukai **[BELUM dikalibrasi]** | 0,03 AP; 0,05 recall | linear K = 30: 0,039 (NB) / 0,089 (gabungan) AP; daya pada SESOI dengan SE gabungan 0,155 AP / 0,166 recall, IUT ≤ 0,155 (PA); encoder 3 × 5-lipatan: 0,041–0,082 AP (NB saja); komponen klaster encoder **[BELUM]** | C1 (Holm antarmodel; tingkat IK menurut RV3(f)) | empat hasil; "tidak ada" hanya ≥ m_capai (0,041 NB / 0,093 gabungan AP) |
| RQ1 | H1.2 (estimasi, EMSCAD-linear) | komponen §2.7 | partisi (pembagian ulang + klaster) | — | NB dan gabungan | — | tidak relevan (estimasi) | eksploratif | laporkan IK; tidak ada keputusan |
| RQ1 | H1.3 (konf. hanya bila hash prediksi L1 dan RV3(h) terpenuhi dan di-*commit* sebelum hasil L1 ada, selain itu deskriptif (KEP §6); hanya kondisi yang belum ada di R2) | teramati − prediksi invariansi | partisi (klaster) | TOST | 90% bootstrap klaster | 0,02 recall | **[BELUM]**; margin TOST yang dapat dicapai dihitung sebelum ±0,02 dibekukan (RV3(h)) | C1 | didukung bila IK 90% ⊂ ±0,02 |
| RQ2 | Gerbang κ-pilot | κ (pilot) | teks, satu per klaster | batas bawah satu sisi | FCE 95% | κ ≥ 0,40 | n = 150 teks fraud: P(lulus) 0,87–0,90 pada κ 0,6; 0,06 pada κ 0,4; prevalensi bukti 0,2 **[BELUM]** (RV5) | — | lulus/gagal |
| RQ2 | H2.1 (konf.) | π0 berbobot teks | teks (klaster) | arah vs 0,5 | bootstrap klaster 95% | ±0,10 | setengah-lebar 0,041–0,054 (sensus, κ ≥ 0,6); bias ±0,05 pada κ 0,27–0,31 | C2 (Holm, 2) | didukung bila batas bawah > 0,5; terbalik bila batas atas < 0,5; selainnya inkonklusif |
| RQ2 | H2.2 (konf.) | P(E\|fraud) − P(E\|sah) | teks (klaster/teks) | selisih proporsi | bootstrap klaster 95% | 0,10 | 300 sah, α Holm 0,025, skala benar (PA, pendekatan normal): MDE80 0,129–0,141 (κ 0,45), 0,118–0,130 (κ 0,6), 0,110–0,121 (tanpa galat label); MDE80 ≤ 0,10 butuh sekitar 1.000 sah (berbobot klaster, atau sensus bila ρ sekitar 0,5); simulasi RV3(e) **[BELUM]** | C2 | empat hasil; "tidak ada" hanya ≥ m_capai (0,124–0,151 pada 300 sah, κ 0,45); H2.2 deskriptif bila jalur (ii) dipilih di KEP RV7(e) |
| RQ3 | H3.1 (bersyarat gerbang κ-pilot) [deskriptif menurut KEP §3/RV3 kecuali RV3 menunjukkan MDE80 ≤ SESOI dan hasil itu di-*commit* sebelum hasil H3.1 ada] | recall gap menurut E, s_FULL < 0,3 | (item, partisi) per teks (klaster) | selisih proporsi | bootstrap klaster 95% | 0,10 | 0,17–0,20 (κ ≥ 0,8); 0,19–0,24 (κ 0,4–0,6); 0,25–0,28 (κ 0,27); encoder **[BELUM]** | C3 (tunggal) | empat hasil; "tidak ada" tak tercapai (P ≤ 0,022), laporkan batas atas |
| RQ3 | H3.2 (eksploratif) | (CONTROL − PURGED) \| E=0 − \| E=1, terekspos | (item, partisi) (klaster) | — | bootstrap klaster | — | > 0,30 | eksploratif | deskriptif |
| RQ3 | H3.P (eksploratif) | recall gap menurut E, s_PURGED < 0,3 | (item, partisi) (klaster) | — | bootstrap klaster | — | 0,26–0,28 (κ = 1) | eksploratif | deskriptif |
| RQ3 | Interaksi (deskriptif) | gap rendah − gap terekspos | (item, partisi) (klaster) | — | bootstrap klaster | — | ≈ H3.1 | eksploratif | deskriptif |
| RQ4 | H4.1 (konf., per detektor; hanya bila RV7(b) = C4, diperbaiki di RV8) | flip(+) dan false-flip(h), ko-primer | benih (benih) | batas atas, aturan gabungan | bootstrap benih 95% | 0,20 | setengah-lebar ≈ 0,022–0,029 pada p = 0,05 (450 varian); ukuran efek dan daya untuk ICC 0,1–0,5 **[BELUM]** (RV8) | C4 (Holm) | didukung bila batas atas flip(+) < 0,20 **dan** batas atas false-flip(h) < 0,20; aturan "terbantah" **[BELUM]** (RV8) |
| RQ4 | H4.3 (hanya bila RV7(b) = C4; status menurut RV8) | encoder − linear dalam flip(+), pada false-flip yang dikendalikan | benih (benih) | kontras berpasangan | bootstrap klaster benih | **[BELUM]** | **[BELUM]** | C4 | **[BELUM]** (RV8) |
| RQ4 | H4.2 (konf.; hanya bila RV7(b) = C4; status menurut RV8) | false-flip LLM pada tiruan | benih (benih) | batas bawah | CP/bootstrap benih | 0,05 | batas atas 0,024 bila 0 kejadian pada 150; daya **[BELUM]** | C4 | didukung bila batas bawah > 0,05 |
| RQ5 | H5.1 (bersyarat κ pengode) [deskriptif; KEP §3 menetapkan C5 NO-GO sebagai uji konfirmatori] | proporsi kepalsuan di luar teks ∧ E = 0 | butir (butir) | arah vs 0,5 | Wilson 95% | ±0,10 | setengah-lebar 0,061 (n = 254), 0,094 (n = 106); MDE80 0,118 (n = 142), 0,136 (n = 106) (aritmetika §3.5); κ pengode **[BELUM]** | C5 | didukung bila batas bawah > 0,5; terbalik bila batas atas < 0,5 |

---

## 5. Yang tidak dapat diuji Fase 0, dan studi minimum Fase 1

Fase 0 hanya dapat mensimulasikan label. Semua klaim di bawah membutuhkan data yang belum ada.

Waktu kerja di bawah dihitung dari **asumsi laju yang dinyatakan eksplisit**, bukan dari pengukuran. Panjang teks yang mendasarinya (PS `A.texts`):
- median teks fraud unik 244 kata;
- median posting sah 355 kata.

Laju dan jam harus diganti dengan laju terukur di pilot (gerbang κ-pilot).

### C2 dan C3: membutuhkan label manusia

| Tahap | Butir | Anotator | Waktu (asumsi 2–4 menit per teks per anotator) |
|---|---|---|---|
| Pilot (gerbang κ-pilot) | 150 teks fraud, satu per klaster, ditambah 50 teks sah, urutan acak | 2 + adjudikator | 200 × 2 × (2–4) menit ≈ 13–27 jam, plus adjudikasi |
| Utama | sensus 713 teks fraud unik, ditambah 300 teks sah (untuk H2.2) | 2 + adjudikator | 1.013 × 2 × (2–4) menit ≈ 68–135 jam, plus adjudikasi. Dengan 300 teks sah, H2.2 kurang daya (§3.2) |
| Utama, opsi H2.2 berdaya (sensus) | sensus 713 teks fraud unik, ditambah sekitar 1.000 teks sah | 2 + adjudikator | 1.713 × 2 × (2–4) menit ≈ 114–228 jam, plus adjudikasi |
| Utama, opsi H2.2 berdaya (berbobot klaster) | 519 wakil klaster, ditambah sekitar 1.000 teks sah; H2.1 juga berbobot klaster | 2 + adjudikator | 1.519 × 2 × (2–4) menit ≈ 101–203 jam, plus adjudikasi |
| Alternatif hemat (C3 saja) | desain tertarget sekitar 618 teks fraud | 2 + adjudikator | ≈ 41–82 jam untuk fraud |

Pilihan antara baris "Utama" dibuat pengguna di KEP RV7(e), sebelum G0b (§3.2, "Pilihan desain H2.2"), dan biayanya harus dikonfirmasi pengguna di RV5. Bila biaya opsi berdaya tidak dapat dikonfirmasi, pengguna mengganti pilihannya menjadi H2.2 deskriptif sebelum RV5 ditutup (KEP RV7(e)).

Catatan pilot: dilakukan sebelum *codebook* dibekukan. Butir pilot dianotasi ulang di tahap utama.

Catatan desain hemat: wakil 519 klaster ditambah semua teks berkemiripan rendah. Dayanya untuk H3.1 hampir sama dengan sensus (PS §E), tetapi H2.1 menjadi berbobot klaster.

Waktu kalender: sekitar 6–10 minggu untuk dua anotator paruh waktu. Ini juga asumsi.

C3 tidak membutuhkan pelatihan baru untuk model linear, karena skor R2 tersimpan. Untuk encoder, C3 membutuhkan pelatihan (di luar Fase 0).

### C4: membutuhkan penulisan

| Komponen | Isi |
|---|---|
| Benih | 150 posting sah |
| Varian scam | 150 × 3 keluarga konten scam = 450 varian (+) |
| Tiruan benign | 150 (h) dari penulis yang sama |
| Peninjau | satu peninjau independen untuk kewajaran varian |
| Aturan henti pilot | ambang dikunci di protokol RV8(c) sebelum G0b; bila pilot penulisan gagal, inti C4 berakhir (KEP §6, butir "Setelah pilot gagal") |
| Waktu | asumsi 10–15 menit per varian; 600 varian ≈ 100–150 jam penulisan, plus peninjauan |

Analisis: resampling per benih.

### C5: membutuhkan data Indonesia dan koding manusia

| Komponen | Isi |
|---|---|
| Butir | 254 cek fakta lowongan Mafindo (R3 RP51); subset verbatim 106–142 (RP52) |
| Pengode | 2 pengode |
| Waktu | asumsi 5 menit per butir; 254 × 2 × 5 menit ≈ 42 jam |
| Hambatan | teks posting asli sering tidak tersedia; narasi median 52 kata (RP57) |

### Yang tidak ditutup oleh studi minimum

- Generalisasi di luar EMSCAD untuk C1–C3.
- Perilaku encoder.
- Kebenaran asumsi kesepakatan. Asumsi itu baru diketahui di gerbang κ-pilot.

---

## 6. Asumsi, batas, dan cara menjalankan ulang

**Asumsi simulasi** (daftar lengkap: PS bagian "Assumptions"):

- Label bukti disimulasikan dengan kopula Gaussian (prevalensi dan korelasi dalam-klaster sebagai parameter skenario).
- Anotator independen bersyarat dengan sensitivitas sama dengan spesifisitas. Asumsi ini optimistis, karena galat yang berkorelasi membuat κ tampak lebih baik daripada akurasi.
- Deteksi memakai model ambang probit yang dikalibrasi ke recall M1 per sel dan ke konsistensi item serta klaster yang nyata:
  - korelasi laten item 0,983;
  - porsi klaster 0,772 (PS `E.calibration`).
- Efek bukti dikenakan menurut skenario:
  - famili A: hanya di sel berkemiripan latih rendah;
  - famili B: geseran laten konstan di semua sel.
- Inferensi populasi super: sensus EMSCAD tetap memiliki ketidakpastian sampling.

**Asumsi adendum daya PA** (daftar lengkap: paragraf "Assumptions" di PA):

- Bentuk tertutup dengan pendekatan normal; tidak ada simulasi. Simulasi yang diminta RV3(e) belum dijalankan.
- n efektif fraud diturunkan dari setengah-lebar IK dengan label benar di PS §C: n_eff = p(1 − p)(1,96 / setengah-lebar)². Karena setengah-lebar disimpan dengan 3 desimal, n_eff membawa pita pembulatan.
- ρ (korelasi dalam-klaster label bukti) tidak diukur; 0,5 dan 0,9 adalah grid PS §C.
- Lengan sah: sampel acak sederhana teks sah unik, efek desain 1. Pengelompokan teks sah tidak dimodelkan.
- Galat label simetris dengan akurasi adjudikasi PS §C di kedua lengan; selisih teramati = (2a − 1) × selisih benar. κ 0,45 adalah interpolasi tanpa sumber di PS §C.

**Batas.**
- Satu keluarga model (TF-IDF+LinearSVC) untuk kalibrasi.
- Kurva §A2 bersifat post hoc.
- SE klaster untuk kontras NEXT-NEAREST diskalakan, bukan dihitung, karena skornya tidak disimpan.
- SE gabungan adalah heuristik.

**Menjalankan ulang.**

```bash
cd research/phase0 && python src/40_power_sim.py        # sekitar 4 menit, satu CPU; keluaran identik byte demi byte
cd research/phase0 && python src/41_power_addendum.py   # langkah R6b; hanya membaca results/power_sim.json; tanpa pelatihan
```

Kedua langkah ada di `run_all.sh` sebelum langkah MANIFEST. Menurut komentar `run_all.sh`, R6b selesai di bawah satu menit.

Pemeriksaan bawaan skrip:
- recall pada FPR 1% dan AP yang dihitung ulang sama persis dengan rekaman R2 (210 unit, selisih maksimum 0; PS `A.score_checks`);
- SD bootstrap klaster dalam-partisi 0,0182 lawan 0,0188 di R2 §9 (PS `B.within_partition_bootstrap_check`).

### Rujukan metode

Metode statistik yang dipakai dokumen ini menurut nama atau singkatannya. Bentuk sitasi diambil dari `data/inventory-addendum-g0-part4.json` (entri M01–M14, batch 4, diverifikasi 2026-12-18). Semua entri berstatus `confirmed` dengan kedalaman baca `metadata_only`: data bibliografisnya diperiksa dari Crossref/OpenAlex, tetapi isi metodenya tidak dibaca ulang. Rekaman verifikasinya ada di `data/g0-agent-records/verify_eponyms-sample.json`.

| Id | Dipakai di dokumen ini untuk | Rujukan |
|---|---|---|
| M01 | interval dan SE Nadeau–Bengio (NB), §0, §1, §3.1, §4 | Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239-281. https://doi.org/10.1023/A:1024068626366 |
| M02 | faktor koreksi untuk encoder 3 × 5-lipatan (PS `B.encoder_planning`), §3.1 | Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms. In H. Dai, R. Srikant, & C. Zhang (Eds.), *Advances in knowledge discovery and data mining* (Lecture Notes in Computer Science, pp. 3-12). Springer. https://doi.org/10.1007/978-3-540-24775-3_3 |
| M03 | SE κ untuk gerbang κ-pilot, §3.2 | Fleiss, J. L., Cohen, J., & Everitt, B. S. (1969). Large sample standard errors of kappa and weighted kappa. *Psychological Bulletin, 72*(5), 323-327. https://doi.org/10.1037/h0028106 |
| M04 | IK Clopper–Pearson, §3.4 | Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika, 26*(4), 404-413. https://doi.org/10.1093/biomet/26.4.404 |
| M05 | IK Wilson, §3.4, §3.5, §4 | Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association, 22*(158), 209-212. https://doi.org/10.1080/01621459.1927.10502953 |
| M06 | koreksi Holm, §0, §3.1–§3.4, §3.6, §4 | Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*, 65-70. Tanpa DOI (Crossref tidak punya DOI untuk karya ini); OpenAlex W2121044470 |
| M07 | AC1, §1.2, §2.2, §3.2 | Gwet, K. L. (2008). Computing inter-rater reliability and its variance in the presence of high agreement. *British Journal of Mathematical and Statistical Psychology, 61*(1), 29-48. https://doi.org/10.1348/000711006X126600 |
| M08 | PABAK, §1.2, §2.2, §3.2 | Byrt, T., Bishop, J., & Carlin, J. B. (1993). Bias, prevalence and kappa. *Journal of Clinical Epidemiology, 46*(5), 423-429. https://doi.org/10.1016/0895-4356(93)90018-V |
| M09 | κ Cohen, §2.2, §3.2 | Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37-46. https://doi.org/10.1177/001316446002000104 |
| M11 | uji kesetaraan TOST, §3.0–§3.2, §3.7, §4 | Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics, 15*(6), 657-680. https://doi.org/10.1007/BF01068419 |
| M12 | aturan intersection-union (IUT), §0, §3.1, §3.6, §4 | Berger, R. L. (1982). Multiparameter hypothesis testing and acceptance sampling. *Technometrics, 24*(4), 295-300. https://doi.org/10.1080/00401706.1982.10487790 |
| M13 | bootstrap (klaster, benih, partisi), §0–§4, PS §B | Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics, 7*(1), 1-26. https://doi.org/10.1214/aos/1176344552 |

Catatan dari entri part4:
- M02: nomor volume LNCS dan nama acara PAKDD 2004 tidak ada di rekaman yang diambil, sehingga tidak dicantumkan.
- M06: nomor terbitan dan id JSTOR tidak terverifikasi, sehingga tidak dicantumkan.
- M12: bahwa makalah ini rujukan kanonik IUT adalah atribusi agen verifikasi; rekamannya hanya mengonfirmasi data bibliografis.
- M13: hanya bootstrap umum. Belum ada rujukan metode bootstrap klaster yang diverifikasi.
- M10 (Fleiss 1971, κ banyak penilai) dan M14 (Jaccard 1912) juga ada di part4, tetapi tidak dipakai dokumen ini. M10 dipakai di [keputusan-g0.md](keputusan-g0.md) §4 butir 2 (P06) dan [laporan-revisi-g0.md](laporan-revisi-g0.md) §3.2 (P10); M14 dipakai di [laporan-revisi-g0.md](laporan-revisi-g0.md) §7 (pemetaan R5).
- Spearman 1904 sengaja tidak dimasukkan ke part4 (lihat kolom `method` part4).
