# Daftar Perubahan v1 → v2

Dokumen ini mencatat setiap perubahan dari v1 (commit `22e6c82`) ke v2. Kategorinya: klaim, angka, konstruk, metode, referensi, dan keputusan. Setiap entri memuat rumusan atau nilai lama beserta berkas v1 dan bagiannya, rumusan atau nilai baru, alasan, dan rujukan bukti. Berkas v1 tidak diubah; perubahan hanya berlaku di v2. Bagian H mencatat perubahan setelah verifikasi adversarial independen (2026-12-18). Entri di bagian A–G yang terdampak diberi catatan, dan nilai lamanya tetap disebut.

Singkatan sumber mengikuti [laporan-revisi-g0.md](laporan-revisi-g0.md). Tambahan:

- V1-04 = `docs/research/job-scam-novelty/04-daftar-pustaka.md`.
- V1S = `docs/research/job-scam-novelty/v2/data/v1-search-records.json`.
- Nomor baris v1 diambil dari berkas pada commit `22e6c82`.

---

## A. Kesalahan v1 yang ditemukan pada Fase 0 (terverifikasi di rekaman)

Dua dari empat kesalahan berada di rekaman sesi v1 (V1R), bukan di berkas `.md` tingkat atas v1. Pencarian di README, 01–04 dan lampiran A v1 tidak menemukan rumusan 5451/2741 maupun pasangan unigram 0,868/0,942. Angka 0,868 dan 0,942 yang muncul di V1-01 baris 86 serta V1-02 baris 25 dan 33 adalah besaran lain: macro-F1 Bharat-Scam-X, dan fraud-F1 FULL pada *probe* penelaah serangan 3.1.

### A1. Pasangan 5451/2741 digambarkan sebagai "client name removed"

- **Lama.** V1R `pilot.numbers`: "5451 vs 2741 (0.819) 'Retail Demonstrator' / 'Demonstrator', Seattle: ... client name and one experience requirement removed, 'Pay: $18.50/hr' added, profile removed, logo 1->0".
- **Baru.** Pada posting fraud hanya baris kepala "Company: Dyson Corp." yang hilang; nama klien "Dyson" masih muncul di deskripsinya. Rumusan sempit ("baris nama perusahaan dihapus") benar; rumusan v1 ("nama klien dihapus") tidak.
- **Alasan.** Rumusan v1 tidak tepat dan dapat dibaca sebagai bukti suntingan "penghapusan identitas" yang tidak terjadi.
- **Bukti.** R1 "Mismatches and how they are explained" butir 1 (status v1 `stated`, reproduksi `does NOT hold`; *narrower reading holds: True*).

### A2. F1/PR-AUC model unigram 0,868/0,942

- **Lama.** V1R `pilot.method`: "Token deletion used a unigram TF-IDF+SVM (F1 0.868, PR-AUC 0.942)".
- **Baru.** **F1 0,870, PR-AUC 0,928.**
- **Alasan.** Berkas keluaran v1 sendiri (`pilot/p3.json`) menyimpan 0,86957 dan 0,92837, dan reproduksi cocok persis dengan keduanya.
  - Angka prosa v1 kemungkinan salah salin; 0,942 dekat dengan PR-AUC model 1–2 gram (0,943).
  - Enam variasi unigram di sekitarnya memberi F1 0,828–0,866 dan PR-AUC 0,908–0,931, jadi tidak ada varian yang menghasilkan pasangan prosa v1.
- **Bukti.** R1 "Mismatches and how they are explained" butir 2–3.

### A3. Delta acak lawan klaster Xiao dkk. digambarkan sebagai "classical and BERT/RoBERTa"

- **Lama.**
  - V1R `candidates[2].attacks[0].argument`: "already reports random vs cluster-disjoint deltas for classical and BERT/RoBERTa models on EMSCAD plus Chinese postings (SVM fraud-F1 93.1 vs 80.8)".
  - Rumusan yang memakai angka itu sebagai bukti jenis kebocoran:
    - V1-01 §"2. Dataset dan kualitas data EMSCAD" baris 67: "fraud-F1 SVM 93,10 pada split acak versus 80,80 pada split klaster; dengan set uji tetap, selisihnya hanya 2,35 poin";
    - V1-02 §"8. Menutup celah hafalan templat" baris 78;
    - V1-03 §"Research Gap" baris 40: "arsip Xiao et al. ... melaporkan SVM fraud-F1 93,1 vs 80,8" sebagai salah satu "angka inflasi".
- **Baru.**
  - Perbandingan acak lawan klaster hanya ada untuk model klasik (LR, Linear SVM, NB, RF), pada *seed* 42, dengan test set yang berbeda (217 lawan 204 fraud). BERT/RoBERTa hanya dijalankan pada kondisi klaster, *employer*, gabungan, dan τ tetap.
  - Penulis sendiri menyatakan selisih 93,1 lawan 80,8 **bukan** estimasi efek kebocoran bersih.
  - Hasil test tetap +2,35 (SVM) lebih lemah dari yang disajikan v1:
    - latih awalnya sudah 0,90-*disjoint*;
    - lengan τ' = 0,85 membuang 841 iklan latih, hanya 22 di antaranya fraud EMSCAD;
    - LR bergerak ke arah sebaliknya (−1,59);
    - hanya satu *seed* dan tanpa kontrol seukuran.
- **Alasan.** Rumusan v1 melebih-lebihkan cakupan *pre-emption* (BERT/RoBERTa) dan memperlakukan selisih antarprotokol sebagai inflasi akibat kebocoran.
- **Bukti.** REC `read_xiao.json` `corrections_to_v1` butir 1–3; `preemption` C1 (*partially_preempts*); `key_results`.

### A4. SCAMBENCH "agreement manusia–LLM 0,64–0,79 untuk scam kerja"

- **Lama.** V1-03 §"5. Anotasi bukti tingkat kampanye (RQ2)" baris 263: "Sebagai acuan, SCAMBENCH melaporkan agreement manusia–LLM 0,64–0,79 untuk scam kerja."
- **Baru.**
  - 0,64–0,79 adalah sebaran tiga **calon** model anotator pada **7** pesan lowongan (Tabel 14: GPT-5.2 0,64; Gemini-3-Flash 0,79; Claude-Sonnet-4.6 0,69).
  - Anotator yang akhirnya dipakai mendapat 0,69. Audit terpisah 120 butir memberi 0,79 untuk lowongan pada 20 pesan (Tabel 19).
  - Kesepakatan manusia-manusia hanya pada 6 butir koding ganda: 0,72 / 0,68 / 0,77 (persuasi / *red flag* / keparahan).
- **Alasan.** Sebagai nilai acuan, rentang v1 menyesatkan: ukuran sampel tidak disebut, dan rentang itu bukan kesepakatan anotator yang dipakai.
- **Bukti.** REC `read_scambench.json` `corrections_to_v1` butir 1–3; `annotation_process`.

---

## B. Klaim

### B1. Arah yang direkomendasikan

- **Lama.**
  - V1-README tabel pembuka "Rekomendasi": "Audit *text-decidability* deteksi lowongan palsu di atas evaluasi terkendali-kebocoran".
  - V1-03 §"Research Gap", judul kerja: "Audit *text-decidability* deteksi penipuan lowongan kerja di bawah evaluasi terkendali-kebocoran".
- **Baru.** Tidak ada rekomendasi untuk masuk Fase 1. **Keputusan: REVISE (arah ini belum boleh masuk Fase 1).**
  - Kandidat inti bersyarat yang direkomendasikan hakim adalah C2 dalam bentuk sempit. C4 adalah inti alternatif bila pengguna memilihnya (RV7(b), jalur RV8). Versi `e6a2666` menyebut C2 "satu-satunya kandidat inti"; alasan itu dikoreksi karena C5 juga tidak dinilai inkremental oleh panel mana pun (bagian H).
  - C1 menjadi replikasi non-baru, dan C3 menjadi deskriptif.
- **Alasan.** G1 gagal untuk C1 dan C3; C2, C4 dan C5 tidak lolos sebagai kontribusi metode, dan hanya C2 serta C4 yang mungkin lolos sebagai kontribusi ranah lowongan; C5 gugur karena validitas dan signifikansi. G5 gagal dalam spesifikasi saat ini.
- **Bukti.** KEP paragraf pembuka, §2, §3.

### B2. Kontribusi "anotasi bukti *stand-off*"

- **Lama.** V1-03 §"Novelty Statement", "Kontribusi yang diklaim" butir 1: anotasi ada/tidaknya serta tipe bukti scam tekstual untuk `N_c` klaster fraud dan lowongan sah yang dipadankan, oleh dua anotator eksternal yang buta.
- **Baru.** C2 adalah pengukuran sempit khusus lowongan/EMSCAD.
  - Isinya koding manusia ganda, independen dan buta atas BTDM, dengan kategori "tidak ada bukti tekstual".
  - H2.2 (spesifisitas, yaitu koding posting sah) menjadi ko-primer bila berdaya cukup (RV3(e)(i)); bila tidak, deskriptif (RV3(e)(ii)). Jalurnya dipilih pengguna di RV7(e).
  - Kebaruannya hanya pada objek, dan seluruhnya bersyarat RV1, RV5 dan gerbang κ-pilot (dahulu "gerbang pilot G1").
- **Alasan.** Metode koding kehadiran bukti/isyarat sudah terbit (P06, P13). Konstruknya analog: abuse implisit di P06 masih dapat disimpulkan dari teks, dan P13 mengode prinsip persuasi. Pada lowongan, Naude sudah menipekan semua 866 fraud EMSCAD dengan kriteria tekstual. SCAMBENCH dan ViReCAX memotong C2 sebagian.
- **Bukti.** KEP §3 (C2); ADD3 P06, P13; VER `verify_new-prior-art.json` P06, P13; REC `read_naude.json`, `read_scambench.json`, `read_virecax.json` `preemption` C2.

### B3. Kontribusi "recall terstratifikasi bukti × near-duplicate"

- **Lama.** V1-03 "Kontribusi yang diklaim" butir 2 dan RQ3/H3a (§"Research Questions", §"Hipotesis").
- **Baru.**
  - Interaksi 2×2: **NO-GO** sebagai kontribusi.
  - H3.1 (selisih recall menurut BTDM pada s < 0,3) turun menjadi deskriptif kecuali RV3 menunjukkan MDE80 ≤ SESOI 0,10 (daya ≥ 0,8 pada SESOI; kriteria keluar RV3).
- **Alasan.**
  - Struktur C3 sudah ada (P08; L165; sebagian P06).
  - Recall item terekspos sudah di plafon 0,991.
  - MDE80 interaksi 0,179–0,197 bahkan dengan label sempurna; MDE80 H3.1 0,172–0,281 lawan SESOI 0,10.
- **Bukti.** KEP §3; PS §A3, §E.

### B4. Status klaim kebaruan

- **Lama.** V1-03 §"Novelty Statement": "tidak ditemukan karya terbit yang (a) mengukur dengan validasi manusia berapa bagian fraud ... yang dapat diidentifikasi dari teks lowongan, atau (b) menghubungkan recall detektor dengan bagian tersebut".
- **Baru.**
  - Untuk (a), tipologi manusia atas seluruh fraud EMSCAD sudah ada (Naude). Yang belum ditemukan adalah koding ganda independen dengan kesepakatan manusia-manusia dan kategori "tidak ada bukti" untuk fraud EMSCAD.
  - Untuk (b), interaksinya degeneratif di plafon: praktis sama dengan H3.1 (KEP §3).
  - Kata "pertama", "first", "protokol baru", "interaksi orisinal" dan "text-decidability" dilarang dalam kalimat klaim (RV2).
- **Alasan.** Pembacaan sumber primer G0. Pencarian v1 melewatkan P01, P04, P05, P06, P08 dan P13 (KEP §5.1 F4).
- **Bukti.** REC `read_naude.json` `preemption` C2; MPA §(c) C2; KEP §6 RV2.

### B5. Modul A dan Modul B

- **Lama.** V1-README "Ringkasan Eksekutif" butir 4–5; V1-03 §"7. Modul A" dan §"9. Modul B".
- **Baru.**
  - Modul A (C4): **ditunda**; menjadi modul opsional setelah ada *baseline* encoder. Pengguna boleh menjadikannya pusat, lewat jalur RV8 (ditambahkan setelah verifikasi independen).
  - Modul B (C5): **NO-GO sebagai uji konfirmatori**; boleh menjadi studi kasus deskriptif yang ditunda.
- **Alasan.**
  - C4: lengan informatifnya membutuhkan encoder atau LLM, karena hasil TF-IDF untuk *payload* adalah prior kuat, bukan kepastian (0–1 *flip* dari 200; satu model, satu *seed*); lengan linear tetap baseline wajib.
  - C5: kerangka sampelnya dipilih menurut hasil (81,1% bantahan bertumpu pada klarifikasi resmi), dan teksnya termediasi (142 tampak verbatim, 106 di antaranya ≥ 30 kata).
- **Bukti.** KEP §3, §8; PM kunci `payload`; R3 RP52, RP55.

### B6. Celah "anotasi untuk lowongan papan kerja"

- **Lama.** V1-01 §"Research Gap yang Teridentifikasi" butir 6: "belum ada anotasi rentang bukti untuk lowongan papan kerja"; V1-03 §"Research Gap" butir 1.
- **Baru.** Anotasi penjelasan manusia untuk lowongan papan kerja sudah ada, dengan kesepakatan dilaporkan (ViReCAX, Vietnam: 0,6 / 0,59; BLEU-2 0,74; BERTScore 0,73). Yang belum ditemukan adalah anotasi rentang atau tipe bukti dengan hasil "tidak ada bukti" untuk lowongan papan kerja.
- **Alasan.** Pembacaan arsip kode dan abstrak ViReCAX.
- **Bukti.** REC `read_virecax.json` `corrections_to_v1` butir 4; `annotation_process`.

### B7. Celah "tidak ada dataset yang menandai impersonasi perusahaan nyata"

- **Lama.** V1S `observed_gaps[4]` (sapuan 1): "no public dataset marks which fraudulent postings impersonate a real company".
- **Baru.** Rilis Naude menandai 234 baris sebagai pencurian identitas korporat. Label itu berupa bacaan anotator atas teks iklan, tidak berlisensi, dan tanpa kesepakatan.
- **Alasan.** Pembacaan teks penuh dan repositori Naude.
- **Bukti.** REC `read_naude.json` `corrections_to_v1` butir 5; R5 §1–2.

---

## C. Angka

### C1. Efek bersih kontrol ukuran "0,08–0,14 F1 (belum direproduksi)"

- **Lama.** V1-README §"Temuan Pilot Empiris EMSCAD" (paragraf penutup); V1-03 §"Novelty Statement" ("Yang TIDAK diklaim") dan H1a; V1-01 §2 baris 69.
- **Baru.**
  - RP42 **REPRODUCED**: 0,076–0,140 F1 lintas ambang.
  - Estimasi R2: delta_leak_R +0,0757 AP NB [+0,0547; +0,0967], dan recall@FPR1% +0,1095.
  - Kontras F1 +0,113 pada ambang bawaan, lawan +0,074–0,078 dengan ambang yang disetel atau ambang oracle.
- **Alasan.** Angka v1 kini direproduksi. Ukuran utamanya diganti metrik bebas ambang dengan kontrol acak seukuran.
- **Bukti.** R3 RP42; R2 §1, §6.3.

### C2. "0,079 ± 0,020 PR-AUC" yang diharapkan direplikasi

- **Lama.** V1-03 §"Hipotesis" H1a: "diharapkan mereplikasi kisaran penelaah: 0,079 ± 0,020 PR-AUC".
- **Baru.**
  - RP40 **SENSITIVE**: 0,0732, dengan rentang antar-*draw* 0,0725–0,0819. Nilai F1 penelaah (0,099) direproduksi sebagai 0,1004.
  - Estimasi R2 +0,0757 AP (SD 0,0182).
- **Alasan.** Nilai penelaah bergantung pada *draw* CONTROL yang tidak dicatat. Selain itu, angka ini sudah diketahui sebelum rencana R2 ditulis, jadi rencana R2 tidak buta.
- **Bukti.** R3 RP40; R2 §1; R4 §5.

### C3. "68–79% teks fraud unik tanpa isyarat" dan "isyarat ketat cocok 9 sampai 59 dari 866"

- **Lama.** V1-README §"Keterbatasan Investigasi Ini"; V1-02 §1 baris 16; V1-03 §"Research Gap" baris 20.
- **Baru.**
  - RP98 **SENSITIVE**: 68,0–78,8%.
  - Set regex ketat yang terdokumentasi memberi 26–59 dari 866, bukan 9–59. Angka 9 berasal dari RP12, yang juga SENSITIVE.
  - Bersama prevalensi profil kosong (67,8% fraud lawan 16,0% sah; R5 §6), ini menunjukkan bahwa π0 bergantung pada *codebook*.
- **Alasan.** Angka v1 bergantung pada set regex penelaah.
- **Bukti.** R3 RP12, RP98.

### C4. Isyarat biaya/kontak/ID-bank 59 (6,8%) lawan 1.921 (11,3%), dan 176 dari 519 klaster (34%)

- **Lama.** V1-02 §1 baris 16; V1-03 §"Research Gap" baris 20.
- **Baru.** Nilainya tidak berubah, tetapi kini **REPRODUCED** (RP74: 6,81% / 11,29%; RP78: 33,9%).
- **Alasan.** Verifikasi Fase 0.
- **Bukti.** R3 RP74, RP78.

### C5. "Detektor *few-shot* ... salah menandai 21–26% kontrol"

- **Lama.** V1-03 §"Desain Eksperimen" baris 428 (sudah ditandai "angka penelaah"; detektor disebut "bukan LLM").
- **Baru.** **NOT-REPRODUCIBLE** (RP07): kalimat kontrol hilang karena skrip tertimpa. Detektornya TF-IDF + regresi logistik. Angka ini tidak dipakai.
- **Alasan.** Masukan hilang.
- **Bukti.** R3 RP05–RP07.

### C6. Jumlah verifikasi referensi "307 rekaman; 286 terkonfirmasi, 17 dikoreksi, 4 tidak ditemukan"

- **Lama.** V1-README §"Cara Investigasi Dijalankan" butir 6; V1-README §"Struktur Dokumen" ("Seluruh 307 rekaman").
- **Baru.** **301 karya unik**: v2 confirmed 282, corrected 17, not_found 2. Status v1 pada karya yang sama: 280 / 17 / 4.
  - 286 adalah jumlah rekaman, sedangkan baris lampiran berjumlah 284.
  - Selisihnya satu rekaman ganda (L043, "Naïve") dan satu rekaman yatim (L226).
- **Alasan.** Angka v1 menghitung rekaman, bukan karya, sebelum varian judul disatukan.
- **Bukti.** INV "Ringkasan jumlah", §1–2.

### C7. Skor kandidat dan keyakinan juri

- **Lama.**
  - V1-README §"Skor Kandidat": total 6,43 / 5,70 / ... dan perkiraan proyek gabungan "sekitar 6,6".
  - V1-README "Ringkasan Eksekutif": keyakinan juri sekitar 60% dan 80%.
  - V1-02 §"Tabel Ringkasan Skor".
- **Baru.** Tidak ada skor v1 yang dibawa ke depan. F1 terbantah sebagai bukti.
- **Alasan.** Skor diberikan sebelum P01, P04, P06, P08 dan P13 diketahui. Juri v1 sendiri menyebut 6,6 belum ditelaah adversarial. Rasional skor juga memuat "how recall depends on that", yang di Fase 0 degeneratif di plafon.
- **Bukti.** KEP §5.1 F1; PS §A3.

### C8. Angka tabel pilot v1

- **Lama.** V1-README §"Temuan Pilot Empiris EMSCAD": 15,4%; 49,5%; 39%; recall 0,994 lawan 0,685; F1 0,883 → 0,704; PR-AUC 0,940 → 0,851; 66% dan F1 0,26–0,41.
- **Baru.** Nilainya tidak berubah, tetapi kini **tereproduksi eksak** (0,26–0,41 "konsisten").
- **Alasan.** Verifikasi Fase 0.
- **Bukti.** R1 bagian B.

### C9. Hitungan R3 (internal Fase 0, sebelum v2 final)

- **Lama.** Ringkasan tugas R3: 81 REPRODUCED / 8 SENSITIVE / 10 NOT-REPRODUCIBLE.
- **Baru.** **80 / 9 / 10.**
- **Alasan.** *Bug* aturan status RP39 diperbaiki.
- **Bukti.** R4 §4, §8.

---

## D. Konstruk

### D1. "Text-decidability" menjadi BTDM

- **Lama.** V1-03 judul dan §"Research Gap"; V1-README tabel pembuka.
- **Baru.** *Bukti tekstual yang dapat diamati manusia* (BTDM), dengan definisi operasional di REV §2.2. Ketiadaan BTDM **tidak** berarti tidak ada sinyal yang dapat dipakai mesin.
- **Alasan.** Metode koding bukti permukaan eksplisit/implisit sudah terbit di P06. Konstruknya analog, bukan identik: abuse implisit di P06 masih dapat disimpulkan dari teks (VER `verify_new-prior-art.json` P06). Versi `e6a2666` menulis "Konstruk 'bukti permukaan' sudah ada sejak P06". Pada P10, juri manusia mendekati tebakan sementara pengklasifikasi tidak. F3 terbantah untuk konstruk.
- **Bukti.** KEP §5.1 F3; ADD3 P06, P10; REV §2.2.

### D2. "Kampanye" / "klaster near-duplicate" menjadi klaster kemiripan leksikal

- **Lama.** V1-03 §"3. Struktur kemiripan dan proksi kampanye"; RQ2 ("kampanye fraud EMSCAD").
- **Baru.** *Klaster kemiripan leksikal*: komponen *single-linkage* dari pasangan dengan kosinus TF-IDF kata 1–2 gram ≥ 0,8, dipakai sebagai unit *resampling* (R-e2).
- **Alasan.** Yang diukur hanya kemiripan leksikal (kosinus TF-IDF), bukan asal-usul atau pelaku. *Single linkage* dapat menggabungkan posting yang tidak saling mirip, walaupun klaster fraud hampir berupa *clique* (kosinus minimum pada kuantil 5% 0,790). R3 dan R5 sendiri memakai istilah ini sebagai pengganti "campaigns" penelaah v1.
- **Bukti.** KEP §5.2 R-e2; PS §A1; R5 §8 butir 9; R3 (paragraf "Vocabulary"); REV §2.4.

### D3. "Efek kebocoran" / "memorisasi" / "hafalan templat" menjadi sensitivitas terhadap penghapusan near-duplicate

- **Lama.**
  - V1-03 H1a "efek kebocoran bersih".
  - V1-03 §"Desain Eksperimen" baris 414: "ukuran primer memorisasi".
  - V1-02 §5 "Hafalan templat atau semantik scam?".
  - V1-02 §8 "Menutup celah hafalan templat".
- **Baru.** *Sensitivitas terhadap penghapusan near-duplicate, bersih dari penghapusan acak*, dibaca sebagai "ketergantungan deteksi pada kemiripan latih" dengan near-duplicate sebagai ujungnya (R-e3). Ini bukan klaim mekanisme.
- **Alasan.** Sekitar separuh kontras primer juga muncul bila baris yang paling mirip TEST di bawah 0,8 yang dibuang (NEXT-NEAREST: generik +0,034 AP, spesifik +0,041 AP).
- **Bukti.** R4 §3, §5; KEP §5.2 R-e3; REV §2.7.

### D4. Paparan biner ℓ pada 0,8 menjadi kemiripan latih kontinu s

- **Lama.** V1-03 RQ3/H3a ("near-duplicate di train ada/tidak", ℓ).
- **Baru.** Kemiripan latih s diperlakukan sebagai kovariat kontinu dan spesifik-kondisi. Potongan 0,8 bukan titik istimewa.
- **Alasan.** Dalam setiap bin s, recall ketiga kondisi hampir sama (rentang maksimum 0,050). Ini temuan eksploratif dan post hoc.
- **Bukti.** PS §A2; REV §0 butir 2, §2.3.

---

## E. Metode dan statistik

### E1. Inferensi C1

- **Lama.** V1-03 H1a: "terdukung bila IK 95% *cluster bootstrap* berpasangan atas Δ_leak tidak memuat 0; terbantah bila IK memuat 0 dan batas atasnya < 0,03" (konfirmatori).
- **Baru.**
  - Pada EMSCAD-linear, C1 hanya estimasi (H1.2).
  - Pelaporannya memakai IK NB (pembagian ulang tingkat baris) dan IK gabungan dengan SE klaster. SE klaster 0,0217 lawan NB 0,0103.
  - MDE80 NB sekitar 0,030 AP; dengan SE gabungan 0,0675 (bersih; versi `e6a2666` menulis 0,068) dan 0,089 (spesifik).
  - H1.1 hanya konfirmatori untuk encoder atau dataset baru, setelah dibekukan, dan menurut KEP harus diturunkan menjadi estimasi. Setelah verifikasi independen H1.1 berlabel estimasi/deskriptif tanpa syarat daya, karena kontrasnya tidak diagnostik (KEP RV3(b), §2 G5). Daya pada SESOI untuk uji sebagaimana dispesifikasikan (SE gabungan, IUT) hanya 0,155 AP dan 0,166 recall (PA `H1_1`).
- **Alasan.**
  - Rencana R2 tidak buta.
  - Interval NB tidak mencakup ketidakpastian populasi klaster.
  - Daerah "absen" membutuhkan SD < 0,0087, sehingga aturan v1/R2 pada praktiknya hanya uji "> 0".
- **Bukti.** R4 §5–6; PS §B; PA `H1_1`; REV §3.1; KEP §2 G5, §6 RV3(b), RV3(g).

### E2. Kontrol yang dipadankan kemiripan

- **Lama.** V1-03 §"4. Tulang punggung terkendali-kebocoran": hanya kontrol acak berukuran sama.
- **Baru.**
  - NEXT-NEAREST ditambahkan (eksploratif, R4).
  - Eksperimen L1/L2 dengan kontrol yang dipadankan distribusi kemiripan dispesifikasikan, dan prediksi L1 harus dibekukan dengan hash sebelum dijalankan. Belum dijalankan.
  - Desain ini sudah punya preseden (P05), jadi bukan kebaruan.
- **Alasan.** Kontrol acak mencampur hilangnya near-duplicate dengan hilangnya baris yang relevan bagi TEST.
- **Bukti.** R4 §3; REV §3.7; KEP §6 RV3; ADD3 P05.

### E3. Pemeriksaan ketahanan

- **Lama.** Ringkasan R2 (bukan berkas v1): τ 0,6–0,95, M2–M4, char5, CONTROL-N/M dan EQUALISED disajikan sebagai kontrol tambahan yang "memberi kontras yang sama".
- **Baru.**
  - Pemeriksaan ini hanya menunjukkan bahwa tanda efek tidak bergantung pada pilihan tersebut; semuanya bukan konfirmasi independen. Korelasi word12–char5 0,94.
  - EQUALISED adalah kontras primer dengan satu *draw* (hanya eq_delta_exact_T 0,019 yang informatif).
  - Hasil 30/30 bukan uji tanda.
  - Prosa R2 ("comes from", "carried by", "not a loss of cluster diversity") sudah ditulis ulang di `src/15`.
- **Alasan.** Variasi berbagi partisi, set TEST dan himpunan *purge* bersarang.
- **Bukti.** R4 §5–6, §8; KEP §5.1 F6.

### E4. Gerbang kesepakatan (gerbang κ-pilot; di v1 bernama G1)

- **Lama.**
  - V1-README §"Gerbang Sebelum Berkomitmen" G1: "Pilot anotasi buta 100 lowongan; κ ≥ 0,60".
  - V1-03 H2, prasyarat: "κ Cohen ... ≥ 0,60".
- **Baru.** Batas bawah satu sisi 95% κ ≥ 0,40, dilaporkan bersama κ̂.
  - Pilot: 150 teks fraud (satu per klaster) dan 50 teks sah, dua anotator eksternal, dan adjudikator.
  - Aturan NO-GO dikunci: bila batas bawah satu sisi κ < 0,40 setelah satu revisi *codebook*, arah BTDM (C2, C3, dan κ pengode C5) dinyatakan NO-GO. Inti C2 lalu berakhir. Keputusan orkestrator (KEP §6, butir "Setelah pilot gagal", dan RV5): peralihan ke C4 hanya bila C4 belum berakhir dan peralihan satu kali belum dipakai, di bawah tanggal batas baru menurut catatan pasca-pilot (prasyarat G0b), dihitung dari saat pilot gagal dan mengikuti aturan RV7(d), lalu RV8 dan G0b untuk inti C4 sebelum tanggal itu. Bila peralihan tidak tersedia atau tidak dipilih, arah ini NO-GO saat pilot gagal; bila RV8 atau G0b inti C4 tidak selesai sebelum tanggal batas baru, NO-GO saat tanggal itu lewat; bila inti C4 berakhir lebih awal, NO-GO saat itu. Pada NO-GO, pivot B atau D dinilai. Bab replikasi C1 dan pivot D tetap diizinkan sebagai produk sampingan non-baru dalam semua kasus (KEP §3).
  - Setelah verifikasi independen: gerbang ini dinamai **gerbang κ-pilot**, karena G1 di keputusan G0 berarti kriteria orisinalitas. κ gerbang dihitung pada 150 teks fraud, sesuai karakteristik operasi PS §D; prevalensi bukti 0,2 harus ditambahkan di RV5.
- **Alasan.** Aturan κ̂ ≥ 0,6 seperti lempar koin pada κ 0,6 (0,48–0,51), dan aturan H2 v1 hampir tidak dapat lulus.
- **Bukti.** PS §C–D; KEP §5.1 F3, §6 RV5.

### E5. Label galat tipe I (koreksi internal v2; diperbaiki di PS §E dan `40_power_sim.py` pada commit `c9b9087`, dan dikutip di REV §3.3 setelah verifikasi independen)

- **Lama.** PS §E dan REV §3.3: "Galat tipe I pada α 0,05: 0,014–0,046".
- **Baru.** Angka itu laju satu sisi. Laju dua sisi: H3.1 rata-rata 0,054 (maks. 0,078); H3.P 0,078 / 0,108; H3.2 0,091 / 0,148; interaksi 0,054 / 0,076.
  - Setelah perbaikan, PS `E.type1_error_alpha05_main_grid` (dua sisi) memberi H3.1 0,032–0,078 (rata-rata 0,054), H3.P 0,078 / 0,108, H3.2 0,092 / 0,148 dan interaksi 0,054 / 0,076 (rata-rata / maksimum). Laju satu sisi ada di `E.upper_tail_rate_alpha05_main_grid` (H3.1 0,014–0,046).
  - Judul entri ini di versi `e6a2666` menyebut perbaikan "belum di PS §E dan `40_power_sim.py`". Itu sudah usang saat itu, karena `c9b9087` mendahului `e6a2666`.
- **Alasan.** Temuan lensa validitas (O2), diverifikasi hakim dari `power_sim.json` `E.main`. Perbaikannya ditugaskan ke RV3(a).
- **Bukti.** KEP H3, §2 G5, §4 butir 3; PS kunci `E.type1_error_alpha05_main_grid`, `E.upper_tail_rate_alpha05_main_grid`; REV §3.3.

---

## F. Referensi

### F1. Naude dkk. 2023

- **Lama.** V1-01 baris 32 dan V1-03 §"Novelty Statement": "belum dibaca penuh"; kedalaman v1 `abstract_only` (INV L011).
- **Baru.**
  - Teks penuh (CC BY) dan kode sudah dibaca.
  - Semua 866 fraud ditipekan secara manual. Kesepakatan dan kelas "tidak ada" tidak ada.
  - Label dirilis pada 2026-07-11 tanpa lisensi.
  - Kolom kedalaman di INV sengaja tetap memuat klaim v1; kedalaman G0 tercatat di REC dan MPA.
- **Bukti.** REC `read_naude.json` (`access_level`, `corrections_to_v1` butir 1–4); R5 §1.

### F2. Q. Sun dkk. 2026

- **Lama.** V1-04 baris 203: "[hanya rekaman bibliografis; abstrak tidak tersedia]"; INV L030 `metadata_only`.
- **Baru.** Abstrak tersedia lewat RePEc. Datanya EMSCAD, dengan skor risiko ChatGPT-4o sebagai fitur dan *Monte Carlo cross-validation*. Teks penuh belum dibaca.
- **Bukti.** REC `read_sun.json` `corrections_to_v1` butir 1–3.

### F3. Jobu dkk. 2026

- **Lama.** V1S `sweeps[0]`, `sweeps[3]` mengatribusikan fraud-F1 sekitar 0,90 kepada TF-IDF + SVM. V1-01 baris 45 mengutip "0,899 ± 0,007 pada split terdeduplikasi" tanpa menyebut modelnya.
- **Baru.** Menurut abstrak jurnal, 0,906 / 0,899 ± 0,007 adalah milik *pipeline* dua tahap. Skor tahap 1 saja tidak ada di abstrak. Abstrak SSRN tidak menyebut dedup.
- **Bukti.** REC `read_jobu.json` `corrections_to_v1` butir 2–3.

### F4. ViReCAX

- **Lama.** v1: abstrak tidak tersedia; label tidak didefinisikan.
- **Baru.** Abstrak resmi tersedia lewat ekspor RIS penerbit. Kesepakatan penjelasan (BLEU-2 0,74, BERTScore 0,73) dan nama kelas diambil dari kode.
- **Bukti.** REC `read_virecax.json` `corrections_to_v1` butir 1–3.

### F5. Wang dkk. 2026 POM

- **Lama.** V1S `verification[7]`: tanpa volume/halaman.
- **Baru.** Production and Operations Management 36(1): 143–163 (daring 2026-07-22). Ini satu-satunya selisih kecil dalam sampel 30 karya (L029). Sejak commit `d0fa42b` sitasi inventaris L029 memuat volume, nomor dan halaman ini, lewat *override* pemeriksaan ulang bertanggal lebih akhir.
- **Bukti.** REC `read_wang.json` `corrections_to_v1` butir 1; INV §3; `data/inventory-overrides.json`.

### F6. Status `not_found` v1

- **Lama.** Empat karya `not_found` (V1-README §"Cara Investigasi Dijalankan" butir 6).
- **Baru.** L232 dan L253 menjadi `confirmed`. L063 (skripsi Rahmi) dan L258 (repositori SumanTannu) tetap `not_found` dan **tidak boleh dikutip**. Adendum menambah N19 ke daftar jangan dikutip.
- **Bukti.** INV §3; ADD "Jangan dikutip".

### F7. Karya baru yang wajib dikutip bila klaim dipertahankan

- **Lama.** Tidak ada di v1.
- **Baru.** P01, P04, P05, P06, P08, P10, P13, N33, N34, L084, L165, L209, ditambah pernyataan batas cakupan pencarian.
- **Bukti.** KEP §6 RV2; ADD3; MPA §(c).

### F8. Inventaris tambahan

- **Lama.** Tidak ada di v1.
- **Baru.** Adendum: **131 karya** (68 baris N menjadi 92 karya, ditambah P01–P24, X01, X02 dan rujukan metode M01–M14). Satu karya ditolak sebagai duplikat (N28e = L234).
  - Di commit `e6a2666` adendum berisi 117 karya (tanpa M01–M14). M01–M14 ditambahkan di commit `d0fa42b` dari `data/inventory-addendum-g0-part4.json` (bagian H).
- **Bukti.** ADD "Cakupan", "Duplikat yang ditolak"; CSV adendum (131 baris).

### F9. Sitasi di matriks *prior art* (internal v2)

- **Lama.** 19 sel `matriks-prior-art.csv` pada commit `ad21fd0`, tidak berubah sampai `dbe8397` (sitasi pendek N08, N09, N26, N32, N43, N48–N55, N57–N61, dan `doi_or_url` N09).
- **Baru.** Sitasi lengkap terverifikasi. Kolom putusan C1–C5 tidak berubah. `matriks-prior-art.md` belum dibangun ulang.
  - Setelah verifikasi independen (commit `d0fa42b`): CSV N34 `size_matched_control` yes → no, dan beberapa paragraf MD disunting tangan (N33/N34, N10, RFC-Bench L094, N28). Tabel MD masih memakai sitasi pendek (bagian H).
- **Bukti.** ADD "Koreksi pada matriks prior-art"; `git diff` atas CSV.

### F10. `tools/build_addendum.py` (internal v2)

- **Lama.** Hanya menerima id N/X. Bagian 3 gagal dengan 48 galat.
- **Baru.** Skrip menerima id P (`is_extra`: pola `[XP]\d{2,}`), dan `--strict` keluar dengan kode 0. Id P dipertahankan, alih-alih dipetakan ke X seperti teks RV4, demi menjaga jejak rujukan KEP.
  - Sejak commit `d0fa42b` skrip juga menerima id M (pola `[XPM]\d{2,}`; bagian H).
- **Bukti.** [laporan-revisi-g0.md](laporan-revisi-g0.md) §4.4; KEP §5.2 R-b, §6 RV4.

---

## G. Keputusan

### G1. Gerbang G0

- **Lama.** V1-README §"Gerbang Sebelum Berkomitmen" G0: "Baca penuh Jobu et al. (2026), Naudé et al. (2023), ViReCAX, DetoxBench, Wang et al. (2026), Xiao et al.; telusuri Google Scholar, Garuda/SINTA, Scopus, IEEE Xplore". Bila gagal: "Klaim dipersempit atau proyek turun menjadi replikasi plus Modul A/B".
- **Baru.** **Keputusan: REVISE (arah ini belum boleh masuk Fase 1).**
  - Revisi terbatas RV1–RV8 berlaku (RV8 ditambahkan setelah verifikasi independen), diikuti gerbang G0b dengan peninjau independen.
  - Pemicu NO-GO, menurut aturan default KEP §6: kriteria khusus inti hanya dinilai untuk inti yang dipilih di RV7(b), dan akibat yang lebih sempit di baris kriteria atau syarat G0b berlaku.
    - Berakhirnya satu inti: setiap kriteria khusus inti atau syarat G0b yang gagal untuk inti yang dipilih hanya mengakhiri inti itu. Untuk C2: RV1 (putusan *preempts* untuk irisan EMSCAD C2 atau syarat teks penuh yang tidak terpenuhi), RV3(d), (e) dan (i), RV5, penolakan pilot κ di RV7(c), RV7(e), pilot κ, dan setiap syarat G1–G6 yang dinilai untuk C2 di G0b, termasuk G2 pada jalur H2.2 (ii). Untuk C4: penolakan pilot penulisan di RV7(c), RV8, pilot penulisan, dan setiap syarat G1–G6 yang dinilai untuk C4 di G0b. Pengecualiannya peralihan inti: pengguna boleh mengganti RV7(b) ke inti lain satu kali untuk seluruh arah, secara tertulis, sebelum tanggal batas yang berlaku (RV7(d), atau tanggal batas baru setelah pilot gagal), bila inti lain itu belum berakhir; kriteria inti itu lalu berlaku, dan G0b diadakan (ulang) untuknya sebelum tanggal batas.
    - Setelah pilot gagal (pilot κ untuk C2, KEP RV5; pilot penulisan untuk C4, KEP RV8): inti itu berakhir; peralihan ke inti lain hanya bila inti lain belum berakhir dan peralihan satu kali belum dipakai, di bawah tanggal batas baru menurut catatan pasca-pilot, dihitung dari saat pilot gagal dan mengikuti aturan RV7(d); bila peralihan tidak tersedia atau tidak dipilih, NO-GO saat pilot gagal. Pilot tanpa hasil pada tanggal batas pilot (RV7(c)) dihitung gagal.
    - Prasyarat G0b (bukan syarat lulus): RV7(a), RV7(c) dengan tanggal batas pilot, dan catatan pasca-pilot. Tanpa prasyarat, G0b tidak diadakan, dan tanggal batas tetap berjalan. Di antara prasyarat, yang mengakhiri inti hanya penolakan pilot di RV7(c) sebelum G0b lulus, termasuk penarikan persetujuan; penolakan setelah G0b lulus dihitung sebagai pilot gagal. Tanggal batas pilot dihitung sejak G0b lulus. Setelah peralihan inti, RV7(c) dan catatan pasca-pilot dibuat ulang untuk inti baru.
    - NO-GO untuk seluruh arah: tidak ada inti yang tersisa; atau gagalnya kriteria yang bukan milik satu inti (RV2, RV3(a), RV4, RV7(a) (tuntutan kebaruan metodologis) bila jawabannya ya, RV7(b), dan RV7(d), termasuk G0b yang belum diadakan pada tanggal batas yang berlaku). Pada NO-GO, pivot B atau D dinilai; bab replikasi C1 dan pivot D tetap diizinkan sebagai produk sampingan non-baru (KEP §3).
    - Bukan syarat G0b untuk inti mana pun: L1/L2 (RV3(b)), RV3(c), (g) dan (h) beserta baris konfirmatori C1/C3 (konfirmatori hanya bila kriteria keluar RV3-nya terpenuhi dan di-*commit* sebelum hasilnya ada; selain itu deskriptif, terlepas dari G0b), dan RV6 (wajib sebelum pivot B dinilai). RV3(f) dinilai untuk keluarga Holm inti yang dipilih sebagai bagian dari G5.
    - Waktu, MANIFEST dan kasus yang tidak diatur (KEP §6): G0b diadakan pada tanggal putusan tertulis peninjau; mengganti RV7(b) sebelum inti berakhir memakai peralihan satu kali; bila inti baru berakhir sebelum tanggal batas baru, NO-GO saat itu; keluaran khusus inti (berkas `results/` dari kriteria milik satu inti, termasuk RV3(f)) yang tidak tercantum di MANIFEST atau hash-nya tidak cocok adalah kegagalan inti itu, bukan RV4; aturan yang bertentangan mengikuti butir KEP §6 yang khusus, dan selain itu, serta untuk situasi yang tidak diatur, berlaku tafsiran yang lebih cepat menuju NO-GO. Bila ringkasan ini berbeda dari KEP §6, KEP §6 yang berlaku.
  - Status daftar baca G0 v1:
    - Naude terbaca penuh.
    - Jobu dan Wang hanya terbaca abstraknya.
    - ViReCAX dan Xiao hanya terbaca arsip kode/datanya.
    - DetoxBench tidak punya rekaman `read_*` di G0 dan hanya disebut dalam `hunt_citation-graph.json`.
    - Google Scholar, Garuda dan SINTA tidak terjangkau.
    - Di luar daftar v1, SCAMBENCH juga dibaca penuh.
- **Alasan.** Penilaian G1–G6.
- **Bukti.** KEP §2, §6, §10.

### G2. Gerbang G1–G3 v1

- **Lama.** V1-README §"Gerbang Sebelum Berkomitmen":
  - G1: pilot anotasi, κ ≥ 0,60;
  - G2: *probe* RoBERTa dan LLM *zero-shot*;
  - G3: izin Mafindo.
- **Baru.**
  - G1 v1 (pilot anotasi) diganti gerbang κ-pilot pada E4. Nama G1 di v2 hanya dipakai untuk kriteria orisinalitas G0.
  - G2 tidak boleh dimulai tanpa persetujuan eksplisit pengguna, karena melibatkan pelatihan/inferensi Transformer dan panggilan API LLM.
  - G3 dipindah ke rencana lisensi RV5, sedangkan C5 sebagai uji berstatus NO-GO.
- **Bukti.** KEP §3, §6, §8.

### G3. Nasib gagasan *counterfactual*

- **Lama.** V1-README tabel pembuka: "Tidak lolos sebagai judul utama; bertahan sebagai dua modul yang dipersempit".
- **Baru.**
  - F2 **sebagian ditegakkan**. Gagasan ini tidak tegak sebagai judul utama dengan data alami: hanya 10 dari 866 fraud punya tetangga sah ≥ 0,8, dan 3 dari 234 iklan pencurian identitas korporat.
  - Gagasan ini juga tidak lebih rendah dalam orisinalitas dibanding C1/C3.
  - C4 ditunda, tetapi pengguna boleh menjadikannya pusat lewat jalur RV8.
- **Bukti.** KEP §5.1 F2, §8; R5 §4.

---

## H. Perubahan setelah verifikasi adversarial independen (2026-12-18)

Setelah keputusan G0 dan dokumen v2 di-*commit* (`e6a2666`), alur kerja verifikasi independen menjalankan enam agen baca saja. Rekaman mentahnya: `data/g0-agent-records/verify_*.json` (VER, commit `83ec170`). Hakim meta mempertahankan **REVISE** dan menuntut 28 perubahan. Perubahan itu diterapkan dengan penyesuaian; yang disesuaikan dan yang ditolak dicatat di KEP §11 dan [laporan-revisi-g0.md](laporan-revisi-g0.md) §9.5. Penerapannya diperiksa ulang dalam beberapa putaran (kritikus, pemeriksa ulang, verifikator, dan pemeriksaan regresi putaran 10); keputusan orkestrator per putaran ada di KEP §11.7 dan rekamannya di `data/g0-agent-records/apply_*.json`. Keputusan tetap REVISE dengan default NO-GO.

Entri di bawah dikelompokkan menurut berkas. Commit yang disebut sudah ada di cabang. Perubahan dokumen di H1–H5 adalah pembaruan kerja yang menyertai bagian ini; H6–H8 sudah di-*commit*.

### H1. `keputusan-g0.md` (KEP)

Disunting terpisah; daftar otoritatifnya ada di KEP §11. Pokoknya, menurut keadaan berkas saat bagian ini ditulis:
- **Alasan memilih C2.** Lama: "hanya C2 yang tidak dinilai inkremental". Baru: C2 dan C5 sama-sama tidak dinilai inkremental; C5 gugur karena validitas dan signifikansi, dan C2 dipilih karena panel signifikansi menilainya paling berpotensi signifikan. C4 menjadi inti alternatif atas pilihan pengguna.
- **Prior art.** Metode C2 terbit di P06/P13, konstruknya analog; P06 (AbuseEval, LREC 2020) sebagai preseden venue; N34 hanya sebagian (kontrol seukuran pada test set); nol P01 bergantung pada regularisasi; P16 tidak mendukung klaim 1-NN; Vidros dkk. 2017 dan N29 mempersempit signifikansi C2 ke kuantifikasi dan spesifisitas; RFC-Bench (L094) untuk C4.
- **Kriteria.** G3 lulus untuk C2 hanya pada tingkat proksi; G4 tidak dapat dinyatakan lulus di G0b; G5 memuat daya H2.2 dan H1.1 dari PA, H1.3, H4.1 dan Holm; G6 memuat status integritas yang baru (MANIFEST 37 entri, label tipe I sudah diperbaiki).
- **Kriteria keluar.** RV1: Jobu dan Sun wajib teks penuh; bila tidak terpenuhi, akibatnya sama dengan *pre-emption* (hanya inti C2 yang berakhir); teks berbayar lewat perpustakaan, salinan penulis atau pembelian yang disetujui. RV2: H2.2 ko-primer atau deskriptif menurut jalurnya. RV3(e)–(i) baru; kriteria keluar H2.2 pada κ 0,45, α Holm 0,025 dan, untuk sensus, ρ 0,9. RV4 dan RV5 diperbarui (status, himpunan κ, prevalensi 0,2, anggaran menurut jalur H2.2 RV7(e)). RV6 mengizinkan perhitungan ulang macro-F1 dengan skrip yang di-*commit*. RV7(d): tanggal batas G0b, hanya boleh diundur sekali. RV7(e): pengguna memilih jalur H2.2 setelah simulasi RV3(e) dan sebelum RV5. RV8 baru: jalur keluar C4, dengan L085 dan L094 wajib teks penuh. Syarat G0b diperketat. Aturan default: kriteria khusus inti (RV1, RV3(d), (e) dan (i), RV5, RV7(e), penolakan pilot κ di RV7(c) dan pilot κ untuk C2; RV8, penolakan pilot penulisan di RV7(c) dan pilot penulisan untuk C4) hanya dinilai untuk inti yang dipilih; akibat yang lebih sempit di baris kriteria atau syarat G0b berlaku, yaitu kegagalan yang milik satu inti hanya mengakhiri inti itu, dengan satu peralihan inti sebelum tanggal batas; kegagalan RV2, RV3(a), RV4, RV7(a) bila jawabannya ya, RV7(b) atau RV7(d) memberi NO-GO untuk seluruh arah; arah NO-GO bila tidak ada inti yang tersisa (daftar menurut keputusan orkestrator di bawah).
- **Urutan langkah (§7).** RV7(b) (pilihan inti) dan RV7(d) (tanggal batas) lebih dulu, sebelum RV1; RV7(e) setelah simulasi RV3(e) dan sebelum RV5; RV7(a) dan (c) sebelum G0b; RV8 hanya bila RV7(b) = C4. Penomoran menjadi 12 langkah.
- **Pemeriksaan ulang kriteria keluar** (KEP §11.7, butir terakhir). Aturan yang ditambah atau dipersempit:
  - RV7(e) dan RV3: bila anggaran dan tenaga jalur (i) tidak dapat dikonfirmasi di RV5, pengguna mengganti (e) menjadi (ii) secara tertulis sebelum RV5 ditutup; bila kriteria daya H2.2 RV3 tidak terpenuhi, jalur RV7(e) dicatat sebagai (ii) dan G2 untuk C2 dinilai ulang di G0b menurut syarat untuk jalur (ii).
  - Syarat G0b, RV7 dan §7 langkah 11: bila G0b mengakhiri inti C2 dan pengguna beralih ke C4, RV8 dijalankan dan G0b diadakan ulang untuk inti C4 dan harus lulus, semuanya sebelum tanggal batas. Kini dicakup oleh prinsip kegagalan per inti (keputusan orkestrator di bawah).
  - Aturan default, syarat G0b dan pengantar §7: L1/L2 (RV3(b)) bukan syarat G0b untuk inti mana pun (C2 atau C4).
  - Kriteria keluar RV3: syarat tanpa [BELUM] di tabel konsistensi berlaku untuk baris konfirmatori C1/C3 dan baris inti yang dipilih (H2.x dan gerbang κ-pilot untuk C2; H4.x untuk C4, lewat RV8).
  - Syarat G0b dan RV8: G2, G3 dan G6 tidak boleh dinilai gagal untuk inti yang dipilih; untuk C4, G2–G4 di tabel RV8 paling rendah sebagian. Bila salah satunya gagal, inti itu berakhir.
  - §3, C3 sebagai H3.1: lama "daya ≥ 0,8 untuk efek yang masuk akal"; baru MDE80 ≤ SESOI 0,10 (daya ≥ 0,8 pada SESOI), sama dengan kriteria keluar RV3.
  - RV2 dan §7 langkah 3: bila RV7(b) = C4, klaim juga mengutip L065, L205, L085 dan L094; batas cakupan pencarian dan putusan *partially* RV1 dimasukkan setelah RV1; bila inti beralih ke C4, klaim ditulis ulang sebelum G0b. Urutan pembaruan dan pembekuan klaim kini mengikuti keputusan orkestrator di bawah.
  - **Keputusan orkestrator: kegagalan per inti** (aturan default §6, §2 penerapan aturan, baris RV1, RV7 dan RV8, syarat G0b, §7 langkah 4 dan 11). Lama: pengecualian per kasus ("akibat yang lebih sempit" di baris kriteria, dengan contoh RV1 dan RV8, dan peralihan ke C4 yang dirumuskan terpisah di RV1, RV7, syarat G0b dan langkah 11). Baru: satu prinsip, kegagalan yang milik satu inti hanya mengakhiri inti itu (C2: RV1, RV3(e) dan (i), RV5, RV7(e), dan syarat G1–G6 yang dinilai untuk C2 di G0b; C4: RV8 dan syarat G1–G6 yang dinilai untuk C4 di G0b). Setelah satu inti berakhir, pengguna boleh mengganti RV7(b) ke inti lain satu kali, secara tertulis, sebelum tanggal batas RV7(d); kriteria inti itu lalu berlaku, dan G0b diadakan (ulang) untuknya sebelum tanggal batas. Kegagalan kriteria yang bukan milik satu inti (RV2, RV4, RV7(a), RV7(d), termasuk G0b yang belum diadakan pada tanggal batas) memberi NO-GO untuk seluruh arah. Arah ini NO-GO bila tidak ada inti yang tersisa; pivot B atau D lalu dinilai. L1/L2 tetap bukan syarat G0b untuk inti mana pun. Daftar kriteria per inti dan kriteria seluruh arah diperluas oleh keputusan "setelah pilot gagal" dan "klasifikasi kriteria sisa" di bawah. Tanggal batas peralihan dipersempit oleh keputusan "prasyarat G0b, tanggal batas pilot dan label C1/C3" di bawah (tanggal batas yang berlaku).
  - **Keputusan orkestrator: setelah pilot κ gagal** (RV5, §7 langkah 12). Lama: arah BTDM NO-GO; peralihan ke C4 setelah pilot tidak diatur. Baru: inti C2 berakhir; pengguna boleh beralih ke C4 satu kali, dengan keputusan tertulis yang sekaligus menetapkan tanggal batas baru, lalu RV8 dan G0b untuk inti C4 sebelum tanggal itu; tanpa peralihan itu, arah ini NO-GO, dan pivot B atau D dinilai. Bab replikasi C1 dan pivot D tetap diizinkan sebagai produk sampingan non-baru dalam semua kasus (§3). Dipersempit oleh keputusan "setelah pilot gagal" di bawah.
  - **Keputusan orkestrator: pembekuan klaim RV2** (baris RV2, §7 langkah 3). Lama: status H2.2 dalam klaim ditetapkan setelah langkah 6; batas cakupan dan putusan *partially* RV1 setelah langkah 4. Baru: draf klaim di langkah 3, diperbarui setelah langkah 4 (RV1), setelah langkah 7 (status H2.2 mengikuti jalur yang tercatat, termasuk peralihan ke (ii) di RV5 atau oleh kriteria keluar RV3) dan, untuk inti C4, setelah langkah 10 (putusan RV8); klaim dibekukan (sha256 di-*commit*) sebelum G0b.
  - **Keputusan orkestrator: rumusan ringkasan.** G1 di atas dan laporan §1: "akibat yang lebih sempit di baris kriteria atau syarat G0b berlaku", dengan pemicu berakhirnya inti menurut prinsip kegagalan per inti (setiap syarat G0b yang gagal untuk inti yang dipilih mengakhiri inti itu, dengan pengecualian peralihan inti).
  - **Keputusan orkestrator: setelah pilot gagal** (aturan default §6, RV5, RV7(c), RV8, syarat G0b, §7 langkah 9 dan 12). Lama: peralihan ke C4 setelah pilot κ gagal tanpa syarat; pilot penulisan C4 tanpa aturan henti; RV7(c) hanya pilot κ, dan (a) serta (c) tidak ada di kriteria keluar RV7. Baru: aturan pasca-pilot untuk kedua inti; peralihan hanya bila inti lain belum berakhir dan peralihan satu kali belum dipakai (peralihan yang sama, bukan tambahan); pilihan pasca-pilot dan lama tanggal batas baru dicatat sebelum G0b, dan tanggal batas baru mengikuti aturan RV7(d); tanpa peralihan yang tersedia dan tercatat, NO-GO saat hasil pilot dicatat; RV8(c) memuat aturan henti pilot penulisan yang dikunci sebelum G0b; RV7(c) berarti persetujuan pilot untuk inti yang dipilih, dan bila tidak disetujui inti itu berakhir; RV7(a) dan (c) dicatat sebelum G0b dan menjadi prasyarat G0b (keputusan "prasyarat G0b" di bawah). Seluruh butir ini dipersempit oleh keputusan "prasyarat G0b, tanggal batas pilot dan label C1/C3" dan "catatan setelah peralihan" di bawah: NO-GO saat pilot gagal (bukan saat hasil pilot dicatat), dan yang mengakhiri inti hanya penolakan pilot secara tertulis sebelum G0b.
  - **Keputusan orkestrator: klasifikasi kriteria sisa** (aturan default §6, pengantar §7). Lama: RV3(a)–(d), (f)–(h), RV6 dan RV7(b)/(c) tidak diklasifikasi. Baru: RV3(d) milik inti C2; RV3(f) bagian dari G5 inti yang dipilih; RV3(b), (c), (g), (h), baris konfirmatori C1/C3 dan RV6 bukan syarat G0b (baris C1/C3 hanya konfirmatori bila kriteria keluar RV3-nya terpenuhi dan di-*commit* sebelum hasilnya ada (keputusan "prasyarat G0b" di bawah); tabel RV6 wajib sebelum pivot B dinilai); RV3(a) dan RV7(b) bukan milik satu inti.
  - **Keputusan orkestrator: §11.3.** Kalimat tentang C4 tanpa jalur keluar ditandai sebagai keadaan aturan e6a2666, dan prinsip kegagalan per inti ditambahkan ke daftar perbaikannya.
  - **Keputusan orkestrator: prasyarat G0b, tanggal batas pilot dan label C1/C3** (aturan default §6, RV5, RV7, RV8, Gerbang G0b, §7 langkah 9 dan 11). Lama: RV7(a), RV7(c) dan pilihan pasca-pilot tercantum sebagai syarat lulus G0b dan sekaligus kriteria keluar RV5/RV8; tidak ada tanggal batas pilot; titik awal tanggal batas baru tidak ditetapkan; G0b ulang setelah pilot gagal terikat pada tanggal RV7(d); label deskriptif C1/C3 "pada G0b". Baru: ketiganya prasyarat G0b (tanpa itu G0b tidak diadakan, dan tanggal batas tetap berjalan), dengan penolakan pilot sebelum G0b lulus sebagai satu-satunya akibat prasyarat yang mengakhiri inti; catatan pasca-pilot "peralihan tidak tersedia" bila inti lain sudah berakhir atau peralihan sudah dipakai; tanggal batas pilot di RV7(c), dan pilot tanpa hasil pada tanggal itu dihitung gagal; tanggal batas baru dihitung dari saat pilot gagal, dan G0b ulang tunduk padanya; baris C1/C3 konfirmatori hanya bila kriteria keluar RV3-nya terpenuhi dan di-*commit* sebelum hasilnya ada, selain itu deskriptif, terlepas dari G0b. Dibanding butir "setelah pilot gagal": NO-GO kini saat pilot gagal, bukan saat hasil pilot dicatat; peralihan setelah pilot gagal tunduk pada tanggal batas baru, bukan RV7(d).
  - **Keputusan orkestrator: catatan setelah peralihan, penolakan pilot, dan kriteria keluar RV3(d)/RV8** (aturan default §6, RV3, RV4, RV7, RV8, Gerbang G0b, §7 langkah 11 dan 12). Lama: catatan RV7(c) dan pasca-pilot inti lama tidak dinyatakan gugur setelah peralihan; tanggal batas pilot tanpa titik awal; penolakan pilot setelah G0b tidak diklasifikasi; RV3(d) dan RV8(a)/(d) tanpa kriteria keluar; RV4 menyebut L1/L2 sebagai sisa tanpa keterangan; label H3.1/H1.3 tanpa syarat waktu; README dan laporan §1 hanya menyebut RV7(d). Baru: RV7(c) dan catatan pasca-pilot dibuat ulang untuk inti baru; tanggal batas pilot dihitung sejak G0b lulus; penolakan atau penarikan setelah G0b dihitung sebagai pilot gagal; braket π0 dan cek false-flip RV8(d) disimpan di `results/` dan MANIFEST, dan baris matriks L065/L205/L094 menjadi kriteria keluar RV8; L1/L2 masuk MANIFEST setelah dijalankan dan bukan syarat G0b; label H3.1/H1.3 memuat syarat waktu; ringkasan menyebut tanggal batas yang berlaku dan prasyarat lengkap.
  - **Keputusan orkestrator: waktu putusan G0b, peralihan sukarela, MANIFEST dan kasus yang tidak diatur** (aturan default §6, RV7, RV8, Gerbang G0b, §7 langkah 5). Lama: tanggal G0b (mulai atau putusan) tidak ditetapkan; peralihan sukarela, penarikan persetujuan sebelum G0b lulus, dan keluaran inti yang tidak tercantum di MANIFEST tidak diatur; RV3(h) setelah L1; ringkasan README dan laporan §1 menyiratkan peralihan setelah pilot gagal tanpa melihat catatan pasca-pilot. Baru: aturan-aturan itu ditetapkan seperti di KEP §11.7, ditambah aturan penutup (situasi yang tidak diatur atau aturan yang bertentangan mengikuti tafsiran yang lebih cepat menuju NO-GO; ringkasan di berkas lain tidak mengubah KEP §6).
  - **Keputusan orkestrator: perbaikan rumusan putaran 10 dan 11** (aturan default §6, Gerbang G0b, §7 langkah 5 dan 11). Lama: catatan inti lama "tidak berlaku" seluruhnya setelah peralihan (termasuk tanggal batas baru); rumusan "G0b diadakan sebelum/pada tanggal batas" di tempat lain tanpa rujukan ke definisi waktu di butir "Waktu dan tindakan pengguna"; butir MANIFEST terbatas pada RV3(d), RV3(i) dan RV8(d), tanpa hash yang tidak cocok; aturan penutup mendahulukan inti yang bersangkutan, tanpa aturan untuk seri dan tanpa pencatat sesudah G0b terakhir; akibat H1.3 di §7 langkah 5 menurut saat L1 dijalankan. Baru: hanya pilihan peralihan dan persetujuan RV7(c) inti lama yang gugur, sedangkan tanggal batas baru tetap berlaku; "diadakan" berarti putusan tercatat sebelum tanggal batas; butir MANIFEST mencakup setiap keluaran khusus inti dan hash yang tidak cocok; butir §6 yang khusus didahulukan, seri diputus ke NO-GO seluruh arah, dan peninjau G0b terakhir mencatat tafsiran setelah G0b terakhir; akibat H1.3 mengikuti adanya hasil L1. Putaran 11 (pemeriksaan regresi putaran 10): tanggal batas baru yang tetap berlaku setelah peralihan adalah yang lamanya dicatat di catatan pasca-pilot inti lama sebelum G0b; butir MANIFEST mendefinisikan keluaran khusus inti secara tertutup (berkas `results/` dari kriteria milik satu inti, termasuk RV3(f)), dan kegagalan yang sama pada berkas lain adalah kegagalan RV4; aturan penutup kini berurutan eksplisit: butir khusus, lalu tafsiran yang lebih cepat menuju NO-GO, lalu seri ke NO-GO seluruh arah; pencatat untuk situasi sesudah G0b yang paling akhir diadakan adalah peninjau G0b itu; §7 langkah 5 menyebut "hash prediksi L1".
- **§11 baru:** verifikasi adversarial independen pasca-keputusan.
- **Bukti.** VER `verify_meta-judge.json` (`required_changes`, `rejected_findings`, `residual_disagreements`); PA.

### H2. `revisi-konstruk-dan-statistik.md` (REV)

- **Header dan §0.** Catatan pembaruan; sumber angka `PA` ditambahkan; "G1" hanya berarti kriteria orisinalitas. Daftar perubahan di akhir §0 menunjuk KEP §11. Catatan setelah keputusan G0: syarat pemulihan H3.1 lama "daya ≥ 0,8", baru MDE80 ≤ SESOI 0,10 (daya ≥ 0,8 pada SESOI; kriteria keluar KEP RV3).
- **Gerbang κ-pilot.** Lama: "gerbang G1" / "pilot G1" di §0, §1.2, §3.2, §4 dan §5. Baru: "gerbang κ-pilot". Ditambah butir tentang himpunan κ (150 teks fraud, PS §D) dan prevalensi 0,2 yang belum ada di PS §D. Akibat gerbang yang gagal: lama "sinyal NO-GO untuk arah berbasis BTDM"; baru, menurut aturan yang dikunci di KEP RV5, arah BTDM (C2, C3, dan κ pengode C5) NO-GO, dan inti C2 berakhir, dengan satu peralihan ke C4 di bawah tanggal batas baru tertulis (keputusan orkestrator; REV §0, §3.2). Dipersempit oleh keputusan "setelah pilot gagal" (butir §0, §3.2 dan §5 C4 di bawah).
- **Pembulatan ganda.** Lama: 0,068 (§0 butir 1), 0,071 (TOST bersih), 0,020 (recall ukuran H1.2). Baru: 0,0675, 0,0705, 0,0195 (PS `B.decomposition_next_nearest`). Sumber: VER `verify_statistics-code.json`.
- **H1.1.** Lama: konfirmatori; daya pada SESOI 0,57 (NB saja). Baru: label "[estimasi/deskriptif menurut KEP RV3(b) dan §2 G5]", tanpa syarat daya, karena kontrasnya tidak diagnostik; pemulihan menjadi uji tidak tersedia di G0b dan memerlukan praregistrasi baru; daya di bawah SE gabungan ≈ 0,155 AP dan ≈ 0,166 recall, IUT ≤ 0,155; MDE80 gabungan 0,0892 AP dan 0,1416 recall; recall NB saja 0,621 (PA `H1_1`; PS §B).
- **H1.3.** Konfirmatori hanya untuk NEXT-NEAREST(τ) semua τ dan PURGED/CONTROL-R τ ∈ {0,3; 0,4; 0,5}; τ ≥ 0,6 eksploratif; margin menurut RV3(h). Kalimat yang sama di §3.7 L1.
- **H2.2.** Lama: MDE80 0,088–0,102 dari PS §F (n fraud 519–713, 300 sah, p 0,3–0,5; KEP versi awal mengutip 0,077–0,102 untuk p 0,2–0,5; tanpa Holm, tanpa galat label). Baru: blok daya PA (n fraud efektif 474 / 329 / 519; atenuasi 2a − 1; MDE80 skala benar 0,131 / 0,141 / 0,129 pada κ 0,45 dan 0,120 / 0,130 / 0,118 pada κ 0,6 dengan 300 teks sah dan α 0,025; margin TOST 0,124–0,136 dan 0,137–0,151), ditambah "Pilihan desain H2.2" (i) sekitar 1.000 teks sah atau (ii) deskriptif, dengan biaya, dipilih pengguna di KEP RV7(e); bila anggaran jalur (i) tidak dapat dikonfirmasi di RV5, pilihannya diganti menjadi (ii), dan bila kriteria daya KEP RV3 tidak terpenuhi, jalurnya dicatat sebagai (ii) (§0, §3.2, §5); aturan keputusan "tidak ada" hanya ≥ m_capai. Angka meta-hakim (0,104–0,123; faktor 0,82–0,93) tidak dipakai karena tidak berasal dari skrip yang di-*commit*.
- **H3.1 dan H5.1.** H3.1: label "[deskriptif menurut KEP §3/RV3 kecuali RV3 menunjukkan MDE80 ≤ SESOI]" (kemudian ditambah syarat waktu; lihat butir §0, §3.2 dan §5 C4 di bawah). H5.1: label "[deskriptif; KEP §3 menetapkan C5 NO-GO sebagai uji konfirmatori]", tanpa syarat daya. H5.1: MDE80 0,118 (n = 142) dan 0,136 (n = 106), dihitung dengan rumus (1,960 + 0,842) × 0,5 / √n yang ditunjukkan di teks.
- **Galat tipe I (§3.3).** Lama: "0,014–0,046" dikutip dengan kunci dua sisi, dan catatan "Label di PS §E belum diperbaiki". Baru: dua sisi 0,032–0,078 (rata-rata 0,054; `E.type1_error_alpha05_main_grid`), satu sisi 0,014–0,046 (`E.upper_tail_rate_alpha05_main_grid`); H3.2 dua sisi 0,070–0,148 (rata-rata 0,092).
- **C4 (§3.4).** Berlaku hanya bila RV7(b) = C4 (RV8). H4.1: flip(+) dan false-flip(h) ko-primer dengan aturan gabungan, menggantikan flip bersih. H4.3 baru: kontras berpasangan encoder − linear.
- **§0, §3.2 dan §5 C4 (keputusan orkestrator "setelah pilot gagal", KEP §11.7).** Akibat gerbang κ-pilot yang gagal kini mengutip butir KEP §6: peralihan ke C4 hanya bila C4 belum berakhir dan peralihan satu kali belum dipakai, dengan tanggal batas baru yang lamanya dicatat sebelum G0b. Tabel §5 C4 ditambah baris aturan henti pilot penulisan (KEP RV8(c)). Setelah keputusan "prasyarat G0b": §0 dan §3.2 menyebut catatan pasca-pilot sebagai prasyarat G0b, tanggal batas baru dihitung dari saat pilot gagal, pilot tanpa hasil pada tanggal batas pilot dihitung gagal, dan dua akibat NO-GO dipisah (peralihan tidak tersedia atau tidak dipilih; tanggal batas baru lewat). Setelah keputusan "catatan setelah peralihan": label H3.1 (§0, §3.3, §3.6, §4) dan pernyataan pemulihan di §0 kini memuat syarat waktu "sebelum hasil H3.1 ada"; label H1.3 di §4 menjadi "konf. hanya bila prediksi L1 dan RV3(h) di-*commit* sebelum hasil L1 ada". Putaran 9: label H3.1 (§0, §3.3, §3.6, §4) dan kalimat pemulihan §3.3 memakai "dan hasil itu di-*commit* sebelum hasil H3.1 ada"; judul H1.3 §3.1 disamakan dengan §4; H1.3 ditambahkan ke baris C1 tabel keluarga §3.6 dengan status bersyarat; §3.2 menambah "bila inti C4 berakhir lebih awal, NO-GO saat itu". Putaran 10: "terpenuhi dan" ditambahkan di label H1.3 §3.6 dan §4, pernyataan H1.3 di §0 dan §3.7 memuat syarat yang sama, dan §0 butir gerbang κ-pilot menunjuk KEP §6 untuk catatan "tidak beralih". Putaran 11: label dan pernyataan H1.3 di §0, §3.6, §3.7 dan §4 memakai "hash prediksi L1 dan RV3(h)", seperti KEP §6; §0 butir gerbang κ-pilot menyebut "tidak beralih atau peralihan tidak tersedia".
- **Multiplisitas (§3.6).** Kolom status dan catatan bahwa Holm belum diterapkan pada aturan keputusan (RV3(f)).
- **§4 tabel konsistensi.** Baris H1.1, H1.3, gerbang κ-pilot, H2.2, H3.1, H4.1, H4.2 (kini "hanya bila RV7(b) = C4; status menurut RV8"), H4.3 (baru) dan H5.1 disesuaikan.
- **§5.** Baris biaya opsi H2.2 berdaya: 1.713 teks ≈ 114–228 jam, 1.519 teks ≈ 101–203 jam, lawan 68–135 jam.
- **§6.** Asumsi PA, perintah `python src/41_power_addendum.py` (R6b), dan subbagian baru "Rujukan metode" (M01–M09, M11–M13 dari `data/inventory-addendum-g0-part4.json`; Holm tanpa DOI).

### H3. `laporan-revisi-g0.md`

- Header, singkatan (ADD4, VER, PA) dan §1: tanggal batas RV7(d), hasil verifikasi, C2 sebagai kandidat inti yang direkomendasikan (C4 alternatif), rumusan P06/P13 yang baru, Vidros/N29, G3 proksi, G4, daya H2.2.
- §2.1–2.2: *commit* G0 dan pasca-verifikasi; riwayat MANIFEST 33 → 35 → 37; "32/32" dinyatakan salah hitung; status catatan integritas.
- §3.2–3.3: P01 (regularisasi), P04 tanpa P16, P06 (metode, preseden venue), P13 (prinsip persuasi), N33/N34 dipisah, N39 tidak terverifikasi, baris L094; status per klaim.
- §4.3–4.4: sha256 dan jumlah inventaris/adendum yang baru (131 karya), dengan nilai `e6a2666` tetap disebut.
- §6.7: 0,068 → 0,0675.
- §8: gerbang κ-pilot; status label tipe I; daftar koreksi setelah verifikasi; asumsi tenaga opsi H2.2.
- §9.1: laporan panel tersimpan di `panel_*.json` (lama: "tidak tersimpan"); P16 tidak mendukung klaim 1-NN.
- §9.3–9.4: alasan memilih C2; P06 preseden venue; "32" sebagai salah hitung; status RV4.
- §9.5 baru: verifikasi adversarial independen pasca-keputusan.
- §10–12: RV1–RV8, G0b, tanggal batas, pilot κ, aturan default per inti; cakupan verifikasi; langkah berikutnya dalam urutan KEP §7 (RV7(b) dan (d) sebelum RV1; RV7(e) setelah simulasi RV3(e) dan sebelum RV5).
- §8, §9.5, §10 dan §12: aturan dari pemeriksaan ulang kriteria keluar (KEP §11.7) dicerminkan: syarat pemulihan H3.1 (MDE80 ≤ SESOI 0,10); jalur (i) diganti menjadi (ii) bila anggarannya tidak terkonfirmasi di RV5 atau kriteria daya RV3 tidak terpenuhi; G2 yang gagal pada jalur (ii) mengakhiri inti C2; G4 sebagian hanya untuk inti C2 (C4 di RV8); G2, G3 dan G6 tidak boleh gagal di G0b, dan G2–G4 untuk C4 tidak boleh gagal di RV8; G0b (ulang) untuk inti baru setelah peralihan inti; L1/L2 bukan syarat G0b untuk inti mana pun; urutan RV2 setelah RV1 dan kutipan C4.
- §1, §9.5, §10 dan §12: keputusan orkestrator (KEP §11.7) dicerminkan: prinsip kegagalan per inti, dengan rumusan "akibat yang lebih sempit di baris kriteria atau syarat G0b berlaku" (§1, §9.5, §10, §12 butir 2, 4 dan 11); akibat pilot κ yang gagal (§10, §12 butir 11); pembekuan klaim RV2 sebelum G0b (§12 butir 3).
- §1, §9.5, §10 dan §12 butir 9 dan 11: keputusan orkestrator "setelah pilot gagal" dan "klasifikasi kriteria sisa" (KEP §11.7) dicerminkan: peralihan satu kali untuk seluruh arah, hanya ke inti yang belum berakhir; aturan pasca-pilot untuk kedua inti; RV7(a) dan (c) sebelum G0b; RV3(d) khusus C2; L1/L2, baris C1/C3 dari RV3 dan RV6 bukan syarat G0b.
- §1, §9.5, §10 dan §12 butir 2, 9 dan 11: keputusan orkestrator "prasyarat G0b, tanggal batas pilot dan label C1/C3" (KEP §11.7) dicerminkan; daftar seluruh arah di §9.5 dan pengantar §12 butir 2 diperbarui; "inti itu" di §12 butir 11 dikoreksi menjadi "inti lain itu".
- §1, §8, §10 dan §12 butir 9 dan 11: keputusan orkestrator "catatan setelah peralihan" (KEP §11.7) dicerminkan: tanggal batas yang berlaku di §1 (regresi putaran 7 diperbaiki), prasyarat G0b lengkap, RV7(a) gagal hanya bila "ya", tanggal batas pilot sejak G0b lulus, penolakan pilot setelah G0b sebagai pilot gagal, pembuatan ulang RV7(c) dan catatan pasca-pilot setelah peralihan, syarat waktu H3.1.
- §1, §8, §9.5, §10 dan §12 butir 5 dan 11 (putaran 9): §1 menyebut bahwa peralihan setelah pilot gagal hanya terjadi bila catatan pasca-pilot berbunyi beralih, dan bahwa KEP §6 berlaku bila ringkasan berbeda; §8 memuat syarat *commit* H3.1; §10 menambah butir waktu, MANIFEST dan kasus yang tidak diatur; §12 butir 5 menempatkan RV3(h) sebelum L1; §12 butir 11 memakai persetujuan RV7(c) yang sudah tercatat dan menyebut penolakan setelah G0b sebagai pilot gagal.
- §8, §10 dan §12 butir 5 (putaran 11): label dan pernyataan H1.3 di §8 memakai "hash prediksi L1 dan RV3(h)"; §10 mendefinisikan keluaran khusus inti untuk MANIFEST dan memakai urutan aturan penutup KEP §6; §12 butir 5 menyebut "hash prediksi L1 dan margin (h)".
- §8, §9.5, §10 dan §12 butir 5 dan 11 (putaran 10): RV7(a) di daftar seluruh arah memakai "bila jawabannya ya"; pernyataan H1.3 di §8 memuat syarat *commit* sebelum hasil L1; akibat H1.3 di §12 butir 5 mengikuti hasil L1; §12 butir 11 menyebut putusan G0b yang tercatat sebelum tanggal batas.

### H4. `hasil-reproduksi.md`

- Lama: MANIFEST 33 entri, sha `d21fd43e…`, `power_sim.*` "belum di MANIFEST" dengan sha `62a869f9…` / `01fa23c5…`, `src/40_power_sim.py` `2d8e842d…`. Baru: 37 entri, sha `b7ce4daf…`, riwayat 33/35/37; `power_sim.json` `4213ddfe…`, `power_sim.md` `21ba2f6e…`, `power_addendum.json` `0855927b…`, `power_addendum.md` `7919fed2…`, `src/40_power_sim.py` `eaea8637…`, `src/41_power_addendum.py` `73e55ca9…`.
- Baris R6b di tabel reproduksi dan durasi; perintah R6b.
- Tabel inventaris dengan sha256 kini dan nilai `e6a2666` (usang).
- Catatan pengecualian `16_r2_rerun_check.py` dan status RV4.

### H5. `README.md` (v2) dan `data/g0-agent-records/README.md`

- README v2: paragraf Keputusan (aturan default per inti, peralihan satu kali untuk seluruh arah, aturan pasca-pilot, prasyarat G0b, tanggal batas yang berlaku, kriteria yang bukan syarat G0b); paragraf verifikasi; indeks (laporan §9.5, KEP RV1–RV8 dan §11, adendum 131 karya dan bagian 4, 58 rekaman agen, `src/41_power_addendum.py`); baris durasi R6b; sha256 inventaris/adendum kini; MANIFEST 37 entri; status R-b, R-e1 dan R-f.
- README rekaman: enam baris `verify_*.json` dan catatan bahwa rekaman itu keluaran mentah, dengan perubahan wajib meta-hakim diterapkan beserta penyesuaian di KEP §11. Ditambah baris untuk 22 rekaman `apply_*` (penyunting, kritikus, agen perbaikan, pemeriksa ulang, verifikator, pemeriksaan regresi putaran 10) dan catatan tentang putaran yang disunting agen (1–5) dan disunting manual (6–11).

### H6. Data inventaris, adendum dan matriks (commit `d0fa42b`)

- **`data/inventory-addendum-g0-part3.json`.** Catatan P06 (κ 0,86 adalah putaran kedua setelah diskusi); P09 "Pérez, J."; P12 halaman 3660-3667; bentuk nama penulis P13; catatan P16 (kutipan BERT merujuk ke BowTrain, bukan 1-NN); catatan P20 (P22 → P21); P22 "Kamal, F." v0.1.0; URL P24. Status P09, P13, P22 dan P24: confirmed → corrected.
- **`data/inventory-addendum-g0-part2.json`.** N53 volume/terbitan 14(11) dan catatan JobShield yang dikoreksi; N64 tanpa label "[synthetic]"; N39 ditandai tidak diverifikasi ulang (GitHub 403).
- **`data/inventory-addendum-g0-part1.json`.** N28b berasal dari N28d; N28h ditandai tidak diverifikasi ulang, dan keanggotaannya di N28 tidak punya kutipan protokol.
- **`data/inventory-addendum-g0-part4.json` (baru).** M01–M14, rujukan metode statistik menurut eponim, semuanya confirmed dengan kedalaman metadata saja; Spearman 1904 tidak dimasukkan.
- **`data/inventory-overrides.json`.** *Override* L029: *Production and Operations Management*, 36(1), 143-163, sebagai pemeriksaan ulang bertanggal lebih akhir.
- **Inventaris** (`inventaris-literatur-v2.{csv,md}`): satu-satunya perubahan isi adalah L029; 301 karya. sha256 CSV `0f92fd5e…`, MD `66e70ad0…` (lama `0375a391…`, `a166b66b…`).
- **Adendum** (`inventaris-literatur-v2-addendum.{csv,md}`): 131 karya (lama 117), 1 ditolak. sha256 CSV `c952a46d…`, MD `8aef7bc9…` (lama `297dd5bb…`, `fb9b1a5b…`).
- **Matriks.** CSV: N34 `size_matched_control` yes → no. MD (disunting tangan): N33/N34 dan N10; butir RFC-Bench (L094); N28 "9 entri, 8 proyek".
- **Bukti.** VER `verify_new-prior-art.json`, `verify_eponyms-sample.json`; `git show d0fa42b`.

### H7. Skrip pembangun (commit `d0fa42b`)

- `tools/build_addendum.py`: menerima id M (`[XPM]\d{2,}`), pesan galat "X/P/M". sha256 `8bd1fa89…` (lama `6b4e08c4…`). `--strict` keluar dengan kode 0.
- `tools/build_inventory.py`: menghitung entri pemeriksaan ulang bertanggal lebih akhir secara terpisah. sha256 `3c6c7f8e…` (lama `21aaebc5…`).
- Pembangunan ulang kedua skrip di salinan terpisah pada 2026-12-18 menghasilkan keluaran yang identik byte demi byte dengan berkas repositori.

### H8. `research/phase0` (commit `055af3f`; label tipe I sudah di `c9b9087`)

- **R6b baru.** `src/41_power_addendum.py` (sha256 `73e55ca9…`) menulis `results/power_addendum.json` dan `.md` (PA) dari `results/power_sim.json` saja. Bentuk tertutup, pendekatan normal, tanpa pelatihan dan tanpa baris dataset. PA tidak menggantikan simulasi RV3(e).
- **`run_all.sh`.** Langkah R6b sebelum langkah MANIFEST.
- **`research/phase0/README.md`.** Bagian "Closed-form power addendum after the independent verification (task R6b)".
- **MANIFEST.** 35 → 37 entri (tambah `power_addendum.*`), semuanya OK; sha256 `b7ce4daf…`.
- **Label galat tipe I.** Diperbaiki di `40_power_sim.py` dan PS pada `c9b9087` (sebelum `e6a2666`); pembaruan ini hanya membetulkan dokumen yang masih menyebutnya belum diperbaiki.

### H9. Yang tidak diubah

- Keputusan keseluruhan dan per komponen: REVISE dengan default NO-GO; C1 NO-GO sebagai kebaruan, C2 REVISE bersyarat, C3 NO-GO, C4 ditunda, C5 NO-GO sebagai uji konfirmatori. Tidak ada yang dinaikkan menjadi GO.
- Berkas v1, aplikasi, `src/`, `tests/`, *notebook*, dan berkas hasil Fase 0 selain penambahan PA dan MANIFEST.
- Angka turunan peninjau yang tidak ada di `results/` (misalnya kontras macro-F1 ≈ +0,058) tidak diimpor sebagai bukti.
