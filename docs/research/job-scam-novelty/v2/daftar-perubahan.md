# Daftar Perubahan v1 → v2

Dokumen ini mencatat setiap perubahan dari v1 (commit `22e6c82`) ke v2. Kategorinya: klaim, angka, konstruk, metode, referensi, dan keputusan. Setiap entri memuat rumusan atau nilai lama beserta berkas v1 dan bagiannya, rumusan atau nilai baru, alasan, dan rujukan bukti. Berkas v1 tidak diubah; perubahan hanya berlaku di v2.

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
  - Satu-satunya kandidat inti bersyarat adalah C2 dalam bentuk sempit.
  - C1 menjadi replikasi non-baru, dan C3 menjadi deskriptif.
- **Alasan.** G1 gagal untuk C1, C3, C4 dan C5 sebagai kontribusi metode; G5 gagal dalam spesifikasi saat ini.
- **Bukti.** KEP paragraf pembuka, §2, §3.

### B2. Kontribusi "anotasi bukti *stand-off*"

- **Lama.** V1-03 §"Novelty Statement", "Kontribusi yang diklaim" butir 1: anotasi ada/tidaknya serta tipe bukti scam tekstual untuk `N_c` klaster fraud dan lowongan sah yang dipadankan, oleh dua anotator eksternal yang buta.
- **Baru.** C2 adalah pengukuran sempit khusus lowongan/EMSCAD.
  - Isinya koding manusia ganda, independen dan buta atas BTDM, dengan kategori "tidak ada bukti tekstual".
  - H2.2 (spesifisitas, yaitu koding posting sah) menjadi ko-primer.
  - Kebaruannya hanya pada objek, dan seluruhnya bersyarat RV1, RV5 dan gerbang pilot G1.
- **Alasan.** Konstruk bukti permukaan sudah terbit (P06), demikian pula isyarat yang dikode buta pada pesan penipuan dan pesan sah (P13). Pada lowongan, Naude sudah menipekan semua 866 fraud EMSCAD dengan kriteria tekstual. SCAMBENCH dan ViReCAX memotong C2 sebagian.
- **Bukti.** KEP §3 (C2); ADD3 P06, P13; REC `read_naude.json`, `read_scambench.json`, `read_virecax.json` `preemption` C2.

### B3. Kontribusi "recall terstratifikasi bukti × near-duplicate"

- **Lama.** V1-03 "Kontribusi yang diklaim" butir 2 dan RQ3/H3a (§"Research Questions", §"Hipotesis").
- **Baru.**
  - Interaksi 2×2: **NO-GO** sebagai kontribusi.
  - H3.1 (selisih recall menurut BTDM pada s < 0,3) turun menjadi deskriptif kecuali RV3 menunjukkan daya ≥ 0,8.
- **Alasan.**
  - Struktur C3 sudah ada (P08; L165; sebagian P06).
  - Recall item terekspos sudah di plafon 0,991.
  - MDE80 interaksi 0,179–0,197 bahkan dengan label sempurna; MDE80 H3.1 0,172–0,281 lawan SESOI 0,10.
- **Bukti.** KEP §3; PS §A3, §E.

### B4. Status klaim kebaruan

- **Lama.** V1-03 §"Novelty Statement": "tidak ditemukan karya terbit yang (a) mengukur dengan validasi manusia berapa bagian fraud ... yang dapat diidentifikasi dari teks lowongan, atau (b) menghubungkan recall detektor dengan bagian tersebut".
- **Baru.**
  - Untuk (a), tipologi manusia atas seluruh fraud EMSCAD sudah ada (Naude). Yang belum ditemukan adalah koding ganda independen dengan kesepakatan manusia-manusia dan kategori "tidak ada bukti" untuk fraud EMSCAD.
  - Untuk (b), interaksinya tidak teridentifikasi.
  - Kata "pertama", "first", "protokol baru", "interaksi orisinal" dan "text-decidability" dilarang dalam kalimat klaim (RV2).
- **Alasan.** Pembacaan sumber primer G0. Pencarian v1 melewatkan P01, P04, P05, P06, P08 dan P13 (KEP §5.1 F4).
- **Bukti.** REC `read_naude.json` `preemption` C2; MPA §(c) C2; KEP §6 RV2.

### B5. Modul A dan Modul B

- **Lama.** V1-README "Ringkasan Eksekutif" butir 4–5; V1-03 §"7. Modul A" dan §"9. Modul B".
- **Baru.**
  - Modul A (C4): **ditunda**; menjadi modul opsional setelah ada *baseline* encoder. Pengguna boleh menjadikannya pusat.
  - Modul B (C5): **NO-GO sebagai uji konfirmatori**; boleh menjadi studi kasus deskriptif yang ditunda.
- **Alasan.**
  - C4: lengan informatifnya memerlukan encoder atau LLM, karena hasil TF-IDF hampir pasti (0–1 *flip* dari 200).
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
- **Alasan.** Konstruk "bukti permukaan" sudah ada sejak P06. Pada P10, juri manusia mendekati tebakan sementara pengklasifikasi tidak. F3 terbantah untuk konstruk.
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
  - MDE80 NB sekitar 0,030 AP; dengan SE gabungan 0,068 (bersih) dan 0,089 (spesifik).
  - H1.1 hanya konfirmatori untuk encoder atau dataset baru, setelah dibekukan, dan menurut KEP harus diturunkan menjadi estimasi.
- **Alasan.**
  - Rencana R2 tidak buta.
  - Interval NB tidak mencakup ketidakpastian populasi klaster.
  - Daerah "absen" membutuhkan SD < 0,0087, sehingga aturan v1/R2 pada praktiknya hanya uji "> 0".
- **Bukti.** R4 §5–6; PS §B; REV §3.1; KEP §2 G5, §6 RV3(b).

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

### E4. Gerbang kesepakatan (G1)

- **Lama.**
  - V1-README §"Gerbang Sebelum Berkomitmen" G1: "Pilot anotasi buta 100 lowongan; κ ≥ 0,60".
  - V1-03 H2, prasyarat: "κ Cohen ... ≥ 0,60".
- **Baru.** Batas bawah satu sisi 95% κ ≥ 0,40, dilaporkan bersama κ̂.
  - Pilot: 150 teks fraud (satu per klaster) dan 50 teks sah, dua anotator eksternal, dan adjudikator.
  - Aturan NO-GO dikunci: bila batas bawah satu sisi κ < 0,40 setelah satu revisi *codebook*, arah BTDM (C2, C3, dan κ pengode C5) dinyatakan NO-GO.
- **Alasan.** Aturan κ̂ ≥ 0,6 seperti lempar koin pada κ 0,6 (0,48–0,51), dan aturan H2 v1 hampir tidak dapat lulus.
- **Bukti.** PS §C–D; KEP §5.1 F3, §6 RV5.

### E5. Label galat tipe I (koreksi internal v2; diterapkan sebagai catatan di REV §3.3, belum di PS §E dan `40_power_sim.py`)

- **Lama.** PS §E dan REV §3.3: "Galat tipe I pada α 0,05: 0,014–0,046".
- **Baru.** Angka itu laju satu sisi. Laju dua sisi: H3.1 rata-rata 0,054 (maks. 0,078); H3.P 0,078 / 0,108; H3.2 0,091 / 0,148; interaksi 0,054 / 0,076.
- **Alasan.** Temuan lensa validitas (O2), diverifikasi hakim dari `power_sim.json` `E.main`. Perbaikannya ditugaskan ke RV3(a).
- **Bukti.** KEP H3, §2 G5, §4 butir 3.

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
- **Baru.** Production and Operations Management 36(1): 143–163 (daring 2026-07-22). Ini satu-satunya selisih kecil dalam sampel 30 karya (L029).
- **Bukti.** REC `read_wang.json` `corrections_to_v1` butir 1; INV §3.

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
- **Baru.** Adendum: 117 karya (68 baris N menjadi 92 karya, ditambah P01–P24, X01 dan X02). Satu karya ditolak sebagai duplikat (N28e = L234).
- **Bukti.** ADD "Cakupan", "Duplikat yang ditolak".

### F9. Sitasi di matriks *prior art* (internal v2)

- **Lama.** 19 sel `matriks-prior-art.csv` pada commit `ad21fd0`, tidak berubah sampai `dbe8397` (sitasi pendek N08, N09, N26, N32, N43, N48–N55, N57–N61, dan `doi_or_url` N09).
- **Baru.** Sitasi lengkap terverifikasi. Kolom putusan C1–C5 tidak berubah. `matriks-prior-art.md` belum dibangun ulang.
- **Bukti.** ADD "Koreksi pada matriks prior-art"; `git diff` atas CSV.

### F10. `tools/build_addendum.py` (internal v2)

- **Lama.** Hanya menerima id N/X. Bagian 3 gagal dengan 48 galat.
- **Baru.** Skrip menerima id P (`is_extra`: pola `[XP]\d{2,}`), dan `--strict` keluar dengan kode 0. Id P dipertahankan, alih-alih dipetakan ke X seperti teks RV4, demi menjaga jejak rujukan KEP.
- **Bukti.** [laporan-revisi-g0.md](laporan-revisi-g0.md) §4.4; KEP §5.2 R-b, §6 RV4.

---

## G. Keputusan

### G1. Gerbang G0

- **Lama.** V1-README §"Gerbang Sebelum Berkomitmen" G0: "Baca penuh Jobu et al. (2026), Naudé et al. (2023), ViReCAX, DetoxBench, Wang et al. (2026), Xiao et al.; telusuri Google Scholar, Garuda/SINTA, Scopus, IEEE Xplore". Bila gagal: "Klaim dipersempit atau proyek turun menjadi replikasi plus Modul A/B".
- **Baru.** **Keputusan: REVISE (arah ini belum boleh masuk Fase 1).**
  - Revisi terbatas RV1–RV7 berlaku, diikuti gerbang G0b dengan peninjau independen.
  - Pemicu NO-GO: putusan *preempts* untuk irisan EMSCAD C2; kriteria keluar wajib tidak terpenuhi; atau pengguna menuntut kebaruan metodologis.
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
  - G1 diganti aturan pada E4.
  - G2 tidak boleh dimulai tanpa persetujuan eksplisit pengguna, karena melibatkan pelatihan/inferensi Transformer dan panggilan API LLM.
  - G3 dipindah ke rencana lisensi RV5, sedangkan C5 sebagai uji berstatus NO-GO.
- **Bukti.** KEP §3, §6, §8.

### G3. Nasib gagasan *counterfactual*

- **Lama.** V1-README tabel pembuka: "Tidak lolos sebagai judul utama; bertahan sebagai dua modul yang dipersempit".
- **Baru.**
  - F2 **sebagian ditegakkan**. Gagasan ini tidak tegak sebagai judul utama dengan data alami: hanya 10 dari 866 fraud punya tetangga sah ≥ 0,8, dan 3 dari 234 iklan pencurian identitas korporat.
  - Gagasan ini juga tidak lebih rendah dalam orisinalitas dibanding C1/C3.
  - C4 ditunda, tetapi pengguna boleh menjadikannya pusat.
- **Bukti.** KEP §5.1 F2, §8; R5 §4.
