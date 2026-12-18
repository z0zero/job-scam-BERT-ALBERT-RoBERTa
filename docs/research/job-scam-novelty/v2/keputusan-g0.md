# Keputusan Gerbang G0: Arah Penelitian Deteksi Lowongan Kerja Palsu

**Keputusan: REVISE (arah ini belum boleh masuk Fase 1).** Premis empirisnya terverifikasi dan tereproduksi, tetapi satu-satunya klaim inti yang mungkin lolos uji orisinalitas adalah C2 dalam bentuk sempit, yang masih bergantung pada empat teks belum terbaca dan pada kesepakatan anotator yang belum terbukti.

Sebelum Fase 1, revisi terbatas (tanpa anotasi, tanpa pelatihan Transformer, tanpa biaya) harus memenuhi kriteria keluar G0b di §6. Bila kriteria itu tidak terpenuhi, putusannya otomatis menjadi NO-GO.

Tanggal: 18 Desember 2026. Cabang: `research/job-scam-novelty`. Peran penulis dokumen: hakim G0. Dokumen ini tidak mengubah berkas v1, aplikasi, atau berkas hasil Fase 0.

**Istilah.** Dokumen ini memakai *bukti tekstual yang dapat diamati manusia* (BTDM), *klaster kemiripan leksikal*, dan *sensitivitas terhadap penghapusan near-duplicate*. Istilah lama ("text-decidability", "kampanye", "memorisasi") hanya dipakai saat mengutip atau menggambarkan v1.

**Singkatan sumber.** Semua jalur relatif terhadap akar repositori.

| Singkatan | Berkas |
|---|---|
| R1 | `research/phase0/results/pilot_reproduction.md` |
| PM | `research/phase0/results/pilot_models.json` |
| R2 | `research/phase0/results/controlled_experiment.md` (R2-plan: `controlled_experiment_plan.md`) |
| R3 | `research/phase0/results/reviewer_probes.md` (nomor RP) |
| R4 | `research/phase0/results/replication_report.md` |
| R5 | `research/phase0/results/naude_types.md` |
| PS | `research/phase0/results/power_sim.md` dan `power_sim.json` (bagian A–F) |
| ENV, DP, RP26 | `research/phase0/results/environment.json`, `data_provenance.json`, `rp26_external.json` |
| REV | `docs/research/job-scam-novelty/v2/revisi-konstruk-dan-statistik.md` |
| MPA | `docs/research/job-scam-novelty/v2/matriks-prior-art.md` |
| ADD3 | `docs/research/job-scam-novelty/v2/data/inventory-addendum-g0-part3.json` (karya P01–P24 dari panel *prior-art killer*) |
| V1R | `docs/research/job-scam-novelty/v2/data/v1-review-records.json` |
| V1-README, V1-01, V1-02 | `docs/research/job-scam-novelty/README.md`, `01-tinjauan-literatur.md`, `02-evaluasi-kandidat-novelty.md` |

**Pemeriksaan yang dilakukan hakim sendiri** (hanya baca, CPU ringan; unduhan disimpan di direktori kosong baru di `/tmp/claude-0/s/256286909263/scratchpad/g0/synth/`):

- **(H1) P01, Li 2026.** Abstrak dibaca dari rekaman OpenAlex untuk DOI 10.1109/ISPDS72500.2026.11808894. Isinya sesuai dengan catatan ADD3 P01.
- **(H2) P06, Caselli dkk. 2020.** PDF ACL Anthology `2020.lrec-1.760` dibaca pada §4.1 dan Tabel 7. Satu karakterisasi panel perlu dikoreksi (lihat §4).
- **(H3) Galat tipe I.** Laju dua sisi dihitung ulang dari `power_sim.json`, kunci `E.main` (`power_a05 + p_reversed` pada θ = 0).
- **(H4) MANIFEST.** `sha256sum -c results/MANIFEST.sha256`: 33 entri, semuanya OK, tetapi `power_sim.json` dan `power_sim.md` tidak tercantum.

---

## 1. Cara kriteria ditetapkan

- Kriteria G1–G6 dan aturan GO/REVISE/NO-GO ditetapkan oleh orkestrator **setelah** hasil empiris Fase 0 (R1–R5) diketahui, tetapi **sebelum** panel G0 berjalan.
- Akibatnya kriteria itu tidak buta terhadap hasil Fase 0 dan tidak boleh dibaca sebagai praregistrasi. Masalah serupa juga ada di tingkat eksperimen: rencana R2 tidak buta, karena rekaman review v1 yang lebih awal sudah memuat kontras CONTROL − PURGED 0,079 PR-AUC (R4 §5).
- Keputusan ini karena itu adalah penilaian beralasan atas bukti yang ada, bukan uji konfirmatori.
- Cakupan G0: hanya memutuskan apakah arah ini boleh masuk Fase 1. Fase 1 akan melibatkan anotasi manusia, pelatihan Transformer, dan mungkin biaya. Masing-masing tetap memerlukan persetujuan eksplisit pengguna (§8).
- Biaya yang sudah dikeluarkan (*sunk cost*) bukan kriteria.

---

## 2. Penilaian kriteria G1–G6

| Kriteria | Putusan | Bukti utama (berkas, bagian/kunci) | Celah yang tersisa |
|---|---|---|---|
| **G1 Orisinalitas** | **Sebagian.** Gagal untuk C1, C3, C4 dan C5 sebagai kontribusi metode. C2 bertahan hanya sebagai pengukuran sempit khusus lowongan/EMSCAD. | **C1.** Desainnya sudah terbit dengan telaah sejawat untuk spam SMS. P01 (H1; ADD3 P01): satu test set tetap 2.064 pesan, dua lengan latih dengan ukuran dan jumlah per kelas identik, 5.159 pesan yang sudah dideduplikasi, fitur TF-IDF, koreksi untuk 18 perbandingan. Preseden grey: N33 dan N34. Efek pada EMSCAD sudah dilaporkan oleh L084 (telaah sejawat), L209, L253 dan N39 (MPA §(c) C1). Kontrol yang dipadankan kemiripan sudah punya preseden: P05 (ADD3, abstrak). Pengamatan bahwa *lookup* 1-NN hampir menyamai SVM juga sudah terbit sebagai fenomena umum: P04 (ADD3, teks penuh sebagian). **C3.** Strukturnya sudah ada: P08 pada tingkat dataset, L165 dan L232 (MPA §(c) C3), dan sebagian P06 (§4). **C2.** Konstruk "ada/tidaknya bukti permukaan" dengan anotasi multi-anotator sudah terbit di ranah bahasa abusif (P06 §4.1; H2). Kehadiran isyarat yang dikode buta pada pesan phishing dan pesan sah juga sudah ada (P13, ADD3, abstrak). Belum ditemukan karya yang mengode ganda, independen, dengan kesepakatan manusia-manusia dan kategori "tidak ada bukti" untuk fraud EMSCAD (MPA §(c) C2, "belum ditemukan terbit"). | Empat teks penentu belum terbaca: badan jurnal Jobu, Lee & Cho, Wang dkk. POM, dan artikel Sun dkk. (MPA §(d) baris 1–4). Penerimaan *reviewer* atas C2 sebagai sumber daya domain belum dapat dinilai sebelum ada hasil. |
| **G2 Signifikansi** | **Sebagian** | **C1.** Hanya mengukur ulang fenomena yang sudah terbit. Pada Fase 0, *purge* tidak mengubah urutan rata-rata AP model linear: FULL 0,9407 / 0,9325 / 0,9300 / 0,9210 dan PURGED 0,8529 / 0,8428 / 0,8340 / 0,8109 untuk M1/M3/M4/M2 (R2 §5; M3 dengan K = 10). **C3.** Tidak menambah informasi, karena recall item terekspos sudah di plafon 0,991 (PS §A3). **C2 + H2.2 (spesifisitas).** Berpotensi signifikan. Sebagian keluarga isyarat regex lebih sering muncul pada posting sah (gaji tak realistis justru lebih sering pada fraud, 152/866 lawan 390/17.014; R3 RP71): biaya, kontak di luar platform, atau ID/bank 6,8% fraud lawan 11,3% sah (R3 RP74, REPRODUCED); urgensi 89/866 lawan 2.222/17.014 (R3 RP71). Bila dikonfirmasi oleh manusia, hasil ini mengubah cara membangun penjelasan *red-flag*, termasuk heuristik aplikasi di `src/models/heuristics.py`. **Ancaman.** Ketiadaan BTDM tidak berarti tidak ada sinyal yang dapat dipakai mesin: pada P10 juri manusia mendekati tebakan, sedangkan pengklasifikasi tidak (ADD3 P10). | Signifikansi C2 bergantung pada H2.2 dijadikan ko-primer dan pada G1 kesepakatan. |
| **G3 Premis empiris** | **Lulus**, untuk premis yang direvisi. Premis v1 untuk interaksi C3 terbantah. | Kontras primer +0,0757 AP, NB 95% [+0,0547; +0,0967], 30/30 partisi > 0; recall pada FPR 1% +0,1095 (R2 §1). Ulang ruang-bersih menghasilkan 27 berkas yang identik byte demi byte (R4 §1). Implementasi independen: +0,0749 [+0,0539; +0,0959] (R4 §2). Koreksi R4 sudah dimasukkan di REV §0 dan §2.7: sekitar separuh efek bersifat generik (+0,034 AP), komponen spesifik near-duplicate +0,041 [+0,013; +0,069] (R4 §3); dalam setiap bin kemiripan, recall hampir sama di ketiga kondisi (rentang maksimum 0,050; PS §A2). Premis interaksi C3 terbantah oleh plafon: recall terekspos 0,991 (PS §A3). Premis "efek spesifik near-duplicate" belum mapan: IK gabungan [−0,021; +0,103] (PS §B, tabel dekomposisi). | Satu keluarga model. SE klaster untuk NEXT-NEAREST masih asumsi skala (PS §B). |
| **G4 Kelayakan** | **Sebagian** | **Data.** EMSCAD diambil dari rilis Kaggle (CC0 menurut pengunggah) dan belum dicek terhadap file asli Aegean (DP `relation_to_original`; R4 §7 butir 6). Repositori Naude tidak punya berkas lisensi (R5 §1, §8 butir 6). Lisensi Mafindo hanya tag MIT dari pengunggah (RP26). **Kesepakatan.** Belum ada bukti manusia-manusia untuk konstruk ini. Prior analog: Moyo 0,27 lalu 0,03; Sun 0,31–0,92 per flag, tetapi satu manusia lawan GPT-4o (MPA §(c) C2); P06 0,61 dengan anotator yang juga penulis makalah (H2). Gerbang G1 dengan n = 150 lulus dengan peluang 0,41–0,42 bila κ sebenarnya 0,5, dan paling tinggi 0,06 bila κ 0,4 (PS §D). **Tenaga.** Menurut asumsi REV §5 (belum diukur): pilot 13–27 jam, anotasi utama 68–135 jam, dengan sekurang-kurangnya dua anotator yang bukan peneliti. **Komputasi.** Fase 0 berjalan tanpa GPU (ENV `gpu`). | Kesepakatan yang diharapkan belum didukung bukti. Ketersediaan anotator dan anggaran belum dikonfirmasi. Biaya GPU encoder belum diukur. |
| **G5 Rancangan statistik** | **Gagal dalam spesifikasi saat ini; dapat diperbaiki** | **H1.1 (NEXT-NEAREST − PURGED) tidak diagnostik.** Kedua himpunan baris yang dihapus berbeda kemiripannya; baris NEXT-NEAREST turun sampai kosinus 0,50 (sah) dan 0,24 (fraud) (R4 §3). Karena itu efek positif sudah terprediksi hanya dari ketergantungan bertingkat (PS §A2). **H1.3.** Dayanya belum dihitung ([BELUM], REV §4). **H3.1.** MDE80 0,172–0,281, jauh di atas SESOI 0,10 (PS §E, tabel MDE). Strata rendahnya juga terkonfon kemiripan sisa: recall 0,411 / 0,800 / 0,933 pada bin s [0; 0,1), [0,1; 0,2) dan [0,2; 0,3) (PS §A2). **Label galat tipe I keliru.** Angka 0,014–0,046 (PS §E) adalah tingkat satu sisi. Tingkat dua sisi menurut H3: H3.1 rata-rata 0,054, maksimum 0,078; H3.P 0,078 / 0,108; H3.2 0,091 / 0,148; interaksi 0,054 / 0,076. **Yang sudah baik.** Karakteristik operasi gerbang G1 (PS §D); MDE C1 dilaporkan jujur (PS §B); MDE80 H2.2 0,077–0,102 (PS §F), mendekati SESOI 0,10. | Semua celah ini dapat ditutup dengan simulasi dan eksperimen linear di CPU (§6). |
| **G6 Integritas** | **Lulus**, dengan catatan kecil yang disebut | **R1.** 415 nilai JSON: 404 eksak, 11 dalam toleransi, 0 *mismatch*; tiga *mismatch* prosa v1 sudah dijelaskan (R1 *Summary*). **R3.** Status akhir 80 REPRODUCED / 9 SENSITIVE / 10 NOT-REPRODUCIBLE; yang NOT-REPRODUCIBLE tidak dipakai (R3; R4 §4). **R4.** Ulang ruang-bersih identik. **Catatan terbuka (tidak kritis):** MANIFEST belum mencakup `power_sim.*` (H4); label galat tipe I (H3); RP49 bergantung pada layanan daring (R4 §7 butir 5); `r2_rerun_check.json` tidak diregenerasi oleh `run_all.sh` (R4 §7 butir 7). | Sejumlah angka panel tidak direproduksi di `results/` dan **tidak dipakai** dalam keputusan ini (§4). |

**Penerapan aturan keputusan.** G3 dan G6 lulus. G1, G2 dan G4 bernilai sebagian, dan G5 gagal dalam bentuk yang dapat diperbaiki. Syarat REVISE terpenuhi bila revisi terbatas dapat menutup celahnya. Penilaian per kriteria:

- **G5:** dapat ditutup oleh revisi terbatas.
- **G4:** dapat ditutup sebagian oleh revisi terbatas. Sisanya, yaitu kesepakatan nyata, hanya dapat diketahui di pilot G1 Fase 1, dengan aturan NO-GO yang dikunci lebih dulu.
- **G1:** revisi tidak dapat *menciptakan* orisinalitas. Revisi hanya dapat memastikan apakah irisan sempit C2 memang belum ter-*pre-empt* dan merumuskan klaim tanpa kata "pertama".

Karena itu REVISE ini dibatasi oleh pemicu NO-GO yang keras (§6). REVISE tidak dipakai untuk menunda NO-GO: bila irisan C2 ternyata ter-*pre-empt*, atau bila tujuan pengguna menuntut kebaruan metodologis, putusannya NO-GO.

---

## 3. Keputusan per komponen

| Komponen | Keputusan | Alasan |
|---|---|---|
| **C1 sebagai klaim kebaruan.** Rumusan v1 dan revisi: test tetap, *purge* near-duplicate bersih dari kontrol seukuran, porsi eksak dipisah. | **NO-GO** sebagai kontribusi orisinal | Desainnya sudah terbit dengan telaah sejawat: P01 (H1). Preseden grey: N33 dan N34. Efek pada EMSCAD sudah dilaporkan: L084, L209, L253, N39 (MPA §(c) C1). Kontrol yang dipadankan kemiripan: P05. |
| **C1 sebagai estimasi pendukung.** "Ketergantungan deteksi pada kemiripan latih" pada EMSCAD-linear, dengan near-duplicate sebagai ujungnya. | **REVISE**: dipertahankan sebagai replikasi non-baru dan bab deskriptif | Premis kuat dan tereproduksi (R2 §1; R4 §1–3). Klaim "spesifik near-duplicate" dicabut dari judul dan abstrak karena IK gabungannya memuat 0 (PS §B). Eksperimen L1/L2 (REV §3.7) yang menentukan apakah komponen spesifik itu punya isi. |
| **C2.** Koding manusia ganda, independen dan buta atas BTDM pada fraud EMSCAD, dengan kategori "tidak ada bukti tekstual" dan koding posting sah untuk spesifisitas (H2.2). | **REVISE**: kandidat inti satu-satunya, bersyarat | Hanya klaim ini yang tidak dinilai inkremental oleh panel mana pun. Panel *prior-art killer* dan *steelman* menilainya *narrow-but-original*; panel signifikansi menyebutnya klaim yang paling berpotensi signifikan. Konstruknya sudah terbit di domain lain (P06, P13), jadi kebaruannya hanya pada objek (lowongan/EMSCAD). Syaratnya: penutupan kebaruan RV1, H2.2 menjadi ko-primer, dan gerbang G1 dengan aturan NO-GO terkunci (§6). |
| **C3, interaksi 2×2** (bukti × near-duplicate × recall) sebagai kontribusi | **NO-GO** | Strukturnya sudah ada (P08; L165; sebagian P06). Interaksinya tidak teridentifikasi di plafon 0,991 (PS §A3). MDE80 interaksi 0,179–0,197 bahkan dengan label sempurna (PS §E). |
| **C3 sebagai H3.1** (selisih recall menurut BTDM pada s < 0,3) | **Turun menjadi deskriptif** kecuali RV3 menunjukkan daya ≥ 0,8 untuk efek yang masuk akal | MDE80 0,172–0,281 lawan SESOI 0,10 (PS §E). Konfon kemiripan sisa (PS §A2). Simulasi bagian E tidak memodelkan korelasi E dengan s (PS §E, deskripsi model). |
| **C4.** Set kontras tulisan tangan: kontrafaktual dengan tiruan benign. | **Ditunda.** Bukan inti Fase 1; modul opsional setelah baseline encoder ada. Pengguna boleh menjadikannya pusat (§8). | Orisinalitasnya transfer domain, setara dengan C2 (MPA §(c) C4). Desain kausalnya paling bersih. Namun lengan yang informatif membutuhkan encoder atau LLM, karena hasil TF-IDF hampir pasti: 0–1 *flip* dari 200 posting (PM, kunci `payload`; R1). Biaya penulisan 100–150 jam baru berupa asumsi (REV §5). |
| **C5.** Cek fakta lowongan Indonesia: kepalsuan ditetapkan di luar teks. | **NO-GO** sebagai uji konfirmatori; studi kasus deskriptif opsional, ditunda | Kerangka sampelnya dipilih menurut hasil: 81,1% bantahan bertumpu pada klarifikasi resmi (R3 RP55), sehingga H5.1 hampir benar menurut konstruksi. Teksnya termediasi: hanya 142 tampak verbatim, 106 di antaranya ≥ 30 kata (RP52), dengan median 52 kata (RP57). Lisensi belum jelas (RP26). |
| **Pivot A.** Re-evaluasi BERT/ALBERT/RoBERTa tesis dengan sadar-kemiripan (*steelman* S*, signifikansi P1). | **Bukan inti** (G1 gagal: inkremental). Diizinkan sebagai bab tesis setelah ada persetujuan pelatihan Transformer. | Penilaian G1–G6, sebagian belum terverifikasi: G1 inkremental (L209, L253, L227; P01; P04); G2 tinggi untuk tesis, sedang untuk bidang; G3 hanya terverifikasi untuk model linear; G4 biaya GPU belum diukur; G5 MDE80 encoder 0,041–0,082 AP lawan SESOI 0,03 (PS §B *encoder planning*); G6 tidak berlaku. Tidak boleh ada klaim peringkat di bawah MDE. |
| **Pivot B.** Heterogenitas lintas korpus dalam sensitivitas terhadap penghapusan near-duplicate (*prior-art killer*). | **Belum terverifikasi.** Cadangan; penilaian meja di RV6. | P01 melaporkan efek nol pada spam SMS: keunggulan tumpang-tindih −0,62 sampai −0,02 poin macro-F1, tanpa efek primer setelah koreksi (H1). Efek pada EMSCAD besar (R2 §1). Menjelaskan perbedaan itu bisa orisinal, tetapi belum dicek. G4: lisensi korpus lain belum diperiksa. |
| **Pivot C.** Prioritas kontrafaktual pengguna dipindahkan ke verifikasi impersonasi berbasis referensi pada data Indonesia. | **Belum terverifikasi; ditunda** | Fakta datanya sebagian terverifikasi: 73,6% bantahan memakai kata impersonasi (R3 RP55). Datanya kecil (RP52), lisensinya belum jelas, dan Garuda/SINTA tidak terjangkau. |
| **Pivot D.** Catatan "membaca skor EMSCAD": 1-NN, ketergantungan bertingkat, residu setelah dedup eksak. | **Diizinkan sebagai produk sampingan** (bab tesis atau catatan lokakarya). Bukan kontribusi yang lolos G1. | G1 inkremental (P04; L164). G3 dan G6 lulus: M4 AP 0,9300 lawan M1 0,9407 pada FULL (R2 §5); residu setelah dedup eksak +0,060 AP (R2 §6.1). Tidak butuh data baru. |

---

## 4. Verifikasi hakim atas klaim panel

1. **P01 terverifikasi** pada tingkat abstrak (H1). P01 menyandingkan dua lengan latih berukuran dan berkomposisi kelas sama pada test set tetap. Itu inti desain C1. Teks penuhnya (IEEE) belum dibaca, jadi belum diketahui apakah lengan P01 membuang near-duplicate dari *item uji*.
2. **P06 terverifikasi, dengan dua koreksi** (H2).
   - Definisi "Explicit ... always has a surface evidence" dan "Implicit ... does not have any surface evidence" benar (§4.1).
   - Kappa Fleiss 0,61 berasal dari putaran pertama tiga anotator **yang juga penulis makalah**. Angka 0,86 diperoleh pada putaran kedua atas himpunan yang sama, *setelah diskusi*. Keduanya bukan prior yang sah untuk anotator eksternal yang buta.
   - Tabel 7 adalah klasifikasi **tiga kelas** (NOTABU/IMP/EXP). Recall IMP 0,098 berarti pesan implisit jarang *diberi label implisit*, bukan bahwa pesan itu luput sebagai abusif. Panel *prior-art killer* menyebutnya "detector performance by surface-evidence class"; itu berlebihan. P06 hanya memotong sebagian sumbu bukti C3. Putusan NO-GO untuk interaksi C3 tetap berdiri atas dasar P08 dan plafon (PS §A3).
3. **Label galat tipe I (temuan lensa validitas O2) terverifikasi** (H3). Rata-rata dua sisi H3.2 tepat 0,0915, jadi 0,091 (dipakai di sini) dan 0,092 (angka lensa) hanya beda konvensi pembulatan, bukan selisih substantif.
4. **MANIFEST terverifikasi** (H4): 33 entri OK; `power_sim.*` tidak tercantum.
5. **Angka panel yang tidak dipakai** karena tidak tereproduksi di `research/phase0/results` dan bukan dari sumber primer yang dikutip:
   - metrik tesis di `artifacts/summary/` (belum direproduksi Fase 0);
   - turunan per partisi dari panel signifikansi (misalnya "12/30 partisi");
   - pemeriksaan `checks1-4.json` lensa validitas, yang berada di *scratchpad* dan tidak di-*commit* (misalnya Spearman 0,48 dan eksposur 38,6% pada split per `job_id`);
   - estimasi subjektif agen "10–15%".

   Konfon kemiripan sisa tetap didukung oleh PS §A2 tanpa angka-angka itu.

---

## 5. Perubahan terhadap v1 dan terhadap rekomendasi review

### 5.1 Asumsi F1–F6

| Asumsi | Hasil | Dasar |
|---|---|---|
| **F1.** Peringkat v1 dan skor kasar juri 6,6 | **Terbantah sebagai bukti** | Juri sendiri menyebut 6,6 belum ditelaah adversarial (V1R `judge.recommended`; V1-README "Skor Kandidat"). Sub-skor orisinalitas 5,5 dan total 6,43 (V1-02 §1; V1R `judge.scores[0]`) diberikan sebelum P01, P04, P06, P08 dan P13 diketahui. Rasionalnya memuat "how recall depends on that", yang di Fase 0 degeneratif di plafon (PS §A3). Tidak ada skor v1 yang dibawa ke depan. |
| **F2.** Penurunan prioritas *Counterfactual Job Scam Detection* | **Sebagian ditegakkan** | Tegak sebagai judul utama dengan data alami: hanya 10 dari 866 fraud punya tetangga sah ≥ 0,8 (1,2%), dan 3 dari 234 iklan pencurian identitas korporat (R5 §4). Tidak tegak sebagai peringkat orisinalitas: C1 dan C3 sama inkrementalnya dengan C4, dan C4 punya desain kausal paling bersih. C4 dipertahankan sebagai modul, dan pengguna boleh menaikkannya (§8). |
| **F3.** "Text-decidability" sebagai konstruk pusat; Modul A/B | **Terbantah** untuk konstruk; **melemah** untuk modul | Konstruk "bukti permukaan" sudah ada sejak P06. P10 menunjukkan bahwa apa yang tak teramati manusia masih dapat dideteksi mesin. Aturan H2 v1 hampir tidak dapat lulus: P(terdukung) 0,000 / 0,097 / 0,828 pada κ 0,27 / 0,45 / 0,6 (PS §C, sensus, π0 = 0,7). Gerbang κ̂ ≥ 0,6 seperti lempar koin pada κ 0,6: 0,48–0,51 (PS §D). Modul A menjadi C4 (ditunda); Modul B menjadi C5 (NO-GO sebagai uji). |
| **F4.** Rekomendasi review R-a sampai R-f | **Melemah** | Lihat §5.2. Pencarian R-a melewatkan karya terdekat (P01, P04, P05, P06, P08, P13). R-e3 masih melebih-lebihkan spesifisitas, karena sekitar separuh efek bersifat generik (R4 §3). Gagasan bahwa interaksi C3 adalah kontribusi orisinal **terbantah**. |
| **F5.** Kesimpulan agen *prior-art* | **Melemah** | "Tidak ada klaim yang ter-*pre-empt* penuh" hanya benar bila klaim dibatasi ke EMSCAD. Pada tingkat metode, P01 memotong desain C1 (H1). "Lebih dari 50% *reviewer* menilai inkremental" ditegakkan dan diperkuat. Angka "10–15%" adalah estimasi subjektif dan dibuang. "Silang 2×2 C3 tidak ditemukan" benar sebagai pernyataan pencarian, tetapi tidak relevan karena interaksi itu tidak teridentifikasi. |
| **F6.** Rencana R2 sebagai praspesifikasi konfirmatori; pemeriksaan ketahanan sebagai konfirmasi independen | **Ditegakkan (koreksi R4 berlaku)** | Rencana tidak buta (R4 §5). Variasi ketahanan berbagi partisi; korelasi word12–char5 0,94, dan EQUALISED adalah kontras primer dengan satu *draw* (R4 §6). Tambahan hakim: kriteria G0 sendiri juga ditetapkan setelah hasil diketahui (§1). |

### 5.2 Rekomendasi review R-a sampai R-f

| Rekomendasi | Status setelah G0 |
|---|---|
| R-a verifikasi sumber primer | Dijalankan, tetapi belum lengkap. Masih terbuka: badan jurnal Jobu, Lee & Cho, Wang POM, artikel Sun, teks penuh P01, naskah Xiao (MPA §(d)). Diteruskan ke RV1. |
| R-b audit inventaris | Dijalankan untuk N01–N68. ADD3 (P01–P24) belum dapat dibangun karena `build_addendum.py` hanya menerima id N/X. Diteruskan ke RV4. |
| R-c reproduksi | Selesai dan lulus (R1, R3, R4). |
| R-d eksperimen linear terkendali | Selesai. Dilengkapi NEXT-NEAREST (R4 §3). Kontrol yang dipadankan distribusi kemiripan dan SE klaster terhitung masih kurang. Diteruskan ke RV3 (L1/L2). |
| R-e1 BTDM | Diterima sebagai istilah. Keandalannya belum terbukti, dan konstruknya sudah terbit di domain lain (P06). |
| R-e2 klaster kemiripan leksikal | Diterima sebagai unit *resampling*. Klaster fraud hampir berupa *clique*: kuantil 5% kosinus minimum 0,790 (PS §A1). |
| R-e3 sensitivitas terhadap penghapusan near-duplicate | Diterima dengan modifikasi: dibaca sebagai "ketergantungan deteksi pada kemiripan latih", dengan near-duplicate sebagai ujungnya (R4 §3; PS §A2). |
| R-f konsistensi statistik; orisinalitas interaksi C3 | Konsistensi baru sebagian (REV §4 masih memuat [BELUM]; label tipe I keliru). Orisinalitas interaksi ditolak. |

---

## 6. Revisi terbatas dan kriteria keluar gerbang G0b

Semua revisi di bawah berjalan tanpa anotasi manusia, tanpa pelatihan atau inferensi Transformer, tanpa panggilan LLM, dan tanpa biaya. **Aturan default:** bila satu kriteria keluar wajib tidak terpenuhi saat G0b, putusan G0b adalah **NO-GO** untuk arah ini, dan pivot B atau D dinilai sebagai pengganti.

| Kode | Revisi | Pelaksana | Kriteria keluar (terukur) |
|---|---|---|---|
| **RV1** | Penutupan kebaruan untuk C2 dan C1. Baca: (a) badan jurnal Jobu dkk., *Array* 101191; (b) Lee & Cho 2025; (c) Wang dkk. 2026 POM; (d) artikel Sun dkk. 2026; (e) teks penuh P01. Cari naskah Xiao dkk. menurut judul dan ORCID 0000-0003-2149-8269. Buka repositori N67. | Pengguna, untuk teks berbayar lewat akses perpustakaan (tanpa membeli). Agen, untuk sumber terbuka. | Setiap karya punya rekaman `read_*.json` dengan tingkat akses dan putusan C2 ∈ {no, partially, preempts}. **Wajib:** tidak ada putusan `preempts` untuk irisan EMSCAD C2. Bila ada, hasilnya NO-GO. Bila (a)–(d) tetap tak terjangkau, pengguna harus menerima risiko itu secara tertulis, dan putusan G1 di G0b tidak boleh lebih tinggi dari "sebagian". |
| **RV2** | Tulis ulang klaim. C1 menjadi replikasi; C2 menjadi pengukuran sempit dengan H2.2 sebagai ko-primer; C3 menjadi deskriptif; C4 dan C5 sesuai §3. Kutip P01, P04, P05, P06, P08, P10, P13, N33, N34, L084, L165, L209, dan nyatakan batas cakupan pencarian. | Agen | Dokumen klaim baru memuat semua kutipan tersebut. Pemeriksaan `grep` pada kalimat klaim menemukan **0** kemunculan "pertama", "first", "protokol baru", "interaksi orisinal" atau "text-decidability" (kecuali kutipan v1). |
| **RV3** | Perbaikan statistik di CPU. (a) Perbaiki label galat tipe I di `40_power_sim.py` dan REV, laporkan laju dua sisi. (b) Turunkan H1.1 menjadi estimasi. Bekukan prediksi invariansi L1 dengan sha256 sebelum dijalankan, lalu jalankan L1 dan L2 (REV §3.7). Simpan skor NEXT-NEAREST per item dan hitung SE klaster secara langsung. (c) Simulasikan ulang H3.1 dengan E berkorelasi dengan s dan penyesuaian untuk s kontinu. (d) Hitung π0 dengan sekurang-kurangnya dua lebar *codebook*, dengan dan tanpa bukti-karena-ketiadaan. Opsional: bila `predictions.csv` tesis masih ada, hitung recall per bin kemiripan latih tanpa menjalankan model. | Agen (CPU) | Hash prediksi L1 di-*commit* sebelum hasil L1 ada. Hasil L1/L2 tersimpan di `research/phase0/results` dan tercantum di MANIFEST. Setiap hipotesis konfirmatori yang dipertahankan punya MDE80 ≤ SESOI-nya; bila tidak, diberi label deskriptif. Tabel konsistensi tidak lagi memuat [BELUM] pada baris konfirmatori, kecuali sel yang hanya dapat diisi pilot G1 (κ, laju anotasi), yang ditandai eksplisit. |
| **RV4** | Integritas dan inventaris. Petakan id P → X di ADD3; jalankan `build_addendum.py --strict`; regenerasi MANIFEST termasuk `power_sim.*` dan keluaran L1/L2; masukkan `16_r2_rerun_check.py` ke `run_all.sh` atau dokumentasikan pengecualiannya. | Orkestrator / agen | `build_addendum.py --strict` keluar dengan kode 0. `sha256sum -c MANIFEST.sha256` OK untuk semua berkas di `results/`. |
| **RV5** | Kelayakan dan protokol pilot G1, di atas kertas saja (tidak ada pelabelan). Draf *codebook* dibekukan dengan sha256. Protokol: 150 teks fraud (satu per klaster) dan 50 teks sah, dua anotator eksternal, adjudikator. Aturan NO-GO dikunci: bila batas bawah satu sisi κ < 0,40 setelah satu revisi *codebook*, arah BTDM (C2, C3, dan κ pengode C5) adalah NO-GO. Rencana lisensi untuk EMSCAD, label Naude dan Mafindo. | Agen menulis; pengguna mengonfirmasi | Protokol dan *codebook* ber-hash di-*commit*. Pengguna mengonfirmasi secara tertulis: ada ≥ 2 anotator yang bukan peneliti, anggarannya (nol atau jumlah tertentu), dan jalur lisensinya. |
| **RV6** | Penilaian meja pivot B: baca teks penuh P01, P02 dan P15, periksa lisensi korpus pembanding. Tidak ada eksperimen. | Agen | Tabel G1–G6 untuk pivot B dengan label tingkat verifikasi per sel. |
| **RV7** | Keputusan pengguna: (a) apakah tujuan tesis atau publikasi menuntut kebaruan metodologis; (b) pusat Fase 1 C2 atau C4; (c) persetujuan untuk pilot G1. | Pengguna | Jawaban tertulis. **Bila (a) = ya, putusan G0b adalah NO-GO** untuk arah ini, karena tidak ada klaim yang lolos sebagai kebaruan metode (§2 G1). |

**Gerbang G0b.** Seorang peninjau adversarial independen menilai ulang G1–G6 terhadap klaim RV2. Syarat lulus G0b:

- G1 lulus atau sebagian dengan celah kecil yang disebut, setelah RV1;
- G5 lulus setelah RV3;
- G4 lulus setelah RV5, di luar κ nyata yang memang ditetapkan oleh pilot.

Lulus G0b hanya mengizinkan **pilot G1**, bukan anotasi utama atau pelatihan encoder. Keduanya menunggu hasil pilot dan persetujuan pengguna.

---

## 7. Langkah berikutnya, berurutan

1. Orkestrator meng-*commit* artefak G0 (berkas ini, REV, `power_sim.*`, addendum bagian 1–3) dan meregenerasi MANIFEST (RV4).
2. RV2: tulis ulang klaim. RV3(a): perbaiki label tipe I.
3. RV1: penutupan kebaruan. Teks berbayar dibaca oleh pengguna, bila aksesnya ada.
4. RV3(b): bekukan prediksi L1 dengan hash, lalu jalankan L1 dan L2 di CPU. RV3(c)–(d): simulasi ulang.
5. RV5: protokol pilot G1 dan *codebook* di atas kertas, rencana lisensi.
6. RV6: penilaian meja pivot B.
7. RV7: keputusan pengguna.
8. G0b: tinjauan adversarial independen terhadap kriteria keluar §6.
9. Bila G0b lulus dan pengguna menyetujui: pilot G1 dengan aturan NO-GO terkunci. Setelah itu G1-pilot menjadi gerbang baru sebelum anotasi utama atau pelatihan encoder.

---

## 8. Tindakan yang memerlukan persetujuan eksplisit pengguna

Tidak ada tindakan berikut yang boleh dimulai hanya berdasarkan dokumen ini:

- **Anotasi manusia dalam bentuk apa pun:** pilot G1 (200 teks), sensus utama, koding cek fakta C5, dan penulisan item kontras C4 (karena itu data buatan manusia).
- **Perekrutan atau pembayaran anotator**, dan setiap **pengeluaran uang**: honor, sewa GPU, pembelian artikel, API berbayar.
- **Pelatihan atau inferensi Transformer**, termasuk re-evaluasi BERT/ALBERT/RoBERTa tesis (pivot A) dan lengan encoder C4, juga bila memakai kuota GPU gratis.
- **Panggilan API LLM** (misalnya lengan LLM H4.2).
- **Menghubungi pihak ketiga atas nama pengguna**: penulis Naude dkk. untuk lisensi, Mafindo, penulis karya yang belum terbaca.
- **Memilih C4 (kontrafaktual) sebagai pusat** menggantikan C2, karena hal ini mengubah alokasi tenaga Fase 1.
- **Keputusan publikasi**: target venue dan pengiriman naskah.

---

## 9. Perbedaan pendapat panel dan cara menimbangnya

| Isu | Posisi panel | Penimbangan hakim |
|---|---|---|
| Putusan keseluruhan | Keempat panel merekomendasikan REVISE. *Prior-art killer* menambahkan: NO-GO bila kebaruan metodologis dituntut. | Kesepakatan panel tidak diambil begitu saja; setiap kriteria dinilai ulang (§2). Syarat bersyarat *prior-art killer* diadopsi sebagai pemicu NO-GO di RV7(a). G1, sebagaimana didefinisikan, tidak menuntut kebaruan metode. Kontribusi sumber daya domain dapat memenuhinya di venue yang realistis, sebagaimana P13 terbit di *Data in Brief* (ADD3 P13). Itu sebabnya putusannya REVISE, bukan NO-GO. |
| Calon inti | *Steelman*: inti S*, yaitu C1 yang diperluas ke encoder tesis. Signifikansi: catatan "membaca skor EMSCAD". *Prior-art killer* dan validitas: C2 dengan gerbang G1. | Dipilih C2, karena hanya C2 yang tidak dinilai inkremental oleh panel mana pun. S* dinilai *steelman* sendiri dengan keyakinan rendah, dan komponennya sudah terbit (P01, P04, L209). S* dan catatan EMSCAD tetap diizinkan sebagai bab tesis non-baru (pivot A dan D). |
| F2 (kontrafaktual) | Dua panel: ditegakkan (signifikansi, *steelman*). Dua panel: melemah (*prior-art killer*, validitas). | Sebagian ditegakkan (§5.1). Kelayakan data alami menolak C4 sebagai judul utama, tetapi orisinalitas tidak menempatkannya di bawah C1/C3. Pilihan pusat diserahkan kepada pengguna. |
| Kelayakan C2 | Validitas: risiko tinggi; prior κ 0,03–0,31. *Prior-art killer*: P06 κ 0,61. | Kedua prior lemah. Rentang dari Moyo dan Sun bukan kesepakatan manusia-manusia atas konstruk ini. Angka P06 berasal dari anotator yang juga penulis dan putaran pertama (H2). Karena itu tidak ada prior yang dipakai sebagai bukti kelayakan. Yang dipakai adalah gerbang pilot dengan NO-GO terkunci (RV5). |
| P06 dan C3 | *Prior-art killer*: Tabel 7 = kinerja detektor menurut kelas bukti. | Dikoreksi (§4 butir 2). Putusan NO-GO untuk interaksi C3 tetap, atas dasar P08 dan plafon. |
| C1 menurut REV §0 | REV: "GO sebagai estimasi". | Dibaca sebagai: boleh dilaporkan sebagai replikasi non-baru. Bukan GO untuk kontribusi. |
| Representativitas EMSCAD | Signifikansi: EMSCAD tidak mewakili penipuan masa kini. | Diterima sebagai batas eksternal (§10). Batas ini tidak menggagalkan G2 untuk C2, karena C2 menyasar tafsir *benchmark* dan penjelasan *red-flag*, bukan ancaman masa kini. |

---

## 10. Keterbatasan keputusan

- **Cakupan pencarian.**
  - Garuda, SINTA dan Google Scholar tidak terjangkau. ScienceDirect mengembalikan 403 untuk badan jurnal Jobu. Wang dkk. POM hanya abstrak. Semantic Scholar terkena batas laju. Teks penuh IEEE/ACM, termasuk P01, P09 dan P18–P20, tidak dibaca. Lee & Cho dan artikel Sun belum terbaca, dan naskah Xiao tidak ditemukan (MPA §(c)–(d); panel *prior-art killer*).
  - Tidak menemukan karya terdahulu bukan bukti bahwa karya itu tidak ada.
  - Verifikasi hakim sendiri terbatas pada abstrak P01 dan PDF P06. Karya lain di ADD3 (antara lain P04, P05, P08, P10, P13) dipakai sesuai tingkat baca yang tercatat di sana dan tidak diverifikasi ulang.
- **Praspesifikasi yang tidak buta.** Rencana R2 tidak buta (R4 §5), dan kriteria G0 ditetapkan setelah hasil Fase 0 diketahui (§1). Semua temuan C1 pada EMSCAD-linear bersifat estimasi. Kurva PS §A2 dan potongan s < 0,3 dipilih post hoc (PS *Assumptions*).
- **Satu keluarga model.**
  - Semua angka empiris berasal dari TF-IDF + LinearSVC, regresi logistik, n-gram karakter, dan *lookup* 1-NN, tanpa GPU (ENV).
  - Perilaku encoder dan perilaku terhadap parafrase tidak diketahui (R2 §11, "What the data do NOT show").
  - SE klaster untuk komponen NEXT-NEAREST diskalakan, bukan dihitung (PS §B).
  - Label bukti dalam analisis daya C2/C3 disimulasikan (PS *Assumptions*).
- **Zaman dan representativitas EMSCAD.**
  - EMSCAD berisi iklan Workable 2012–2014 (Vidros dkk. 2017, sebagaimana dikutip di V1-01). Rilisnya tidak memuat tanggal, sehingga split temporal tidak mungkin (R2 §11).
  - Ada struktur angkatan menurut `job_id`: 335 dari 866 fraud berada di desil terakhir (R3 RP35).
  - Dataset hanya diverifikasi terhadap rilis Kaggle (DP).
  - Temuan apa pun berlaku untuk *benchmark* ini dan literaturnya, bukan untuk bentuk penipuan masa kini.
- **Hakim tunggal.** Keputusan ini dibuat oleh satu hakim di atas laporan panel. Kerangka dan kriteria disusun oleh orkestrator yang sama, dan karena itu tidak independen. G0b mensyaratkan peninjau independen.
