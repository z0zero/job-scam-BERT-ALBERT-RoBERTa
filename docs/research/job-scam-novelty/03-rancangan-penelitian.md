# Rancangan Penelitian — Audit Text-Decidability Deteksi Lowongan Palsu

[← Kembali ke laporan utama](README.md)

## Research Gap

Rancangan ini adalah proyek gabungan hasil keputusan juri, direvisi menurut telaah kritik. Judul kerja: **"Di mana sinyal fraud berada? Audit *text-decidability* deteksi penipuan lowongan kerja di bawah evaluasi terkendali-kebocoran"**.

**Konvensi.**
- *Sitasi.* DOI/URL dicantumkan pada penyebutan pertama, selanjutnya hanya (Penulis, Tahun).
- *Cakupan pencarian.* Seluruh pernyataan "tidak ditemukan" bersandar pada pencarian kata kunci di OpenAlex, arXiv, Crossref, ACL Anthology, Hugging Face, GitHub, dan web sampai 2026-12-16. Google Scholar, Scopus, IEEE Xplore, Garuda, SINTA, CNKI dan literatur berbahasa Mandarin lain, tesis ProQuest, serta basis data paten tidak ditelusuri (dua kueri web tentang paten deteksi lowongan palsu tidak memberi hasil; tanpa akses Google Patents ini tidak konklusif). Sumber yang dicoba tetapi gagal diakses: Semantic Scholar (HTTP 429), ScienceDirect dan SSRN (403), Springer (dialihkan ke halaman login), Europe PMC (503). Ketiadaan temuan karena itu adalah bukti lemah.
- *Asal angka.* Ada tiga kelas angka pendahuluan, dan semuanya dihitung ulang di Fase 0 sebelum masuk naskah:
  - *angka pilot*: skrip `p1_dups.py`, `p2_cross.py`, `p3_models.py` masih ada;
  - *angka penelaah*: probe penelaah yang skripnya masih ada;
  - angka dari dua set probe yang skripnya tertimpa menurut catatan juri (telaah validitas audit-protokol dan telaah validitas deteksi berbasis-rujukan). Angka ini selalu diberi tanda **(angka probe reviewer, belum direproduksi; harus dihitung ulang)**.
- *Simbol.* `N_c` = jumlah klaster near-duplicate fraud pada definisi primer (cosine TF-IDF kata ≥ 0,8). Nilai pendahuluannya sekitar 519, 393 di antaranya *singleton* (angka probe reviewer, belum direproduksi; harus dihitung ulang). Semua ukuran sampel di bawah dinyatakan dalam `N_c`.

1. **Belum ditemukan pengukuran tervalidasi manusia tentang berapa bagian fraud EMSCAD yang dapat dikenali dari teks lowongan.**
   - Label EMSCAD diberikan staf Workable berdasarkan aktivitas klien yang mencurigakan, data kontak/perusahaan palsu, dan keluhan kandidat, bukan berdasarkan isi teks. Penulisnya mengakui *label noise* yang tidak dikuantifikasi (Vidros et al., 2017; https://doi.org/10.3390/fi9010006).
   - Regex kasar para penelaah memberi batas bawah leksikal (angka penelaah): 68–79% dari 713 teks fraud unik tidak cocok dengan isyarat (*cue*) apa pun, dan 176 dari `N_c` klaster fraud (34%) memuat isyarat leksikal. Angka berbeda antar-penelaah (isyarat ketat cocok pada 9 sampai 59 dari 866 fraud) dan mengabaikan parafrasa.
   - Hasil LLM pada EMSCAD sudah ada. DetoxBench (Chakraborty et al., 2024; https://arxiv.org/abs/2409.06072) memuat tugas lowongan palsu pada salinan Kaggle (17.880 lowongan, 866 palsu) dengan delapan LLM. F1 "Fake Job" zero-shot 0,29–0,66 dan few-shot 0,22–0,67 pada test set yang diseimbangkan lewat *undersampling* (dibaca dari teks PDF pada telaah kritik). Menurut hitungan kritik, aturan "selalu positif" memberi F1 sekitar 0,67 pada set seimbang, sehingga LLM terbaik pun mendekati trivial. Hasil ini bukan pengukuran keterbacaan bukti dan tidak divalidasi manusia.
   - Zeng et al. (2026; https://doi.org/10.3390/info17111091) melaporkan detektor zero-shot Qwen2.5-7B mendeteksi 0,179 fraud EMSCAD sambil menandai 10,7% lowongan sah. Detektor itu dirancang untuk phishing/email scam dan hanya dikalibrasi pada iklan kerja; detektor terlatih-phishing di makalah yang sama hanya mencapai *average precision* 0,043–0,115 pada iklan kerja (tingkat dasar 0,048). Angka 0,179 karena itu bukti lemah tentang *text-decidability* fraud lowongan.
   - Anotasi rentang bukti (*evidence span*) sudah ada untuk pesan scam, termasuk 566 pesan scam kerja (Li, Huang, & Park, 2026, SCAMBENCH; https://doi.org/10.18653/2026.findings-emnlp.404), dan untuk phishing SMS/suara (Kim & Bak, 2026; https://doi.org/10.1145/3799682.3840763). Untuk lowongan di papan kerja padanannya tidak ditemukan, dengan satu kemungkinan kontra-contoh yang belum dibaca: ViReCAX (Nguyen et al., 2026; https://doi.org/10.1007/s00521-026-12153-5). Judulnya menyebut "detection with explanation", dan README-nya menyebut 12.054 lowongan Vietnam beranotasi manual dengan tugas verifikasi tingkat-aspek dan pembangkitan penjelasan. Abstrak dan teks penuhnya belum terbaca.
   - Pencarian tambahan pada telaah kritik (OpenAlex, arXiv, Crossref, web) tidak menemukan studi yang mengukur akurasi manusia pada lowongan asli versus palsu, melabel ulang EMSCAD, atau menganotasi rentang bukti pada lowongan papan kerja. Ini bukti lemah.
   - Risiko tumpang-tindih yang belum tertutup, keduanya baru dibaca abstraknya:
     - Jobu et al. (2026; https://doi.org/10.1016/j.array.2026.101191) melaporkan telaah manual atas semua *false negative*;
     - Naudé et al. (2023, terbit daring 2022; https://doi.org/10.1007/s00146-022-01469-0) membangun sistem untuk mengenali pencurian identitas, pencurian identitas korporat, dan pemasaran berjenjang di antara iklan kerja palsu pada dataset publik, dengan fitur "empirical rule set-based". Ini menyiratkan pemberian tipe pada iklan fraud berdasarkan isi. Cara label diberikan, dan ada tidaknya iklan yang tidak dapat diberi tipe, belum diketahui.

2. **Hubungan antara recall detektor, keberadaan bukti tekstual, dan keberadaan near-duplicate di data latih tidak ditemukan dilaporkan.**
   - Recall TF-IDF+LinearSVC 0,994 pada fraud uji yang punya near-duplicate (cosine ≥ 0,9) di train, tetapi 0,685 pada sisanya (angka pilot, 3 seed; dihitung ulang di Fase 0).
   - Hasil tesis sendiri: TF-IDF+LinearSVM (fraud-F1 0,897) setara atau di atas BERT (0,874), dan sebagian besar selisih tidak signifikan.
   - Dua angka terbit pada EMSCAD "terdeduplikasi" tidak dapat dipertemukan, sehingga tidak ada kesimpulan tentang efek deduplikasi yang dapat ditarik darinya:
     - BERT mencapai F1 0,67–0,77 pada subset *job scams* DIFrauD (Boumber et al., 2024; https://doi.org/10.63317/2e5tc2xp4j4f; https://aclanthology.org/2024.lrec-main.468/). Subset itu dideduplikasi dan sekaligus disaring Cleanlab, sehingga bukan rujukan deduplikasi murni, dan perbandingannya dengan EMSCAD mentah tidak terkendali.
     - Jobu et al. (2026) melaporkan fraud-F1 0,906 pada "corrected, deduplicated evaluation split" (abstrak saja; prosedur deduplikasi tidak diketahui).
   - Tidak ditemukan karya yang menghubungkan paritas linear–transformer dengan stratifikasi "bukti ada/tidak × near-duplicate ada/tidak". Ablasi tujuh konfigurasi Jobu et al. (2026) ("free-text content is the dominant fraud signal") dan pencarian arsitekturnya pada split terdeduplikasi belum dibaca dan mungkin sudah menjawab sebagian.
   - Analisis yang direncanakan bersifat observasional. Ia melaporkan asosiasi, bukan penjelasan kausal atas paritas tersebut.

3. **Efek kebocoran near-duplicate sudah terukur di ranah publik; yang mungkin masih terbuka sempit dan bersyarat pada isi Jobu et al. (2026).**
   - Zeng et al. (2026) adalah preseden *peer-reviewed* untuk partisi terkelompok saja. Mereka membentuk 4.573 komponen dari profil perusahaan ternormalisasi atau deskripsi identik dan menempatkan komponen utuh ke partisi. Mereka tidak membandingkan split acak dengan split terkelompok untuk detektor fraud lowongan, dan tidak mengukur tumpang-tindih near-duplicate.
   - Angka inflasi berasal dari tiga proyek non-*peer-reviewed*: Carpio Ángeles (2026; https://github.com/leocarpio16/fraudulent-job-postings-nlp) melaporkan *average precision* 0,87 → 0,72; veridyx (yugvyas, 2026; https://github.com/yugvyas/veridyx) melaporkan 46,8% fraud punya kembaran; arsip Xiao et al. (2026; https://doi.org/10.5281/zenodo.24492547) melaporkan SVM fraud-F1 93,1 vs 80,8.
   - Jobu et al. (2026), menurut abstraknya, memakai "corrected, deduplicated evaluation split", membandingkan SVM/TF-IDF, DistilBERT, RoBERTa, LightGBM, dan CatBoost, dan melaporkan "cross-dataset validation on the independently curated DIFrauD corpus". Dari abstrak tidak terbaca apakah deduplikasinya eksak atau near-duplicate, dan apakah selisih mentah-versus-dedup dilaporkan.
   - Ur Rahman (2026; https://doi.org/10.5281/zenodo.23854290, bukan *peer-reviewed*) menyatakan inflasi kebocoran belum diukur.
   - Duplikasi eksak hanya sebagian dari struktur kemiripan (angka pilot): 193 dari 866 fraud berada dalam kelompok duplikat eksak sesama fraud, sedangkan 472 punya tetangga fraud pada cosine ≥ 0,8.
   - Yang mungkin masih terbuka, bersyarat pada Jobu et al. (2026): *purge* near-duplicate (bukan hanya eksak) dengan kontrol ukuran data latih, rentang ambang kemiripan, dan recall per *bucket* kemiripan. Kehadiran encoder dan TF-IDF dalam satu *harness* tidak lagi diklaim sebagai celah.
   - Angka pilot (F1 0,883 → 0,704) melebih-lebihkan efeknya. Dengan test set tetap dan kontrol ukuran, penelaah memperoleh 0,099 ± 0,021 F1, rentang 0,076–0,136 untuk ambang 0,9–0,6, hanya untuk TF-IDF+LinearSVC (angka probe reviewer, belum direproduksi; harus dihitung ulang).
   - Gap ini bersifat konfirmatori.

4. **Tidak ditemukan *contrast set* lowongan kerja arah sah → disisipi konten scam yang *text-decidable*, lengkap dengan kontrol mirip-tapi-sah.**
   - Desain berpasangan sudah mapan di domain tetangga: Gardner et al. (2020; https://doi.org/10.18653/v1/2020.findings-emnlp.117); HateCheck (Röttger et al., 2021; https://doi.org/10.18653/v1/2021.acl-long.4); RFC-Bench (Jiang et al., 2026; https://doi.org/10.18653/v1/2026.acl-long.492); Bharat-Scam-X (Attanti & P, 2026; https://doi.org/10.5281/zenodo.22867073); SITO (Tuzhykov, 2026; https://arxiv.org/abs/2610.27178).
   - Satu proyek publik non-*peer-reviewed* menyerang klasifikator EMSCAD di sisi fraud (Sanjeevs239, n.d.; https://github.com/Sanjeevs239/fake-job-detection-ml; nama pribadi penulis dan tahun tidak terverifikasi). Menurut README yang dibaca penelaah: 173 lowongan fraud uji ditulis ulang oleh model AI (recall fraud TF-IDF + regresi logistik 85,55% → 60,69%), dan flag keberadaan metadata disetel ke 1 (recall LightGBM metadata-saja 84,97% → 30,06%). Split acak tanpa deduplikasi, satu seed, tanpa kontrol lowongan sah; angka swalapor dan tidak direproduksi. Proyek itu tidak memuat arah sah → scam.
   - Artefak terdekat adalah kartu Hugging Face tanpa makalah dan tanpa lisensi yang memuat varian "suspicious" berbasis aturan tak terdokumentasi (agnialf, 2026; https://huggingface.co/datasets/agnialf/Internship-Job-Scam-Dataset; kartu dibaca penelaah, sedangkan verifikasi sitasi hanya mengonfirmasi keberadaan dataset dan tanggal pembuatannya).
   - Menambahkan satu kalimat scam ke 200 lowongan sah membalik 0 dari 200 prediksi untuk kalimat biaya, aplikasi pesan, dan data bank/identitas, serta 1 dari 200 untuk kalimat uang-mudah dan untuk gabungan keempatnya (angka pilot; hanya TF-IDF, satu seed, empat kalimat). Perilaku transformer dan LLM belum diuji.

5. **Ancaman "klon lowongan asli" terdokumentasi hanya secara kualitatif dan tidak dapat diuji dengan data yang tersedia.**
   - FBI IC3 (2022; https://www.ic3.gov/PSA/2022/PSA220201) menyebut pelaku "replicate legitimate job postings, alter the contact information". FTC (de las Heras, 2023; https://consumer.ftc.gov/consumer-alerts/2023/05/scammers-are-hijacking-job-ads-heres-how-spot-fakes) menyebut iklan lama "diubah". Tidak ada prevalensi maupun ukuran suntingan.
   - Hanya 10 dari 866 fraud punya tetangga sah pada cosine ≥ 0,8, dan 3 pada ≥ 0,9 (angka pilot).
   - Pada 10 pasangan itu anggota fraud selalu berprofil kosong dan tanpa logo, dan sekitar 6 di antaranya tampak sebagai kandidat klon sungguhan (angka probe reviewer, belum direproduksi; harus dihitung ulang).
   - Suntingan yang didokumentasikan regulator (tukar kontak/tautan) tidak dapat diputuskan dari teks tanpa rujukan.
   - Preseden tugasnya ada di iklan sewa: 22.852 klon, mayoritas sah, 85 scam terkonfirmasi (Park et al., 2017, prosiding FC 2016; https://doi.org/10.1007/978-3-662-54970-4_1).
   - Jadi yang kosong bukan "detektor klon", melainkan pernyataan terukur tentang di mana label fraud diputuskan: di teks, metadata, atau rujukan eksternal.

6. **Untuk konteks Indonesia, tidak ditemukan set lowongan palsu terkurasi yang mengodekan dasar pembuktian kepalsuannya.** Garuda dan SINTA belum ditelusuri, sehingga pernyataan ini paling lemah di antara ketujuh gap.
   - Karya terdekat memakai 125 hoaks dari pemeriksa fakta versus 124 non-hoaks dari LinkedIn, sehingga label bercampur dengan sumber (Sikettang et al., 2026; https://doi.org/10.56211/sudo.v5i4.2071; abstrak saja).
   - Karya Indonesia lain yang terverifikasi keberadaannya, tidak satu pun mengodekan dasar kepalsuan sejauh yang terbaca:
     - Simatupang & Nursinta (2024; https://doi.org/10.37859/coscitech.v5i2.7719): Naive Bayes pada berita hoaks lowongan kerja (abstrak saja);
     - Fajar et al. (2022; https://doi.org/10.35316/jimi.v7i1.41-48): keaslian lowongan di media sosial (abstrak saja);
     - Nursyifa (2026; https://digilib.uinsgd.ac.id/141183/): skripsi OCR-IndoBERT untuk risiko perdagangan orang pada iklan lowongan media sosial (abstrak saja; penulis dan tahun dari teks hasil pencarian);
     - Beta et al. (2025; https://openalex.org/W7217347514): verifikasi lowongan daring (hanya terkonfirmasi lewat rekaman OpenAlex; abstrak saja);
     - CekLoker (ravenws, n.d.; https://github.com/ravenws/cekloker; README) dan Lokercek (Gerbang Patriot, 2026; https://gerbangpatriot.com/2026/11/23/ciptakan-lokercek-mahasiswa-ai-umy-raih-emas-lewat-inovasi-deteksi-lowongan-kerja-palsu/; berita, tanpa makalah).
   - Bahan mentahnya sudah publik (UMN Cybersecurity Laboratory, 2024, `umn-cyber/mafindo-2024`; https://huggingface.co/datasets/umn-cyber/mafindo-2024): 254 cek fakta lowongan sampai 27 September 2024.
   - Heuristik regex penelaah pada data itu (angka penelaah; belum divalidasi manusia): 81% bantahan bersandar pada klarifikasi atau kanal resmi; sekitar tiga perempat berupa peniruan pemberi kerja.
   - Hanya 106–142 butir yang tampak memuat teks verbatim, dan 15 dari 15 URL gambar yang dicuplik mati.

7. **Konsekuensi operasional dan upaya mitigasi di bawah evaluasi terkendali tidak ditemukan dilaporkan untuk lowongan kerja (gap sekunder).**
   - Ambang yang dikalibrasi pada validasi bocor meremehkan *miss rate* pada kampanye tak terlihat sekitar 1,6× (angka penelaah).
   - Pada model linear, deduplikasi satu-per-klaster, bobot seimbang per kampanye, dan penghapusan token templat tidak memperbaiki PR-AUC; augmentasi *payload* menurunkannya 3,9 poin (angka penelaah).
   - *Routing* tiga zona di EMSCAD sudah ada pada Jobu et al. (2026), sehingga kontribusi di sini terbatas pada satu paragraf deskriptif dan satu tabel hasil negatif.

## Novelty Statement

**Status klaim sebelum gerbang G0.** Dalam cakupan pencarian di atas, tidak ditemukan karya terbit yang (a) mengukur dengan validasi manusia berapa bagian fraud pada benchmark standar lowongan palsu (EMSCAD) yang dapat diidentifikasi dari teks lowongan, atau (b) menghubungkan recall detektor dengan bagian tersebut di bawah evaluasi terkendali-kebocoran. Dua karya terdekat, Jobu et al. (2026) dan Naudé et al. (2023), belum dibaca penuh. Frasa "sepengetahuan kami belum ada" baru boleh dipakai setelah G0 lolos.

**Daftar yang belum dibaca penuh dan dapat menggugurkan klaim:** Jobu et al. (2026); Naudé et al. (2023); ViReCAX (Nguyen et al., 2026); Wang et al. (2026; https://doi.org/10.1177/10591478261457242); Q. Sun et al. (2026; https://doi.org/10.1016/j.jcrimjus.2026.102692); manuskrip Xiao et al. (2026).

**Kontribusi yang diklaim:**

1. **Anotasi bukti *stand-off*** untuk `N_c` klaster near-duplicate fraud dan lowongan sah yang dipadankan. Anotasi mencatat ada/tidaknya serta tipe bukti scam tekstual, dikerjakan dua anotator eksternal secara buta, dengan agreement dilaporkan. Rilis dikunci ke `job_id`, disertai id klaster dan berkas split.
2. **Recall dan PR-AUC terstratifikasi** untuk TF-IDF+SVM, BERT/ALBERT/RoBERTa hasil fine-tuning, dan satu LLM. Stratanya: bukti ada/tidak × near-duplicate train ada/tidak. Test set tetap, data latih di-*purge*, dan ada kontrol berukuran sama. Efek kebocoran dilaporkan sebagai rentang lintas ambang kemiripan, bersama perubahan skor per butir antara kondisi FULL dan PURGED.
3. **Contrast set kecil tulisan manusia (Modul A)** yang menguji apakah detektor bereaksi terhadap konten scam *text-decidable* yang disisipkan, dan tetap diam pada penyebutan sah tentang biaya, identitas, data bank, dan kontak pesan.
4. **Bukti dari lowongan palsu Indonesia hasil cek fakta (Modul B)** tentang seberapa sering kepalsuan, sebagaimana ditetapkan pemeriksa fakta, bersandar pada sumber di luar teks.

**Sifat kebaruan.** Ini kebaruan pengukuran dan sumber daya, bukan metode. Setiap komponen metodologis adalah transfer domain dari karya yang disitasi: partisi terkelompok (Zeng et al., 2026), contrast set (Gardner et al., 2020; Röttger et al., 2021), supervisi rentang bukti (Kim & Bak, 2026), dan skema *red flag* (Li, Huang, & Park, 2026).

**Yang TIDAK diklaim:**

- Penemuan kebocoran EMSCAD, protokol split baru, metode, taksonomi, atau paradigma baru.
- Replikasi Zeng et al. (2026). Karya itu tidak mengukur inflasi split, sehingga tidak ada yang direplikasi darinya selain praktik partisi terkelompok.
- Batas atas atau plafon bagi deteksi berbasis teks. Pangsa klaster berbukti adalah penilaian anotator atas teks teranonimkan, bukan batas kinerja klasifikator.
- Penjelasan kausal atas paritas TF-IDF/BERT. Regresi dan stratifikasi bersifat observasional.
- Benchmark deteksi klon, deteksi kontrafaktual, atau estimasi prevalensi kloning.
- Ketahanan terhadap scam masa kini atau scam tulisan LLM.
- Dataset lowongan palsu Indonesia pertama, atau keterwakilan penipuan kerja Indonesia.
- Jaminan statistik apa pun. Tidak ada kata "guarantee", dan tidak ada klaim bersyarat per subkelompok.
- Bahwa skor *group-disjoint* adalah "skor yang benar". Skor itu dibingkai sebagai generalisasi ke kampanye yang belum terlihat.
- Bahwa efek kebocoran sebesar 0,18 F1. Untuk TF-IDF+LinearSVC, besaran bersih kontrol ukuran sekitar 0,08–0,14 F1 (angka probe reviewer, belum direproduksi; harus dihitung ulang). Untuk transformer dan LLM belum ada hasil.
- Bahwa "bukti tekstual" sama dengan alasan platform menandai iklan. Ia adalah penilaian anotator.
- Bahwa LLM adalah rujukan "bebas kebocoran". EMSCAD sudah lama publik, sehingga kontaminasi pra-latih mungkin terjadi dan tidak terukur.
- Kata "pertama" untuk kondisi apa pun yang ternyata sudah dilaporkan karya dalam daftar belum-dibaca di atas.

## Research Questions

- **RQ1 (tulang punggung; konfirmatori).** Dengan test set tetap, berapa penurunan kinerja TF-IDF dan encoder hasil fine-tuning ketika tetangga near-duplicate dari data uji dibuang dari data latih, bersih dari efek berkurangnya data latih? Berapa bagian penurunan itu yang sudah muncul pada deduplikasi eksak saja? Bagaimana besaran itu berubah menurut ambang kemiripan dan representasi, dan apakah urutan TF-IDF versus encoder berubah?
  - *Posisi terhadap karya terdahulu.* Zeng et al. (2026) mempartisi menurut komponen perusahaan/deskripsi tetapi tidak mengukur inflasi split. Angka inflasi berasal dari tiga proyek non-*peer-reviewed*. Jobu et al. (2026) melaporkan split terdeduplikasi (abstrak saja). RQ1 mengonfirmasi pengukuran publik itu dan menambahkan *purge* near-duplicate dengan kontrol ukuran, rentang ambang, dan recall per *bucket*, bersyarat pada isi Jobu et al.
- **RQ2 (inti).** Berapa proporsi kampanye fraud EMSCAD (klaster near-duplicate) yang teks rilisnya memuat bukti scam tekstual positif menurut dua anotator eksternal buta? Seberapa andal penilaian itu, dan apa tipe buktinya?
- **RQ3 (inti).** Bagaimana recall TF-IDF, encoder, dan LLM berasosiasi dengan silang "bukti tekstual ada/tidak" × "near-duplicate di train ada/tidak"? Berapa pangsa klaster berbukti, dan seberapa jauh recall model pada kampanye yang belum terlihat berada di bawah atau di atas pangsa itu?
- **RQ4 (Modul A).** Apakah skor dan keputusan detektor berubah ketika konten scam *text-decidable* (klausul pembayaran/deposit, permintaan identitas/data bank, perpindahan ke aplikasi pesan) disisipkan ke lowongan sah? Apakah detektor tetap diam pada kontrol mirip-tapi-sah?
- **RQ5 (Modul B).** Pada lowongan palsu Indonesia yang telah dicek fakta, seberapa sering pemeriksa fakta menetapkan kepalsuan lewat sumber di luar teks, dan seberapa sering teksnya sendiri memuat bukti scam positif?
- **RQ6 (sekunder, eksploratif, terprespesifikasi).** (a) Bagaimana recall pada kampanye tak terlihat berubah menurut jumlah klaster fraud berbeda di data latih? (b) Apakah remedi standar memperbaiki metrik bebas-ambang? (c) Seberapa jauh ambang yang dikalibrasi pada validasi bocor meremehkan *miss rate* pada kampanye tak terlihat?

## Hipotesis

Penomoran mengikuti RQ. H2–H5 di sini setara dengan H1–H4 pada keputusan juri. Seluruh ambang keputusan adalah pilihan desain yang ditetapkan sebelum data dilihat, dan kedua arah hasil layak dilaporkan.

**Keluarga uji konfirmatori.** Sepuluh uji, dikoreksi Holm sebagai satu keluarga: H1a (2 model: TF-IDF+LinearSVC, BERT), H2 (1), H3a (2 model: TF-IDF, BERT), H4a (3 model: TF-IDF, BERT, RoBERTa), H4b (1), H5 (1). Selebihnya eksploratif.

- **H1a (efek kebocoran bersih).** `Δ_leak(0,8) > 0` pada PR-AUC kelas fraud, untuk TF-IDF+LinearSVC dan BERT. Hanya dua model ini yang punya kondisi CONTROL; untuk RoBERTa, ALBERT, dan DistilBERT hanya `Δ_total` yang dilaporkan, secara deskriptif.
  - *Terdukung per model:* IK 95% *cluster bootstrap* berpasangan atas `Δ_leak` tidak memuat 0.
  - *Terbantah per model:* IK memuat 0 dan batas atasnya < 0,03.
  - Untuk TF-IDF diharapkan mereplikasi kisaran penelaah: 0,079 ± 0,020 PR-AUC dan 0,08–0,14 F1 (angka probe reviewer, belum direproduksi; harus dihitung ulang). Untuk encoder arahnya belum diketahui.
- **H1b (paritas; deskriptif).** Selisih TF-IDF − BERT berubah antara kondisi FULL dan PURGED.
  - *Keputusan:* IK *difference-in-differences* tidak memuat 0.
  - Diperkirakan *underpowered*. Efek terkecil yang terdeteksi (MDE) dilaporkan, dan hasil "tidak terdeteksi" tidak ditafsirkan sebagai "tidak ada".
- **H2 (mayoritas tanpa bukti tekstual).** Proporsi klaster fraud tanpa bukti tekstual positif, `π₀`, melebihi 0,5. Hipotesis ini menyangkut teks rilis yang teranonimkan (URL, email, dan telepon di-*hash*), bukan iklan aslinya.
  - *Prasyarat:* κ Cohen untuk keputusan biner "bukti positif ada" ≥ 0,60 pada anotasi pra-adjudikasi. Bila tidak tercapai, H2 tidak diuji dan *fallback* dijalankan (lihat Roadmap).
  - *Terdukung:* batas bawah IK 95% > 0,50 pada definisi ketat (klaster "berbukti" hanya bila kedua anotator setuju) dan pada definisi longgar (salah satu anotator). Kedua definisi dihitung dari label pra-adjudikasi, sehingga tidak bergantung pada adjudikator.
  - *Terbantah:* batas atas < 0,50 pada kedua definisi.
  - *Lainnya:* inkonklusif. Yang dilaporkan adalah rentang antara dua definisi.
  - Pada n = `N_c`, setengah-lebar IK sekitar ±0,043 pada p = 0,5; nilai ini berubah bila `N_c` hasil hitung ulang berbeda.
- **H3a (recall terkonsentrasi pada fraud berbukti).** Pada fraud uji tanpa near-duplicate di train, `recall(TE=1) − recall(TE=0) ≥ 0,10`, dengan recall diukur pada FPR tetap 1%.
  - *Terdukung per model:* batas bawah IK 95% *cluster bootstrap* > 0 dan estimasi titik ≥ 0,10.
  - *Terbantah per model:* batas atas IK < 0,10.
  - *Pemeriksa wajib:* kontras yang sama dihitung dari prediksi model PURGED pada semua klaster fraud (tanpa seleksi pada `ℓ`), dan untuk encoder juga pada subset "rentang TE berada dalam 256 token pertama". Bila arah berbeda antara versi FULL-`ℓ=0` dan versi PURGED, hasil dinyatakan tidak stabil.
- **H3b (sisa recall berasosiasi dengan kosakata templat dan ketiadaan konteks perusahaan; eksploratif, observasional).** Pada fraud `TE=0` tanpa near-duplicate, koefisien "profil kosong dan tanpa logo" positif dalam regresi logistik deteksi dengan galat baku *cluster-robust*.
  - *Indikator tambahan:* penghapusan token templat top-K membalik lebih banyak deteksi daripada kontrol penghapusan acak berpanjang sama.
  - *Keputusan:* IK koefisien tidak memuat 0. Hasil dilaporkan apa adanya dan dibaca sebagai asosiasi.
- **H4a (detektor terlatih EMSCAD tidak merespons sisipan).** *Flip rate* bersih, yaitu *flip* pada sisipan scam (+) dikurangi *flip* pada kalimat netral tulisan penulis yang sama (h), rendah untuk TF-IDF, BERT, dan RoBERTa.
  - *Terdukung per model:* batas atas IK 95% < 0,20.
  - *Terbantah per model:* batas bawah > 0,50.
  - *Pendamping bebas-ambang (wajib dilaporkan):* pergeseran skor rata-rata dan AUC (+) versus (c). Bila pendamping ini bertentangan dengan *flip rate*, hasil dinyatakan bergantung-ambang (K2).
  - Hasil pilot (0–1 dari 200) hanya berlaku untuk TF-IDF.
- **H4b (LLM merespons tetapi menandai berlebihan).** LLM mendeteksi ≥ 0,80 sisipan scam, tetapi *false-flip rate* pada kontrol mirip-tapi-sah > 0,05.
  - *Terdukung:* batas bawah IK *false-flip* > 0,05.
  - *Terbantah:* deteksi ≥ 0,90 dan batas atas *false-flip* < 0,05. Ini kondisi gerbang G2: Modul A lalu menyusut menjadi satu subbagian.
- **H5 (kepalsuan ditetapkan di luar teks pada lowongan palsu Indonesia).** Proporsi butir yang kepalsuannya, sebagaimana ditetapkan pemeriksa fakta, bersandar pada bantahan pemberi kerja atau pemeriksaan kanal resmi, dan teksnya tanpa bukti scam positif, melebihi 0,5.
  - *Terdukung:* batas bawah IK 95% > 0,50.
  - *Terbantah:* batas atas < 0,50.
  - Setengah-lebar IK kira-kira 6 poin pada n = 254 dan 9,5 poin pada n = 106. Bila G3 gagal, H5 dilaporkan sebagai studi kasus kualitatif tanpa uji.

## Proposed Methodology

### 1. Kendala desain dari telaah adversarial dan telaah kritik

| # | Kritik yang bertahan | Konsekuensi desain |
|---|---|---|
| K1 | Efek kebocoran pilot bercampur efek ukuran train dan komposisi test | Test set tetap, train di-*purge*, kontrol berukuran sama; hasil sebagai rentang ambang 0,6–0,9 dan ≥ 2 representasi |
| K2 | F1 pada ambang tetap adalah artefak: penghapusan token "memperbaiki" F1 tetapi menurunkan PR-AUC; cakupan *fit* TF-IDF menggeser F1 dari 0,765 ke 0,707 dengan PR-AUC tetap (angka penelaah) | Metrik primer bebas-ambang atau pada FPR tetap; TF-IDF selalu di-*fit* pada train saja |
| K3 | Tingkat *company-disjoint* tidak layak: 587 dari 866 fraud tanpa profil (angka pilot); 279 sisanya berbagi 49 profil (angka probe reviewer, belum direproduksi; harus dihitung ulang) | Dibuang untuk kelas fraud; identitas string profil dilaporkan sebagai proksi label |
| K4 | Kisi encoder terlalu berat untuk T4 | Encoder hanya pada kondisi ujung; lihat anggaran di bagian 8 |
| K5 | Isyarat *red flag* 2020-an hampir tidak ada di EMSCAD dan sering berpolaritas terbalik: 35 dari 40 penyebutan "fee" pada fraud adalah penegasan "tanpa biaya" (angka penelaah) | Taksonomi *bottom-up*; label eksplisit "tanpa bukti tekstual"; tanpa penalti konsistensi |
| K6 | Saran LLM membiaskan anotator (Schroeder et al., 2025; https://doi.org/10.18653/v1/2025.findings-acl.1323) | Anotasi manusia buta tanpa saran LLM; LLM hanya pembanding pasca-anotasi |
| K7 | Penyisipan tidak terbedakan dari pengenceran (*dilution*): teks sah acak berpanjang sama membalik deteksi kira-kira sama banyak (angka penelaah). Preseden arah-cermin: uji *good-word append* dan *benign padding* Zeng et al. (2026), yang menurunkan recall TF-IDF pada email scam universitas dari 0,828 ke 0,123; uji itu tidak diterapkan pada iklan kerja | Setiap intervensi punya kontrol netral berpanjang sama dari klaster *held-out*; panjang masukan encoder dijaga konstan |
| K8 | Tukar kontak/tautan tidak *text-decidable*; kontak EMSCAD di-*hash* | Modul A hanya suntingan *text-decidable*; tanpa kata "clone"; ancaman klon dibawa Modul B dan studi kasus |
| K9 | Label Modul A ditetapkan oleh aturan; LLM generator+juri+detektor bersifat sirkuler | Suntingan ditulis tangan; keluarga suntingan di-*hold out*; *baseline* aturan kata kunci dan LLM wajib; *headline*-nya *false-flip* pada kontrol |
| K10 | Daya statistik tipis: `N_c` klaster fraud; sekitar 78–110 klaster fraud per test set (angka probe reviewer, belum direproduksi; harus dihitung ulang) | *Cross-fitting* agar semua klaster punya prediksi *out-of-fold*; bootstrap tingkat klaster; tanpa klaim irisan Contract (44 fraud) |
| K11 | Modul B: hasil kecil, label di luar teks, dekomposisi *gap* tak teridentifikasi | Hanya set uji/anotasi; temuan = "di mana sinyal berada"; tanpa dekomposisi transfer |
| K12 | Skrip dua set *probe* penelaah tertimpa di folder *scratch* (audit-protokol: keluaran `a1.json`, `a2.json` masih ada; berbasis-rujukan: skrip dan keluaran hilang) | Semua angka pendahuluan dihitung ulang di Fase 0; angka dari dua set itu ditandai sampai direproduksi; yang gagal direproduksi tidak dipakai |
| K13 | Peneliti telah melihat label dan keluaran regex serta mengetahui H2 (telaah kritik) | Dua anotator eksternal; peneliti hanya adjudikator; *open coding* buta-label |
| K14 | Jobu et al. (2026) sudah melaporkan split terdeduplikasi (telaah kritik) | Kondisi deduplikasi eksak ditambahkan di antara FULL dan PURGED |
| K15 | "Batas atas/plafon" dan "dijelaskan" melampaui bukti (telaah kritik) | Istilah diganti "pangsa klaster berbukti" dan "berasosiasi"; tanpa klaim kausal |

### 2. Data dan provenans

- **EMSCAD.** Cermin Hugging Face dari rilis Kaggle: 17.880 × 18, 866 fraud, sha256 `59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60`. Salinan pilot berada di folder kerja sementara sesi riset dan tidak disimpan di repositori (dataset diabaikan oleh `.gitignore`), jadi unduhan ulang dengan verifikasi checksum menjadi langkah pertama.
- **Lisensi EMSCAD.** Berkas ini cermin pihak ketiga. Tag CC0 adalah deklarasi pengunggah, dan ketentuan asli University of the Aegean belum terkonfirmasi. Karena itu rilis berupa anotasi *stand-off* (job_id, id klaster, label), tanpa menyalin teks.
- **Teks.** `title + company_profile + description + requirements + benefits`, huruf kecil, spasi dirapatkan (sama dengan pilot). Varian tanpa `company_profile`, *description-only*, dan urutan *description*-dahulu dipakai untuk uji kepekaan, karena urutan field menentukan apa yang masuk jendela 256 token.
- **Mafindo (Modul B).** `mafindo_raw.csv` dari `umn-cyber/mafindo-2024` (UMN Cybersecurity Laboratory, 2024): 22.712 cek fakta, 2013-02-06 s.d. 2024-09-27. Tag MIT milik pengunggah, sehingga izin pakai-ulang harus dikonfirmasi (G3).

### 3. Struktur kemiripan dan proksi kampanye (definisi formal)

- Korpus: `D = {(xᵢ, mᵢ, yᵢ)}`, dengan `xᵢ` teks, `mᵢ` metadata, `yᵢ ∈ {0,1}`.
- Kemiripan `s_r(i,j)` = cosine pada representasi `r`:
  - TF-IDF kata 1–2-gram (`min_df=2`, *sublinear tf*) sebagai representasi primer;
  - TF-IDF karakter 5-gram;
  - *sentence embedding* kecil (keluarga MiniLM, seperti dipakai Carpio Ángeles, 2026, dan Zeng et al., 2026) untuk menangkap parafrasa.
- Graf `G_{r,θ}` menghubungkan `i` dan `j` bila `s_r(i,j) ≥ θ`. `𝒞_{r,θ}` adalah himpunan komponen terhubungnya, dan `c(i)` komponen yang memuat `i`.
- Definisi primer: `r` = kata, `θ = 0,8`, yang menghasilkan `N_c` komponen fraud.
- Komponen *single-linkage* dapat merantai; komponen terbesar 417 baris (angka pilot). Karena itu dilaporkan juga dua varian: (i) ambang 0,9, dan (ii) pengelompokan berdiameter terbatas (*complete-linkage* pada 0,8). Definisi komponen-perusahaan Zeng et al. (2026) dipakai sebagai pembanding.
- Komponen berlabel campuran ditandai dan dilaporkan sebagai indikasi *label noise*: 7 pada definisi primer (angka pilot), 7–13 bergantung ambang (angka probe reviewer, belum direproduksi; harus dihitung ulang). Komponen ini tidak dibuang dari analisis primer, dan ada analisis kepekaan tanpa komponen tersebut.
- **Duplikat eksak.** Dua lowongan duplikat eksak bila teks ternormalisasinya identik. Menurut pilot, 2.755 baris berada dalam 747 kelompok duplikat eksak, tanpa kelompok berlabel campuran.
- **Penamaan.** Komponen disebut "proksi kampanye leksikal". Ia bukan label pelaku.

### 4. Tulang punggung terkendali-kebocoran (RQ1)

Untuk satu partisi dengan test set tetap `T`, validasi `V`, dan train `R`:

- **Indikator bocor per butir uji:** `ℓ_θ(i) = 1[ max_{j∈R} s_r(i,j) ≥ θ ]`.
- **Himpunan purge:** `P_θ(T) = ⋃{ C ∈ 𝒞_{r,θ} : C ∩ T ≠ ∅ }`. **Himpunan duplikat eksak:** `E(T)` = baris di `R ∪ V` yang teks ternormalisasinya identik dengan suatu baris di `T`.
- **Kondisi FULL:** latih pada `R`, validasi `V`. Ini protokol acak standar.
- **Kondisi DEDUP-EKSAK:** latih pada `R∖E(T)`, validasi `V∖E(T)`. Kondisi ini menyelaraskan dengan "corrected, deduplicated split" Jobu et al. (2026), yang prosedurnya baru diketahui setelah G0. Jumlah baris yang dibuang dilaporkan; bila melebihi 2% dari `R`, kontrol berukuran sama ditarik seperti pada CONTROL.
- **Kondisi PURGED:** latih pada `R∖P_θ(T)`, validasi `V∖P_θ(T)`. Validasi dibuat lepas-komponen dari train agar ambang tidak dikalibrasi pada data bocor.
- **Kondisi CONTROL:** latih pada `R∖U`. `U` ditarik acak dari `R`, dan per kelas jumlahnya sama dengan `|R ∩ P_θ(T)|`. Penarikan diulang 5× untuk model linear dan 1× untuk BERT.
- **Estimand:** untuk metrik `M` pada `T` yang sama,
  - `Δ_total = M(FULL) − M(PURGED)`;
  - `Δ_exact = M(FULL) − M(DEDUP-EKSAK)`;
  - `Δ_size = M(FULL) − M(CONTROL)`;
  - `Δ_leak(θ) = M(CONTROL) − M(PURGED)`.
- **Pelaporan:**
  - `Δ_leak` untuk `θ ∈ {0,6; 0,7; 0,8; 0,9}` dan ≥ 2 representasi;
  - recall per *bucket* kemiripan train terdekat: `[0; 0,6)`, `[0,6; 0,8)`, `[0,8; 0,9)`, `[0,9; 1]`;
  - versi metrik terdeduplikasi-klaster (tiap klaster uji berbobot sama);
  - identitas string `company_profile` sebagai proksi label (K3).
- **Jangkar replikasi Jobu (model linear saja).** Deduplikasi eksak atas seluruh korpus sebelum split acak. Test set-nya berubah, sehingga hasilnya dilaporkan terpisah dan tidak masuk estimand di atas. Fraud-F1 0,906 Jobu et al. dikutip sebagai titik rujukan, bukan pembanding terkendali.
- **Pembingkaian.** Skor PURGED menjawab "generalisasi ke kampanye yang belum terlihat". Skor acak sebagian mengukur kondisi penerapan yang sah bila pelaku memang mengunggah ulang (Vidros et al., 2017). EMSCAD tidak dapat memutuskan mana yang benar, karena tidak punya sumbu waktu yang dapat dipakai: 335 dari 866 fraud berada di desil terakhir `job_id` (angka probe reviewer, belum direproduksi; harus dihitung ulang). Søgaard et al. (2021; https://doi.org/10.18653/v1/2021.eacl-main.156) juga menunjukkan bahwa *re-split* satu korpus tidak andal mengapit galat pada sampel baru.

### 5. Anotasi bukti tingkat kampanye (RQ2)

**Unit dan sampel.**
- Satu representatif per klaster fraud, yaitu medoid: anggota dengan rata-rata kemiripan intra-klaster tertinggi. Jumlahnya `N_c`.
- Untuk tiap representatif, satu lowongan sah padanan. Padanan dicocokkan pada `employment_type`, kelompok panjang teks, dan kosong/tidaknya `company_profile`, serta diambil dari klaster sah yang berbeda-beda. Tujuannya agar anotator tidak belajar "profil kosong = fraud".
- Sekitar 150 *hard negative* sah yang menyebut biaya, identitas, data bank, atau aplikasi pesan, dijaring dengan leksikon.
- Total `2·N_c + 150` lowongan, dianotasi ganda (sekitar 1.190 pada nilai pendahuluan `N_c`, yang masih harus dihitung ulang).
- **Prevalensi diperkaya.** Sekitar 44% sampel beranotasi adalah fraud (pada nilai pendahuluan `N_c`), padahal prevalensi alaminya 4,8%. Hal ini dinyatakan di naskah; rasio kelas tidak diberitahukan kepada anotator.
- Untuk 50 klaster multi-anggota yang dicuplik acak, anggota kedua ikut dianotasi untuk menguji apakah label bukti merambat dalam klaster.

**Tampilan butir.**
- Urutan acak. Label, flag metadata (logo, pertanyaan, telecommuting), dan rasio kelas disembunyikan.
- Field teks ditampilkan utuh; field kosong ditampilkan sebagai `[kosong]`.
- Token hash (`#URL_…#`, `#EMAIL_…#`, `#PHONE_…#`) dipertahankan. Anotator menilai teks rilis teranonimkan, bukan iklan asli.

**Keputusan per butir.**
1. **Bukti tekstual positif (TE):** ada/tidak. Bila ada, rentang teks ditandai dan diberi tipe.
2. **Bukti karena ketiadaan:** centang terpisah, misalnya konteks perusahaan hilang atau tugas sangat kabur. Ini tidak dihitung sebagai TE, karena ketiadaan tidak dapat ditunjuk sebagai rentang.
3. **Penilaian keseluruhan:** fraud / sah / tidak dapat diputuskan, dengan keyakinan 1–3.

**Definisi kerja.** Sebuah butir `TE=1` bila memuat sekurangnya satu rentang yang, dibaca tanpa label, secara wajar menunjukkan niat menipu atau permintaan yang tidak lazim bagi rekrutmen sah. Ini penilaian anotator, bukan alasan Workable menandai iklan.

**Flag jendela 256 token.** Untuk tiap butir `TE=1` dan tiap tokenizer encoder, dicatat apakah sekurangnya satu rentang TE berada dalam 256 token pertama masukan model. Tanpa flag ini encoder dinilai atas bukti yang tidak pernah dilihatnya.

**Taksonomi.**
- Dibangun *bottom-up* lewat *open coding* pada pilot G1 (100 lowongan). *Open coding* dikerjakan kedua anotator eksternal tanpa melihat label. Peneliti menyusun *codebook* dari kode mereka, dan label butir pilot tetap tertutup sampai *codebook* v1 dibekukan.
- Kategori awal dari telaah (dapat berubah): tawaran uang-mudah; templat kerja-dari-rumah/entri data; pengalihan lamar ke luar platform; kontak email pribadi; penegasan "tanpa biaya"; pengumpulan identitas; tidak ada.
- Tabel padanan ke sembilan *red flag* SCAMBENCH (Li, Huang, & Park, 2026) disediakan untuk keterbandingan. Skema itu tidak diimpor sebagai taksonomi.

**Kualitas.**
- Dua anotator eksternal independen, direkrut dan dilatih dengan *codebook*. Peneliti tidak menganotasi dan hanya menjadi adjudikator, karena telah melihat label dan keluaran regex serta mengetahui H2.
- Agreement dihitung sebelum adjudikasi:
  - κ Cohen untuk TE biner;
  - Gwet AC1 dan PABAK sebagai koefisien tahan-prevalensi;
  - *specific agreement* positif dan negatif;
  - α Krippendorff untuk tipe;
  - F1 rentang tingkat-token: token bernilai 1 bila berada dalam rentang mana pun; F1 dihitung antar-anotator per butir, lalu dirata-ratakan pada butir yang ditandai `TE=1` oleh sekurangnya satu anotator. Varian longgar: dua rentang dihitung cocok bila tumpang-tindih ≥ 1 token.
- Adjudikasi oleh peneliti pada antarmuka yang tetap menyembunyikan label. Label ketat (keduanya setuju) dan longgar (salah satu) disimpan dari anotasi pra-adjudikasi; label adjudikasi disimpan terpisah.
- LLM menandai bukti pada butir yang sama setelah anotasi manusia selesai. Hasilnya dilaporkan sebagai model, bukan *gold*. Sebagai acuan, SCAMBENCH melaporkan agreement manusia–LLM 0,64–0,79 untuk scam kerja.

**Etika anotator.** Persetujuan tertulis (*informed consent*), pembayaran yang disepakati di muka, dan persetujuan etik atau surat pembebasan dari institusi diperoleh sebelum G1.

**Biaya.** Biaya utama adalah waktu dua anotator eksternal dan adjudikasi, beberapa orang-minggu. Laju per butir diukur di G1 dan tidak diasumsikan di sini.

### 6. Analisis terstratifikasi dan pangsa klaster berbukti (RQ3)

- **Cross-fitting.** K = 5 lipatan acak terstratifikasi tingkat baris. Tiap lowongan menjadi data uji tepat satu kali, sehingga punya:
  - prediksi *out-of-fold* dari model FULL, beserta indikator `ℓ_θ`;
  - prediksi dari model PURGED, yang tanpa tetangga di train.
- **Ukuran primer memorisasi: perubahan skor per butir.** Untuk tiap butir uji `i` dan kondisi `c`, `u_c(i)` = proporsi lowongan sah pada lipatan uji yang sama yang skornya di bawah skor `i`. Skor berbasis peringkat ini sebanding antar-kondisi dan antar-model. Perubahan per butir: `δ(i) = u_FULL(i) − u_PURGED(i)`. Rata-rata `δ` dilaporkan per sel `TE × ℓ` dan per *bucket* kemiripan, dengan IK bootstrap klaster. Untuk model yang punya CONTROL, `u_CONTROL(i) − u_PURGED(i)` dilaporkan sebagai pemeriksa efek ukuran.
- **Tabel utama.** Recall per sel `TE ∈ {0,1}` × `ℓ ∈ {0,1}`, per model, pada tingkat klaster, diukur pada FPR tetap 1% dan 5%. Ambang diambil dari kuantil skor lowongan sah pada validasi kondisi masing-masing; FPR terealisasi pada data uji dilaporkan. Recall pada ambang tervalidasi bersifat sekunder.
- **Tiga besaran yang dilaporkan terpisah dan tidak dicampur:**
  - *pangsa klaster berbukti* = proporsi klaster fraud `TE=1`. Ini penilaian anotator atas teks teranonimkan, bukan batas kinerja klasifikator; model dapat melampauinya lewat kosakata templat;
  - *recall empiris terbaik pada `TE=0`, `ℓ=0`* = seberapa jauh model mendeteksi fraud tanpa bukti positif;
  - *diskriminasi manusia buta* dari keputusan ke-3: AUC dan d′ atas skala ordinal tujuh titik yang dibentuk dari penilaian dan keyakinan 1–3 (sah-3 … tidak dapat diputuskan … fraud-3). Akurasi pada prevalensi buatan tidak dipakai. Karena kosong/tidaknya profil dipadankan, angka ini batas bawah kemampuan manusia pada data alami.
- **Pengendalian *collider* pada `TE × ℓ`.** Di bawah FULL, butir `ℓ=0` sebagian besar *singleton*, sehingga kontras antar-sel mencampur memorisasi dengan ukuran dan tipe kampanye. Mitigasi: `δ(i)` membandingkan butir yang sama pada dua kondisi; tabel diulang dengan prediksi PURGED untuk semua klaster; dan hasil distratifikasi menurut ukuran klaster (*singleton* vs multi-anggota).
- **Asosiasi H3b (observasional).**
  - Regresi logistik deteksi pada `TE`, `ℓ`, ukuran klaster, dan profil-kosong-dan-tanpa-logo, dengan galat baku *cluster-robust*.
  - Penghapusan token top-K (dipilih dari train saja) versus kontrol penghapusan acak berpanjang sama.
  - *Toggle* profil/logo hanya pada model teks+metadata, dengan uji kepekaan terhadap penskalaan fitur. Ini dilaporkan sebagai intervensi isyarat, bukan suntingan *label-preserving*.

### 7. Modul A: contrast set sisipan konten scam *text-decidable* (RQ4)

**Benih.**
- Sekitar 150 lowongan sah EMSCAD, satu per klaster.
- Tiap benih dinilai oleh model lipatan yang tidak melatih klasternya.
- Nama perusahaan disamarkan.

**Keluarga suntingan (hanya yang *text-decidable*).**
- F1: klausul pembayaran/deposit oleh pelamar.
- F2: permintaan identitas/data bank sebelum penawaran.
- F3: instruksi pindah ke aplikasi pesan pribadi.

**Varian per benih × keluarga.**
- (+) sisipan scam;
- (c) kontrol mirip-tapi-sah, misalnya "kami tidak pernah memungut biaya", verifikasi identitas setelah penawaran resmi, rekening untuk penggajian, kanal komunikasi tim;
- (h) kontrol netral tulisan tangan oleh penulis yang sama, berpanjang sama dan tanpa isi terkait scam. Tanpa (h), (+) berbeda dari (n) dalam gaya kepenulisan dan isi sekaligus;
- (n) kontrol netral berpanjang sama, diambil dari lowongan sah klaster *held-out* (kontrol pengenceran, K7).

**Ukuran dan penulisan.**
- Sasaran 300–500 pasangan (+, c); misalnya 150 benih × 3 keluarga = 450.
- Semua kalimat (+), (c), dan (h) ditulis tangan oleh dua penulis, beberapa redaksi per keluarga dan polaritas.
- Redaksi dibagi menjadi *dev* dan *held-out*. Satu keluarga utuh di-*hold out* dari *baseline* augmentasi.
- Posisi sisipan divariasikan: awal, tengah, akhir deskripsi. Untuk encoder, sisipan dijamin berada dalam jendela 256 token dan jumlah token total dijaga sama antar-varian.

**Validasi.**
- Dua penilai yang tidak menulis suntingan menilai tiap varian secara buta: indikator scam / sah / tidak jelas.
- Hanya butir yang disepakati masuk set utama; agreement dilaporkan.
- Catatan konstruk: label ditetapkan oleh aturan. Validasi mengukur apakah suntingan tampak seperti scam, bukan apakah ia fraud.

**Ukuran hasil.** *Flip rate* bergantung pada ambang (K2), sehingga selalu didampingi dua ukuran bebas-ambang: pergeseran skor rata-rata tiap varian terhadap benih, dan AUC pemisahan (+) versus (c).

**Pembingkaian.** Ini uji perilaku dan transfer domain dari contrast set (Gardner et al., 2020; Röttger et al., 2021; Jiang et al., 2026; Attanti & P, 2026; Tuzhykov, 2026). Uji *append* Zeng et al. (2026) adalah preseden arah sebaliknya (scam ditambahi teks tampak-sah). Modul ini bukan estimasi kinerja lapangan atau prevalensi. *Headline*-nya adalah *false-flip rate* pada kontrol (c).

### 8. Model dan objektif pelatihan

**Model utama.**
- **TF-IDF + LinearSVC.** Kata 1–2-gram, di-*fit* pada train saja, `class_weight=balanced`, `C=1`; skor dari fungsi keputusan. TF-IDF + regresi logistik sebagai pemeriksa.
- **BERT / ALBERT / RoBERTa.** Resep repositori tidak diubah: *weighted cross-entropy* `L = −Σᵢ w_{yᵢ} log p_φ(yᵢ | xᵢ)` dengan bobot kelas mengikuti repositori, `max_len` 256, *threshold tuning* pada validasi. Pekerjaan baru hanya mengganti berkas split.
- **LLM.**
  - Satu model: API komersial kecil dan/atau model *open-weight* 7–8B terkuantisasi di T4.
  - Prompt khusus lowongan kerja, bukan prompt email scam seperti pada Zeng et al. (2026). Dua varian: zero-shot dan few-shot dengan contoh dari klaster di luar data uji.
  - Keluaran terstruktur (label, skor 0–1, kutipan bukti).
  - *Snapshot* dikunci dan dicatat: nama dan versi/tanggal model, hash bobot atau kuantisasi, parameter *decoding*, dan teks prompt.
  - Dijalankan pada sampel beranotasi (`2·N_c + 150`), sampel acak lowongan sah untuk FPR, dan Modul A.
  - Diposisikan terhadap angka terbit DetoxBench (Chakraborty et al., 2024) dan dilaporkan dengan *caveat* kontaminasi.

**Baseline pembanding (semuanya linear atau ringan kecuali DistilBERT).**
- **1-nearest-neighbour** pada cosine TF-IDF: skor = kemiripan ke tetangga fraud terdekat dikurangi kemiripan ke tetangga sah terdekat. Ini *baseline* memorisasi langsung dan diharapkan runtuh pada PURGED.
- **DistilBERT**, resep sama dengan encoder lain, untuk keterbandingan dengan Jobu et al. (2026) dan proyek publik 2026.
- **Hibrida teks+metadata**: TF-IDF digabung 15 indikator biner dalam satu SVM linear, meniru SVM hibrida tahap-1 Jobu et al. (2026) sejauh terbaca dari abstrak. Model ini juga dipakai untuk *toggle*.
- **Sentence embedding + regresi logistik** (MiniLM, seperti pada Zeng et al., 2026), sebagai klasifikator dan bukan hanya untuk pengelompokan.
- **Metadata saja.** 15 indikator biner seperti pilot, plus aturan "profil kosong DAN tanpa logo".
- **Jalan pintas trivial.** (i) Panjang teks ditambah jumlah field kosong; (ii) ada/tidaknya token `#URL_`, `#EMAIL_`, `#PHONE_`.
- **Aturan kata kunci.** Regex leksikon *red flag*, wajib untuk RQ3 dan RQ4.

**Eksperimen sekunder eksploratif.** Supervisi rentang bukti pada subset `TE=1` saja: `L = L_cls + λ·L_span`, tanpa penalti konsistensi pada kelas tanpa-bukti. Metodenya milik Kim & Bak (2026). Literatur umum bercampur (Joshi et al., 2022; https://doi.org/10.18653/v1/2022.findings-emnlp.242; Carton et al., 2022; https://doi.org/10.18653/v1/2022.findings-acl.86; Chen et al., 2022; https://doi.org/10.18653/v1/2022.naacl-main.278). Hanya dijalankan bila jumlah klaster `TE=1` memadai. Rentang SCAMBENCH hanya untuk transfer rentang, bukan uji deteksi.

**Anggaran komputasi (perkiraan; diukur ulang dengan satu *run* berpencatat waktu di Fase 1).**

| Pekerjaan | Jumlah *run* | Catatan |
|---|---|---|
| Model linear dan *baseline* ringan, semua kondisi | banyak | CPU, hitungan menit |
| BERT, 5 lipatan × {FULL, CONTROL, PURGED} | 15 | wajib |
| RoBERTa, 5 lipatan × {FULL, PURGED} | 10 | wajib |
| ALBERT, 5 lipatan × {FULL, PURGED} | 10 | dipangkas lebih dulu bila sesi T4 kurang |
| DistilBERT, 5 lipatan × {FULL, PURGED} | 10 | *baseline* keterbandingan; turun ke 3 lipatan bila perlu |
| BERT, 5 lipatan × DEDUP-EKSAK | 5 | opsional; untuk model linear kondisi ini wajib |
| BERT, variansi seed (1 lipatan, seed repositori) | 4 (2 seed tambahan × {FULL, PURGED}) | untuk MDE |

Estimasi semula, orde 20–30 jam GPU dalam beberapa sesi dengan asumsi 10–15 menit per epoch di T4, dihitung untuk 39 *run*. Tambahan 15 *run* (10 di antaranya DistilBERT) menaikkannya kira-kira sebanding; angka final berasal dari *run* berpencatat waktu. LLM: orde beberapa juta token masukan per varian prompt.

### 9. Modul B: lowongan palsu Indonesia hasil cek fakta (RQ5)

**Penyaringan.**
- Aturan regex judul dipublikasikan (lowongan, loker, rekrutmen, dan sejenisnya).
- Butir "Klarifikasi"/"True" dibuang.
- Parafrasa pemeriksa fakta dipisahkan dari teks asli ("Beredar…", "Akun…").

**Pengodean per butir (dua pengode, agreement dilaporkan).**
- (a) Dasar penetapan kepalsuan menurut artikel cek fakta: bantahan pemberi kerja / pemeriksaan kanal resmi / bukti lain / isi teks.
- (b) Bukti tekstual positif menurut *codebook* bagian 5, diadaptasi ke bahasa Indonesia.
- (c) Tipe scam: peniruan pemberi kerja, biaya, tugas/paruh waktu, penempatan luar negeri.
- (d) Ketersediaan teks verbatim.
- (e) Ketersediaan lowongan asli atau kanal resmi pemberi kerja yang dapat diambil.
- URL bantahan dicatat untuk tiap butir.

**Batas konstruk.** Kode (a) merekam praktik pemeriksa fakta. Mafindo lazim menghubungi pemberi kerja, sehingga "dasar kepalsuan" mencerminkan cara kerja itu, bukan tempat sinyal secara intrinsik berada. Kode (b) dikodekan terpisah agar keduanya dapat disilangkan.

**Keluaran.**
- Proporsi dengan IK.
- Jumlah butir berpasangan (palsu, rujukan resmi).
- Studi kasus pasangan lintas-label alami EMSCAD: paling banyak 10 pasangan (angka pilot), sekitar 6 di antaranya kandidat klon (angka probe reviewer, belum direproduksi; harus dihitung ulang).
- Pernyataan eksplisit bahwa tukar kontak/tautan murni tidak dapat diputuskan tanpa rujukan. Park et al. (2017) disitasi sebagai preseden tugas.

**Deteksi (opsional, hanya bila G3 lolos).**
- Kumpulan negatif kanal-sepadan: pengumuman resmi pemberi kerja sejenis.
- *Probe* provenans saja dilaporkan sebelum angka deteksi apa pun (Zhou et al., 2021; https://doi.org/10.18653/v1/2021.eacl-main.211).
- Tanpa dekomposisi *gap* transfer.

**Batas klaim.** Set ini mewakili "peniruan merek yang viral dan dibantah", bukan penipuan kerja Indonesia secara umum. Karya Indonesia terdekat didaftar pada Gap 6; set ini tidak diklaim sebagai yang pertama. Pada data penelaah, butir tugas/paruh waktu 22% dan penempatan luar negeri 1,2%.

### 10. Analisis sekunder terprespesifikasi (RQ6)

- **(a) Kurva belajar.** Latih pada 50 / 100 / 200 / sekitar 360 klaster fraud berbeda, uji pada kampanye tak terlihat. Model linear; CPU.
- **(b) Tabel hasil negatif.** Deduplikasi satu-per-klaster, bobot seimbang per kampanye, augmentasi *payload*. Model linear, metrik bebas-ambang, ≥ 30 split terkelompok. Karena prevalensi berubah antar-split terkelompok, ROC-AUC dilaporkan di samping PR-AUC. Tanpa "fraksi *gap* yang dipulihkan". Hasil nol sudah diperkirakan (Idrissi et al., 2022; https://doi.org/10.48550/arxiv.2110.14503; Gulrajani & Lopez-Paz, 2021; https://doi.org/10.48550/arxiv.2007.01434; Joshi & He, 2022; https://doi.org/10.18653/v1/2022.acl-long.256; Jonathan et al., 2025; https://doi.org/10.1109/icitcom66635.2025.11265659).
- **(c) Satu paragraf titik-operasi.**
  - Isi: *miss rate* kelas-fraud terealisasi versus target (5%, 10%) bila ambang dikalibrasi pada validasi bocor versus validasi lepas-kampanye, beserta beban telaah.
  - Kalibrasi: skor Brier dan ECE pada kedua jenis validasi.
  - Kontrol: `P(lolos | fraud)`; *baseline* kuantil validasi biasa; rentang sampel-hingga dicantumkan.
  - Unit tertukar adalah klaster.
  - Tanpa kata "jaminan".
  - Jobu et al. (2026) disitasi untuk *routing* tiga zona.

## Desain Eksperimen

**Ketentuan umum.**
- Seed partisi tetap dan dicatat.
- TF-IDF selalu di-*fit* pada train.
- Ambang dipilih pada validasi kondisi masing-masing.
- Selang kepercayaan: *cluster bootstrap* (2.000 resampel; unit = komponen `𝒞_{kata;0,8}`); Wilson untuk proporsi sederhana.
- Perbandingan model berpasangan pada butir uji yang sama: bootstrap berpasangan, dan McNemar pada tingkat representatif klaster.
- Koreksi Holm atas sepuluh uji konfirmatori (lihat Hipotesis).
- Rencana analisis dibekukan (pra-registrasi internal bertanggal di *branch*) sebelum anotasi penuh dibuka.

| RQ | Setup dan split | Kendali kebocoran | Seed / ulangan | Uji statistik | Ablasi / kepekaan |
|---|---|---|---|---|---|
| RQ1 | 5 lipatan acak terstratifikasi; tiap lipatan = test tetap; dev → train/val. Jangkar replikasi: split 70/15/15 repositori (TF-IDF saja); deduplikasi eksak global lalu split acak (linear saja); split tetap Fraud Dataset Benchmark (Grover et al., 2022; https://arxiv.org/abs/2208.14417) sebagai rujukan posisi | FULL vs DEDUP-EKSAK vs CONTROL vs PURGED pada test yang sama; val di-*purge* pada kondisi PURGED | Linear: 6 ulangan × 5 lipatan = 30 partisi, 5 tarikan kontrol. Encoder: lihat tabel anggaran | Bootstrap klaster berpasangan atas `Δ_leak`, `Δ_size`, `Δ_exact`; DiD untuk H1b; MDE dilaporkan | θ ∈ {0,6…0,9}; representasi kata/karakter/embedding; *single* vs *complete linkage*; komponen-perusahaan Zeng; tanpa `company_profile`; urutan *description*-dahulu; tanpa komponen berlabel campuran; purge berbasis tetangga (bukan komponen); *baseline* 1-NN, DistilBERT, hibrida, embedding+LR, jalan pintas trivial |
| RQ2 | `N_c` representatif fraud + padanan sah + sekitar 150 *hard negative*; dua anotator eksternal buta; peneliti adjudikator | Padanan sah dari klaster berbeda; kosong/tidaknya profil dipadankan | Tidak berlaku; pilot 100 butir (G1) terpisah dari sampel utama untuk *codebook* | Wilson dan bootstrap klaster atas `π₀`; κ, AC1, PABAK, *specific agreement*, α dengan IK bootstrap | Ketat vs longgar; pilihan representatif (medoid vs anggota kedua pada 50 klaster); definisi klaster 0,9; TE dengan/tanpa "bukti karena ketiadaan" |
| RQ3 | Prediksi *out-of-fold* RQ1 digabung dengan label RQ2; sel `TE × ℓ`; perubahan skor per butir `δ(i)` sebagai ukuran primer memorisasi | `ℓ_θ` dihitung terhadap train lipatan; model PURGED sebagai pemeriksa | Sama dengan RQ1 | Selisih recall antar-sel pada FPR 1% dan 5% dengan bootstrap klaster; rata-rata `δ` per sel; regresi logistik *cluster-robust* (H3b) | θ untuk `ℓ`; FPR tetap vs ambang tervalidasi; stratifikasi ukuran klaster; subset "TE dalam 256 token"; LLM zero-shot dan few-shot serta aturan kata kunci sebagai pembanding; penghapusan token top-K vs kontrol acak |
| RQ4 | Benih dari lipatan uji masing-masing; model EMSCAD tidak dilatih ulang | Benih dan donor kontrol dari klaster yang tidak ada di train model penilai; redaksi *held-out* tidak pernah dipakai melatih *baseline* augmentasi | Model lipatan RQ1; LLM 1 *run* deterministik pada *snapshot* terkunci | Bootstrap tingkat benih; McNemar (+) vs (h) per model; pergeseran skor rata-rata dan AUC (+) vs (c) | Posisi sisipan; keluarga; redaksi *dev* vs *held-out*; (h) vs (n); augmentasi *payload* (linear) untuk menunjukkan hafalan string; kontrol opsional: lowongan sah yang dipoles LLM (Su et al., 2023; https://arxiv.org/abs/2309.08674) |
| RQ5 | 254 butir Mafindo (diperbarui bila sumber tersedia); dua pengode | Tidak ada pelatihan; hanya uji/anotasi | Tidak berlaku | Wilson atas proporsi; κ | Hanya butir teks verbatim (106–142) vs semua; dengan/tanpa butir yang teksnya dipulihkan lewat OCR arsip; silang kode (a) × (b) |
| RQ6 | Split terkelompok berulang (≥ 30) untuk model linear | Lepas-komponen | 30 split | Selisih berpasangan dengan IK bootstrap; PR-AUC dan ROC-AUC | Dua definisi klaster |

**Daya statistik.**
- Dengan 5 lipatan, efek berpasangan terkecil yang terdeteksi pada daya 80% sekitar 1,25 simpangan baku berpasangan menurut aproksimasi normal seorang penelaah; dengan uji-t berpasangan (n = 5, α = 0,05 dua sisi) nilainya sekitar 1,68 (dihitung pada audit angka; diperiksa ulang di Fase 0). Simpangan baku encoder diukur dari *run* variansi seed, bukan diasumsikan.
- Bila MDE melebihi efek yang teramati pada model linear, hasil encoder dinyatakan deskriptif.
- Recall pada presisi 0,90 tidak stabil dengan sekitar 100 positif per test set, sehingga tidak dipakai untuk sel `TE × ℓ`.

**Gerbang G2 (probe satu hari, sebelum Modul A penuh).**
- Model: RoBERTa hasil fine-tuning dan satu LLM (zero-shot dan few-shot, prompt khusus lowongan).
- Data: sekitar 200 benih dengan redaksi *held-out* dan *hard negative*.
- Keputusan: bila LLM mendeteksi > 90% dengan *false-flip* < 5%, Modul A menjadi satu subbagian.
- Sinyal awal yang kasar: detektor few-shot tingkat-kalimat buatan seorang penelaah (bukan LLM; 6 kalimat per keluarga dan 8 kontrol, semuanya tulisan penelaah itu) salah menandai 21–26% kontrol (angka penelaah).

## Baseline

1. **TF-IDF kata 1–2-gram + LinearSVC** (konfigurasi pilot) dan **TF-IDF + regresi logistik**.
2. **BERT / ALBERT / RoBERTa** dengan resep repositori tanpa perubahan. Angka tesis (fraud-F1 0,874 / 0,840 / 0,852; TF-IDF 0,897) dikutip sebagai titik awal split acak.
3. **DistilBERT**, untuk keterbandingan dengan Jobu et al. (2026) dan proyek publik 2026.
4. **1-nearest-neighbour pada cosine TF-IDF**, sebagai *baseline* memorisasi.
5. **Hibrida teks+metadata** (TF-IDF + 15 indikator dalam satu SVM linear) dan **sentence embedding (MiniLM) + regresi logistik**.
6. **Metadata saja** (15 indikator biner) dan **aturan "profil kosong DAN tanpa logo"**. Pilot: F1 0,26–0,41 dan 0,32.
7. **Jalan pintas trivial**: panjang teks + jumlah field kosong; ada/tidaknya token `#URL_`/`#EMAIL_`/`#PHONE_`.
8. **Aturan kata kunci** (*red-flag regex*).
9. **LLM**, zero-shot dan few-shot dengan prompt khusus lowongan. Rujukan terbit:
   - DetoxBench (Chakraborty et al., 2024): F1 zero-shot 0,29–0,66 dan few-shot 0,22–0,67 pada set seimbang;
   - Qwen2.5-7B pada Zeng et al. (2026), dengan catatan bahwa detektornya berorientasi phishing;
   - hasil pesan scam kerja pada Topcuoglu et al. (2026; https://doi.org/10.1109/compsac69091.2026.00090).
   - LLM bukan rujukan bebas-kebocoran.
10. **Penilaian manusia buta** (keputusan ke-3 anotator), dilaporkan sebagai AUC dan d′.
11. **Tingkat dasar**: prevalensi 0,048 sebagai acuan PR-AUC.
12. **Rujukan protokol**:
    - partisi komponen-perusahaan Zeng et al. (2026), sebagai preseden pengelompokan, bukan pengukuran inflasi;
    - split terdeduplikasi Jobu et al. (2026; abstrak saja), diselaraskan lewat kondisi DEDUP-EKSAK dan jangkar deduplikasi global;
    - split tetap Fraud Dataset Benchmark (Grover et al., 2022) beserta kartu model STEAV (getSTEAV, 2026; https://huggingface.co/getSTEAV/system-one-fdb-fakejob; kartu dibaca seorang penelaah, verifikasi sitasi hanya mengonfirmasi keberadaan repo);
    - pengukuran non-*peer-reviewed* Carpio Ángeles (2026), veridyx (yugvyas, 2026), dan arsip Xiao et al. (2026) sebagai preseden yang dikonfirmasi dan diperluas;
    - DIFrauD (Boumber et al., 2024) hanya sebagai varian satu-silsilah yang juga disaring Cleanlab, bukan rujukan deduplikasi murni.
13. **Khusus Modul A**: kontrol netral tulisan penulis yang sama (h); kontrol netral berpanjang sama dari klaster *held-out* (n); TF-IDF dengan augmentasi *payload*; aturan kata kunci; LLM zero-shot dan few-shot.
14. **Khusus titik-operasi**: ambang kuantil validasi biasa dan batas zona tetap ala Jobu et al. (2026).

## Metrik Evaluasi

- **Deteksi, primer (bebas-ambang atau FPR tetap).** PR-AUC kelas fraud; recall pada FPR 1% dan 5%. ROC-AUC dilaporkan di samping PR-AUC setiap kali prevalensi berubah antar-kondisi (split terkelompok RQ6, jangkar deduplikasi global).
- **Deteksi, sekunder.** Fraud-F1, presisi, dan recall pada ambang tervalidasi; recall pada presisi 0,90 hanya pada prediksi *out-of-fold* gabungan. Ambang tetap dilaporkan hanya untuk keterbandingan dengan literatur. Semua juga dalam versi terdeduplikasi-klaster.
- **Kebocoran dan memorisasi.**
  - perubahan skor per butir `δ(i)` antara FULL dan PURGED, sebagai ukuran primer memorisasi;
  - `Δ_total`, `Δ_exact`, `Δ_size`, `Δ_leak(θ)` sebagai rentang;
  - proporsi butir uji dengan `ℓ_θ=1`; recall per *bucket* kemiripan.
- **Anotasi.**
  - `π₁` dan `π₀` tingkat klaster dengan IK, pada definisi ketat dan longgar;
  - distribusi tipe bukti;
  - κ Cohen, Gwet AC1, PABAK, *specific agreement* positif dan negatif, α Krippendorff, F1 rentang tingkat-token (definisi di bagian 5);
  - konsistensi intra-klaster;
  - proporsi butir `TE=1` yang rentangnya berada dalam 256 token pertama, per tokenizer;
  - agreement manusia–LLM.
- **Stratifikasi.** Recall per sel `TE × ℓ` pada FPR 1% dan 5%; rata-rata `δ` per sel; pangsa klaster berbukti; recall empiris pada `TE=0, ℓ=0`; diskriminasi manusia buta (AUC dan d′ dari keyakinan 1–3); FPR pada *hard negative* sah.
- **Modul A.**
  - *False-flip rate* pada (c), sebagai *headline*;
  - *flip rate* pada (+), (h), dan (n); *flip rate* bersih (+) − (h);
  - pergeseran skor rata-rata tiap varian dan AUC (+) versus (c), sebagai ukuran bebas-ambang;
  - konsistensi pasangan: (+) ditandai dan (c) tidak;
  - rincian per keluarga, posisi, dan redaksi *dev*/*held-out*.
- **Modul B.** Proporsi dasar-kepalsuan di luar teks menurut pemeriksa fakta; proporsi `TE=1`; proporsi teks verbatim; jumlah butir dengan rujukan resmi yang dapat diambil; κ antar-pengode.
- **Sekunder.** Recall versus jumlah klaster fraud di train; selisih PR-AUC dan ROC-AUC berpasangan tiap remedi; *miss rate* terealisasi versus target dan porsi lowongan yang tidak otomatis diloloskan; skor Brier dan ECE untuk paragraf titik-operasi.
- **Tidak dipakai sebagai klaim.** Akurasi, termasuk akurasi manusia pada prevalensi buatan; F1 makro/terbobot; "fraksi *gap* dipulihkan"; metrik irisan Contract (hanya hitungan deskriptif).

## Ancaman terhadap Validitas

**Internal**
- *Pilihan klaster arbitrer.* Ambang dan *linkage* memengaruhi besaran efek; *single-linkage* merantai. Mitigasi: rentang ambang, dua representasi atau lebih, dan varian *complete-linkage*.
- *Efek ukuran dan komposisi test.* Mitigasi: test tetap dan kontrol berukuran sama. Tarikan kontrol masih memuat sebagian near-duplicate, sehingga `Δ_leak` konservatif.
- *Artefak ambang dan pra-pemrosesan.* Mitigasi: metrik bebas-ambang atau FPR tetap, dan *fit* TF-IDF pada train saja.
- *Collider pada `TE × ℓ`.* Di bawah FULL, butir `ℓ=0` sebagian besar *singleton*, sehingga kontras mencampur memorisasi dengan ukuran dan tipe kampanye. Mitigasi: perubahan skor per butir, tabel dengan prediksi PURGED, dan stratifikasi ukuran klaster.
- *Pemotongan 256 token dan urutan field.* `company_profile` berada di depan, sehingga jendela 256 token memperlihatkan field yang berbeda bagi fraud berprofil kosong dan bagi lowongan sah. Pemotongan juga dapat mengacaukan hasil sisipan. Mitigasi: flag "TE dalam 256 token", varian urutan *description*-dahulu dan tanpa profil, panjang dijaga konstan dan posisi dilaporkan pada Modul A.
- *Kebutaan anotator.* Peneliti telah melihat label dan keluaran regex dan mengetahui H2. Mitigasi: dua anotator eksternal; peneliti hanya adjudikator; *endpoint* H2 dihitung dari label pra-adjudikasi.
- *Sirkularitas codebook.* Kategori yang disusun sambil melihat label akan mereproduksi label. Mitigasi: *open coding* pilot G1 buta-label, label pilot tertutup sampai *codebook* dibekukan.
- *Sampel diperkaya.* Sekitar 44% sampel beranotasi adalah fraud, padahal prevalensi alaminya 4,8%; kriteria anotator dapat bergeser. Mitigasi: rasio kelas tidak diungkap, *hard negative* sah disertakan, dan batasan ini dinyatakan.
- *Kebocoran isyarat ke anotator.* Profil kosong tetap terlihat. Mitigasi: pemadanan kosong/tidaknya profil dan pencatatan terpisah "bukti karena ketiadaan".
- *Representatif tidak mewakili klaster.* Mitigasi: anotasi anggota kedua pada 50 klaster.
- *Kontaminasi dan pergeseran versi LLM.* Kontaminasi pra-latih tidak terukur dan dinyatakan sebagai batasan. Pergeseran versi dimitigasi dengan mengunci dan mencatat *snapshot* model.
- *Reproduksibilitas probe penelaah.* Skrip probe para penelaah ditulis di folder kerja sementara bersama dan saling tertimpa; skrip itu tidak disimpan di repositori. Untuk probe audit-protokol hanya keluaran yang tersisa; untuk *pair-probe* rujukan-terkondisi tidak ada skrip maupun keluaran. Mitigasi: semua dihitung ulang di Fase 0; angka yang gagal direproduksi tidak dipakai.

**Konstruk**
- *"Bukti tekstual" adalah stereotip anotator.* Ia bukan alasan platform. Agreement bisa rendah, dan indikator yang lazim di iklan sah bisa menyesatkan (Volodko et al., 2020; https://doi.org/10.1007/s12117-019-09376-5; abstrak saja). Mitigasi: prasyarat κ, definisi ketat/longgar, *hard negative* sah, dan *fallback* diskriminasi buta.
- *Anonimisasi menaikkan `π₀`.* URL, email, dan telepon yang di-*hash* menghilangkan isi yang paling bernilai bukti. H2 karena itu berbicara tentang teks rilis, bukan iklan asli, dan suntingan yang paling masuk akal pada klon tidak terlihat.
- *Pemadanan pada profil kosong.* Pemadanan menghapus isyarat alami terkuat, sehingga diskriminasi manusia pada sampel ini adalah batas bawah.
- *Latar dan era anotator.* Anotator tahun 2026, mungkin bukan penutur jati bahasa Inggris, menilai iklan AS dan Inggris tahun 2012–2014. Mitigasi: kemahiran bahasa dicatat, panduan memuat contoh era itu, dan batasan dinyatakan.
- *Pangsa klaster berbukti bukan batas kinerja.* Ia penilaian anotator; model dapat melampauinya lewat kosakata templat.
- *Label noise EMSCAD.* Ada komponen berlabel campuran, dan sebagian pasangan lintas-label mungkin *noise*. Mitigasi: analisis kepekaan.
- *Klaster leksikal bukan kampanye sebenarnya.*
- *Modul A.* Positif sepenuhnya sintetis dan menguji aturan penulisnya sendiri. Hasilnya uji perilaku, bukan kinerja lapangan.
- *Modul B, seleksi.* Butir dipilih pemeriksa fakta (viral, merek besar). Tingkat parafrasa dan isyarat dari regex harus digantikan pengodean manusia.
- *Modul B, praktik pemeriksa fakta.* "Dasar kepalsuan" yang dikodekan dari artikel cek fakta mencerminkan kebiasaan Mafindo menghubungi pemberi kerja, bukan tempat sinyal secara intrinsik berada. Mitigasi: H5 dirumuskan sebagai "kepalsuan sebagaimana ditetapkan pemeriksa fakta", dan bukti tekstual dikodekan terpisah.

**Eksternal**
- *Cakupan EMSCAD.* Satu platform (Workable), 2012–2014, bahasa Inggris, teranonimkan, tanpa sumbu waktu.
- *Pergeseran fenomena.* Laporan penipuan kerja bergeser ke scam tugas berbasis pesan (FTC, 2024; https://www.ftc.gov/news-events/data-visualizations/data-spotlight/2024/12/paying-get-paid-gamified-job-scams-drive-record-losses). Kesimpulan terbatas pada detektor terlatih EMSCAD.
- *Tanpa test set independen.* Set Gumtree Australia (Mahbub et al., 2022; https://doi.org/10.1109/access.2022.3197225) belum ditemukan lokasinya.
- *Berkas cermin.* Bukan berkas asli Aegean; belum di-*checksum* terhadap aslinya.
- *Pembanding lintas-pasar.* ViReCAX (Nguyen et al., 2026) ada sebagai korpus non-Inggris. Definisi labelnya belum diverifikasi, dan ia masuk daftar G0 sebagai kemungkinan kontra-contoh untuk Gap 1.

**Kesimpulan statistik**
- *Daya.* Hanya `N_c` klaster fraud, dan sel stratifikasi kecil. Setengah-lebar recall sekitar ±0,09 pada sekitar 107 klaster uji (angka probe reviewer, belum direproduksi; harus dihitung ulang).
- *Ulangan.* Ulangan split bukan sampel independen. Mitigasi: bootstrap klaster dan MDE.
- *Encoder.* Hanya 5 lipatan dengan sedikit seed. H1b dan hasil encoder diperlakukan deskriptif bila MDE besar.
- *Perbandingan ganda.* H1a, H3a, dan H4a diuji per model, sehingga keluarga konfirmatori berisi sepuluh uji, bukan enam. Holm diterapkan atas sepuluh; sisanya eksploratif.
- *Subkelompok.* Contract (44 fraud dalam 29 klaster) hanya dilaporkan sebagai hitungan.

**Etika dan *dual-use***
- *Contrast set.* Varian "scam" dari iklan pemberi kerja nyata. Mitigasi: penyamaran nama perusahaan, rilis terbatas (*gated*), dan kalimat generik yang memparafrasakan nasihat publik FTC/FBI. Tidak ada generator scam yang dirilis.
- *Penolakan penyedia LLM.* Penyedia mungkin menolak tugas terkait scam; kalimat ditulis tangan sehingga ketergantungan ini kecil.
- *Mafindo.* Memuat nama perusahaan yang ditiru dan nomor telepon. Izin pakai-ulang belum terkonfirmasi, dan implikasi hukum pelindungan data pribadi Indonesia belum diperiksa. Mitigasi: rilis minimal (URL, label, aturan saring, skrip), penyamaran kontak, dan konfirmasi ke Mafindo (G3).
- *Anotator.* Persetujuan tertulis, pembayaran yang disepakati di muka, dan persetujuan etik institusi sebelum G1. Anotator dibekali panduan; beban kerja dibatasi per sesi.
- *Risiko salah tafsir.* Temuan "sebagian besar fraud tak terbaca dari teks" tidak boleh dibaca sebagai "deteksi tidak berguna". Naskah menegaskan implikasinya: pemeriksaan identitas atau rujukan, dan telaah manusia.

## Roadmap Implementasi

Durasi di bawah adalah perkiraan perencanaan dan dikalibrasi ulang setelah G1. Tahap sekarang adalah riset dan perencanaan saja; belum ada implementasi yang dijalankan.

**Pemakaian ulang repositori tanpa mengubah implementasi yang ada.**
- Semua pekerjaan baru berada di direktori terpisah pada *branch* `research/job-scam-novelty`, misalnya `research/audit/` untuk skrip, split, dan *codebook*, serta dokumen di `docs/`. Tidak ada PR atau *merge*.
- `app.py`, `src/`, `tests/`, `research_pipeline.ipynb`, dan `eda_text_visualization.ipynb` tidak disentuh.
- Resep fine-tuning disalin sebagai rujukan baca-saja ke notebook atau modul baru yang menerima berkas split eksternal.
- Hasil di `artifacts/summary/` dikutip sebagai *baseline* split acak.
- Jalur OCR aplikasi hanya menjadi rujukan untuk gambar poster Modul B.
- `scripts/validate_research_notebook.py` tetap lulus karena notebook lama tidak berubah.
- Skrip pilot `p1_dups.py`, `p2_cross.py`, dan `p3_models.py` beserta keluarannya sudah disalin ke `docs/research/job-scam-novelty/pilot/`.

**Isi gerbang G0 (Fase 0).**
- *Baca penuh:* Jobu et al. (2026), termasuk versi pracetak SSRN-nya (https://doi.org/10.2139/ssrn.7157981; DOI tercatat di Crossref menurut telaah kritik, halamannya tidak dapat diakses, dan rujukan ini berada di luar daftar verifikasi sitasi), yang menurut catatan seorang penelaah atas telaah Ur Rahman (2026) melaporkan hasil berbeda dari abstrak jurnal; Naudé et al. (2023); ViReCAX (Nguyen et al., 2026); DetoxBench (Chakraborty et al., 2024), termasuk protokol *undersampling*-nya; Wang et al. (2026); manuskrip/arsip Xiao et al. (2026); dan bila dapat Q. Sun et al. (2026).
- *Pencarian tambahan:* Google Scholar, Garuda/SINTA, dan Google Patents, serta pengulangan pada sumber yang gagal (Semantic Scholar, ScienceDirect, SSRN, Springer, Europe PMC).
- *Pemeriksaan prior art untuk fallback G1* (diskriminasi manusia buta). Tiga karya dari telaah kritik, yang keberadaan bibliografisnya dikonfirmasi telaah itu tetapi belum masuk daftar verifikasi sitasi dan baru terbaca sampai abstrak atau metadata: Ott et al. (2011; https://aclanthology.org/P11-1032/; abstrak tidak terbaca); Baki et al. (2020; https://arxiv.org/abs/2006.13499; penipuan atas nama perwakilan perusahaan lewat email/LinkedIn, deteksi rata-rata sekitar 65%); Ristow (2023; http://hdl.handle.net/10919/114998; disertasi tentang persepsi penipuan pada teks iklan kerja, bukan scam atau EMSCAD). Preseden konseptual "di mana sinyal berada" pada data cek fakta: Hansen et al. (2021; https://doi.org/10.18653/v1/2021.acl-short.12; juga dari telaah kritik dan di luar daftar verifikasi sitasi; abstrak saja).
- *Data dan angka:* unduh ulang EMSCAD dan verifikasi sha256; hitung ulang semua angka pilot dan penelaah, dimulai dari dua set probe yang skripnya tertimpa (K12).

| Fase | Isi | *Deliverable* | Gerbang dan tindakan bila gagal |
|---|---|---|---|
| **0. Prasyarat** (± minggu 1–2) | Isi gerbang G0 di atas | Matriks *prior art* terbarui; skrip dan keluaran tersimpan permanen; tabel angka pendahuluan hasil hitung ulang | **G0.** Bila Jobu melaporkan delta mentah-vs-dedup: hapus "pertama" untuk duplikat eksak, tulang punggung murni replikasi dan klaim terbatas pada *purge* near-duplicate terkendali-ukuran. Bila ablasi Jobu sudah menghubungkan paritas dengan duplikasi: Gap 2 dipersempit ke stratifikasi bukti. Bila Jobu, Naudé, atau ViReCAX sudah mengukur keterbacaan bukti per fraud: klaim RQ2 dipersempit ke tingkat kampanye, agreement ganda, dan stratifikasi kebocoran; bila itu pun sudah ada, proyek turun menjadi replikasi + Modul A/B. Bila G0 lolos: frasa "sepengetahuan kami" boleh dipakai dengan cakupan pencarian dinyatakan |
| **1. Struktur dan tulang punggung linear** (± minggu 2–4) | Klaster pada ≥ 2 representasi dan 4 ambang; 30 partisi FULL/DEDUP-EKSAK/CONTROL/PURGED untuk model linear dan *baseline* ringan; satu *run* encoder berpencatat waktu | Id klaster, `N_c` final, berkas split, tabel `Δ_leak` dan `Δ_exact` (linear), estimasi jam-GPU | Bila `Δ_leak` linear tidak mereplikasi arah (IK memuat 0): periksa definisi, laporkan apa adanya; proyek berlanjut karena RQ2–RQ3 tidak bergantung pada besarnya efek |
| **2. Pilot anotasi** (± minggu 3–5) | Rekrut dua anotator eksternal; persetujuan dan izin etik; 100 lowongan (campuran fraud/sah); *open coding* buta-label; ukur laju | *Codebook* v1, κ dan AC1 pilot, estimasi beban | **G1.** κ ≥ 0,60 → lanjut. 0,40–0,60 → revisi *codebook*, ulang 50 butir. < 0,40 setelah revisi → *fallback*: *endpoint* utama diganti diskriminasi fraud-vs-sah oleh manusia buta (AUC/d′), bukti hanya deskriptif. *Fallback* ini bergantung pada pemeriksaan *prior art* di G0 |
| **3. Anotasi penuh** (± minggu 5–10) | `2·N_c + 150` lowongan, ganda; adjudikasi oleh peneliti; anotasi LLM pasca-hoc | Anotasi *stand-off*, laporan agreement | Bila salah satu anotator eksternal tidak tersedia penuh: anotasi ganda pada semua fraud dan 30% sah, sisanya tunggal; dinyatakan sebagai batasan. Peneliti tidak menggantikan anotator |
| **4. Encoder dan LLM** (± minggu 5–10, paralel) | *Run* T4 sesuai tabel anggaran; LLM zero-shot dan few-shot pada *snapshot* terkunci | Prediksi *out-of-fold* semua model | Bila jam-GPU kurang: ALBERT dibuang lebih dulu, lalu BERT DEDUP-EKSAK, lalu DistilBERT dan RoBERTa turun ke 3 lipatan; BERT 15 *run* dipertahankan |
| **5. Analisis inti** (± minggu 10–12) | Tabel `TE × ℓ`, `δ(i)`, pangsa klaster berbukti, H3b, RQ6 (a–c) | Tabel dan gambar utama | Bila H2 terbantah (mayoritas berbukti): temuan berubah menjadi "bukti ada tetapi detektor tidak memakainya"; H3a jadi pusat; eksperimen supervisi rentang (Kim & Bak, 2026) naik prioritas. Bila H3a terbantah: laporkan bahwa bukti tidak berasosiasi dengan deteksi; analisis asosiasi H3b menjadi fokus deskriptif |
| **6. Modul A** (± minggu 9–12) | Probe G2; bila lolos, tulis dan validasi 300–500 pasangan beserta kontrol (h) | Contrast set (*gated*), hasil *flip*, *false-flip*, dan pergeseran skor | **G2.** LLM > 90% deteksi dan < 5% *false-flip* → Modul A menyusut jadi satu subbagian. Bila H4a terbantah untuk encoder: laporkan sebagai perbedaan TF-IDF vs encoder |
| **7. Modul B** (± minggu 8–13) | Konfirmasi izin; hitung butir berteks asli dan butir berujukan resmi; pengodean ganda | Set uji/anotasi Indonesia atau studi kasus | **G3.** < ± 300 butir berteks asli atau < ± 100 berujukan resmi → studi kasus kualitatif, H5 tanpa uji. Izin ditolak → hanya statistik agregat dan aturan saring |
| **8. Penulisan dan rilis** (± minggu 13–16) | Naskah, pernyataan etika, kartu data, rilis | Naskah; paket reproduksi | Modul A dan B dapat dipotong; inti = tulang punggung + anotasi + recall terstratifikasi |

**Anggaran.** Satu GPU kelas T4 (Colab gratis/murah, beberapa sesi), CPU untuk semua model linear, dan anggaran API LLM kecil. Biaya dominan adalah honor dan waktu dua anotator eksternal.

## Target Publikasi

Sasaran realistis mengikuti jenis tempat terbit karya terdekat, bukan *main track* ACL/EMNLP atau USENIX Security. Tidak ditemukan makalah deteksi lowongan palsu di jalur utama tersebut, dan kontribusi ini berupa audit dan sumber daya, bukan metode. Status indeksasi, kuartil, dan akreditasi tidak dinyatakan di sini; semuanya harus diperiksa langsung di Scopus/SJR/Web of Science/SINTA pada saat pengiriman.

1. **Jurnal akses-terbuka internasional sejenis yang memuat karya terdekat** (pilihan utama untuk naskah gabungan):
   - *Information* (MDPI), tempat Zeng et al. (2026) dan Thivaios et al. (2026; https://doi.org/10.3390/info17030233);
   - *Big Data and Cognitive Computing* (MDPI), tempat Bhuiyan & Bhuiyan (2026; https://doi.org/10.3390/bdcc10070211);
   - *Array* (Elsevier), tempat Jobu et al. (2026);
   - *PeerJ Computer Science*, tempat Ullah & Jamjoom (2023; https://doi.org/10.7717/peerj-cs.1234);
   - *IEEE Access*, tempat Mahbub et al. (2022).
   - Biaya publikasi (APC) dan kebijakan data masing-masing perlu diperiksa.
2. **Jalur sumber daya, evaluasi, atau hasil negatif, dan lokakarya** (alternatif, atau untuk naskah yang lebih pendek):
   - jalur *resource/evaluation* konferensi bergaya LREC, tempat DIFrauD (Boumber et al., 2024) terbit;
   - *Findings*, hanya bila hasil encoder dan LLM ternyata kuat;
   - lokakarya hasil negatif di NLP, yaitu jenis lokakarya tempat Huang et al. (2020; https://doi.org/10.18653/v1/2020.insights-1.13) terbit;
   - lokakarya NLP untuk keamanan siber, seperti tempat Martínez Murillo et al. (2026; https://aclanthology.org/2026.nlpaics-1.1/) terbit.
3. **Luaran turunan.**
   - Modul B dapat menjadi makalah pendek atau studi kasus di jurnal nasional terakreditasi atau lokakarya NLP regional bila G3 hanya lolos sebagian.
   - Tulang punggung dan tabel hasil negatif layak menjadi bab tesis terlepas dari hasil publikasi.

**Ekspektasi.** Menurut penilaian juri, jurnal menengah atau jalur lokakarya/sumber daya realistis; tingkat yang lebih tinggi mungkin tetapi tidak diharapkan. Keyakinan bahwa proyek gabungan ini adalah yang terkuat di antara kandidat yang ditelaah hanya sedang (sekitar 60%), dan estimasi skor gabungannya belum melewati telaah adversarial. Bila G0 menunjukkan Jobu et al. (2026) sudah mencakup tulang punggung, nilai naskah bertumpu pada anotasi bukti dan stratifikasinya.
