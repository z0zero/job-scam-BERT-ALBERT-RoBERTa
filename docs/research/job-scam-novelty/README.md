# Investigasi Research Gap dan Novelty — Job Scam Detection

| | |
|---|---|
| Tanggal penelusuran | 16–17 Desember 2026 |
| Status | Riset dan perencanaan. Tidak ada implementasi penelitian yang diubah. |
| Konteks awal | Repositori ini: perbandingan BERT, ALBERT, RoBERTa pada EMSCAD (17.880 lowongan, 866 fraud) |
| Rekomendasi | Audit *text-decidability* deteksi lowongan palsu di atas evaluasi terkendali-kebocoran |
| Nasib gagasan *counterfactual* | Tidak lolos sebagai judul utama; bertahan sebagai dua modul yang dipersempit |

## Ringkasan Eksekutif

**Gagasan Counterfactual Job Scam Detection tidak direkomendasikan sebagai kontribusi utama.** Ancamannya nyata dan disebut regulator (FBI IC3, FTC), tetapi bukti yang terkumpul memberatkan:

- EMSCAD hampir tidak memuat klon alami. Pilot kami menemukan hanya 10 dari 866 lowongan fraud (1,2%) yang punya tetangga sah pada cosine ≥ 0,8, dan tidak ada satu pun grup duplikat eksak lintas-label.
- Suntingan yang benar-benar didokumentasikan regulator, yaitu penukaran kontak atau tautan, tidak dapat diputuskan dari teks tanpa lowongan asli sebagai pembanding. EMSCAD juga meng-*hash* email, URL, dan telepon.
- Semua contoh positif akan sintetis, dengan label yang ditetapkan aturan penulis sendiri.
- Desain benchmark berpasangan sudah terbit di ranah tetangga (RFC-Bench, Bharat-Scam-X, SITO, HateCheck, contrast sets), dan varian berbasis referensi punya preseden pada iklan sewa (Park et al., 2017).

**Yang direkomendasikan** adalah proyek gabungan dengan judul kerja *"Where does the fraud signal live? A text-decidability audit of job-posting fraud detection under leakage-controlled evaluation"*. Tidak ada satu pun dari delapan kandidat yang bertahan utuh dari sanggahan adversarial; rekomendasi ini adalah cangkokan eksplisit dari bagian-bagian yang bertahan:

1. **Tulang punggung terkendali-kebocoran.** Test set tetap, data latih di-*purge* dari near-duplicate, dengan kontrol berukuran sama, untuk TF-IDF dan BERT/ALBERT/RoBERTa milik repositori ini.
2. **Anotasi bukti oleh manusia di tingkat kampanye.** Satu wakil per klaster near-duplicate fraud, dua anotator eksternal buta, termasuk label "tidak ada bukti tekstual".
3. **Recall terstratifikasi** menurut bukti ada/tidak × near-duplicate di train ada/tidak.
4. **Modul A** (gagasan counterfactual, dipersempit): contrast set 300–500 pasangan tulisan manusia yang menyisipkan konten scam ke lowongan sah, dengan kontrol mirip-tapi-sah.
5. **Modul B** (konteks Indonesia): set uji lowongan palsu hasil cek fakta Mafindo, untuk mengukur seberapa sering kepalsuan ditetapkan di luar teks.

Ini kebaruan **pengukuran dan sumber daya, bukan metode**. Klaim kebaruannya masih bersyarat: enam karya terdekat belum terbaca penuh (lihat [Keterbatasan](#keterbatasan-investigasi-ini)), dan frasa "sepengetahuan kami belum ada" baru boleh dipakai setelah gerbang G0 pada roadmap lolos.

Keyakinan juri: sekitar 60% bahwa proyek gabungan ini yang terkuat di antara yang ditelaah, dan sekitar 80% bahwa counterfactual/klon tidak layak menjadi judul utama pada data yang tersedia. Sasaran terbit yang realistis adalah jurnal akses-terbuka internasional sejenis tempat karya terdekat terbit, atau jalur *resource/evaluation* dan lokakarya; bukan *main track* ACL/EMNLP atau USENIX Security.

## Struktur Dokumen

| Berkas | Isi |
|---|---|
| [01-tinjauan-literatur.md](01-tinjauan-literatur.md) | Metode penelusuran, peta literatur 8 tema, tabel karya terdekat terhadap gagasan counterfactual/klon, 13 research gap berperingkat kekuatan bukti |
| [02-evaluasi-kandidat-novelty.md](02-evaluasi-kandidat-novelty.md) | Delapan kandidat novelty, hasil dua serangan adversarial per kandidat, putusan atas gagasan counterfactual, tabel skor |
| [03-rancangan-penelitian.md](03-rancangan-penelitian.md) | Research gap, novelty statement, research questions, hipotesis, metodologi, desain eksperimen, baseline, metrik, ancaman validitas, roadmap, target publikasi |
| [04-daftar-pustaka.md](04-daftar-pustaka.md) | 122 karya yang disitasi, semuanya dengan DOI atau URL |
| [lampiran-a-inventaris-literatur.md](lampiran-a-inventaris-literatur.md) | Seluruh 307 rekaman hasil penelusuran beserta status verifikasinya |
| [pilot/](pilot/) | Skrip dan keluaran pilot empiris EMSCAD |

## Cara Investigasi Dijalankan

1. **Penelusuran sembilan sudut**: deteksi job scam inti, dataset, counterfactual/contrast set, fenomena kloning lowongan, robustness adversarial dan scam buatan LLM, shortcut learning dan generalisasi, arah alternatif, konteks Indonesia, dan *prior-art hunt* 2024–2026. Hasilnya 293 kueri dan 349 rekaman (sekitar 200 judul unik).
2. **Pilot empiris pada EMSCAD** untuk menguji asumsi dasar gagasan counterfactual.
3. **Tiga pengusul independen** dengan lensa berbeda menghasilkan kandidat, digabung menjadi delapan.
4. **Dua serangan adversarial per kandidat**: serangan prior-art (mencari karya yang menggugurkan klaim) dan serangan validitas/kelayakan (16 telaah, 563 kueri tambahan).
5. **Penilaian juri** dengan bobot orisinalitas 0,30, signifikansi 0,25, data 0,15, komputasi 0,10, publikasi 0,20.
6. **Verifikasi referensi** terpisah: 307 rekaman diperiksa; 286 terkonfirmasi, 17 dikoreksi, 4 tidak ditemukan dan tidak disitasi.
7. **Telaah kritik** atas rancangan, lalu revisi dan audit sitasi.

Ini penelusuran terstruktur multi-sudut, bukan SLR yang terdaftar dengan protokol PRISMA.

## Temuan Pilot Empiris EMSCAD

Model: TF-IDF 1–2gram + LinearSVC, tiga *seed*. Sumber data: cermin Hugging Face dari rilis Kaggle. Skrip dan keluaran ada di [pilot/](pilot/); rincian lengkap ada di rancangan penelitian.

| Pertanyaan | Hasil |
|---|---|
| Apakah klon fraud-dari-sah ada secara alami? | Nyaris tidak: 10 / 3 / 1 dari 866 fraud punya tetangga sah pada cosine ≥ 0,8 / 0,9 / 0,95 |
| Seberapa besar duplikasi? | 15,4% baris berada dalam grup duplikat eksak; 49,5% punya near-duplicate ≥ 0,8; hampir semuanya dalam label yang sama |
| Apakah split acak bocor? | 39% fraud di test punya near-duplicate ≥ 0,9 di train; recall 0,994 pada yang bocor lawan 0,685 pada sisanya |
| Dampak split *group-aware*? | Fraud-F1 0,883 → 0,704; PR-AUC 0,940 → 0,851 (antar-*seed* F1 0,58–0,80, jadi besarnya kasar) |
| Apakah *shortcut* metadata cukup? | Tidak: profil kosong dan tanpa logo mencakup 66% fraud, tetapi model metadata saja hanya F1 0,26–0,41 |
| Apakah detektor bereaksi pada kalimat scam yang disisipkan? | Tidak: 0/200 untuk kalimat biaya, aplikasi pesan, dan data bank; 1/200 untuk kalimat "uang mudah" dan gabungan keempatnya |

Dua hal perlu dibaca hati-hati. Penurunan 0,18 F1 pada split *group-aware* mencampur efek kebocoran dengan berkurangnya data latih; probe seorang penelaah memperkirakan efek bersihnya 0,08–0,14 F1, tetapi angka itu belum direproduksi. Selain itu, **tidak ada transformer atau LLM yang dijalankan**: semua angka di atas berasal dari model linear.

## Skor Kandidat

| # | Kandidat | Total | Status setelah serangan |
|---|---|---|---|
| 1 | Supervisi bukti *red-flag* (dinilai dalam bentuk audit *text-decidability*) | 6,43 | Melemah sebagai makalah metode; bertahan sebagai audit |
| 2 | Audit protokol EMSCAD (kebocoran near-duplicate) | 5,70 | Melemah; bertahan sebagai tulang punggung pengukuran |
| 3 | JobClone-CS: contrast set klon minimal-edit | 5,48 | Dipersempit tetapi bertahan / melemah |
| 4 | LokerID-OOD: set uji Indonesia | 5,28 | Dipersempit tetapi bertahan / melemah |
| 5 | *Stress test* hafalan templat dan penulisan ulang LLM | 4,63 | Melemah |
| 6 | Deteksi klon berbasis referensi | 4,58 | Melemah |
| 7 | Prediksi selektif dengan jaminan laju luput | 4,13 | Melemah |
| 8 | Pelatihan konsistensi-counterfactual | 4,10 | Melemah |

Proyek gabungan yang direkomendasikan diperkirakan juri sekitar 6,6, dan perkiraan itu sendiri belum melewati telaah adversarial. Selisih di antara tiga teratas berada dalam rentang ketidakpastian penilaian. Rincian per kandidat ada di [02-evaluasi-kandidat-novelty.md](02-evaluasi-kandidat-novelty.md).

## Gerbang Sebelum Berkomitmen

| Gerbang | Isi | Bila gagal |
|---|---|---|
| G0 | Baca penuh Jobu et al. (2026), Naudé et al. (2023), ViReCAX, DetoxBench, Wang et al. (2026), Xiao et al.; telusuri Google Scholar, Garuda/SINTA, Scopus, IEEE Xplore | Klaim dipersempit atau proyek turun menjadi replikasi plus Modul A/B |
| G1 | Pilot anotasi buta 100 lowongan; κ ≥ 0,60 | *Endpoint* diganti diskriminasi fraud-lawan-sah oleh manusia |
| G2 | Probe sehari: RoBERTa dan LLM zero-shot pada sekitar 200 sisipan | Bila LLM mendeteksi > 90% dengan *false flip* < 5%, Modul A menyusut menjadi satu subbagian |
| G3 | Izin pakai ulang data Mafindo; hitung butir berteks asli dan berujukan resmi | Modul B menjadi studi kasus kualitatif |

## Keterbatasan Investigasi Ini

- **Karya terdekat belum terbaca penuh.** Jobu et al. (2026), Naudé et al. (2023), ViReCAX (Nguyen et al., 2026), Wang et al. (2026), Q. Sun et al. (2026), dan manuskrip Xiao et al. hanya terbaca sampai abstrak atau metadata. Salah satunya dapat menggugurkan kata "pertama".
- **Cakupan basis data parsial.** Yang dipakai: OpenAlex, arXiv, Crossref, Hugging Face, GitHub, dan pencarian web. Google Scholar, Scopus, IEEE Xplore, Garuda, dan SINTA tidak ditelusuri; Semantic Scholar, ScienceDirect, SSRN, Springer, dan Europe PMC menolak akses. Ketiadaan hasil pencarian adalah bukti yang lemah.
- **Banyak temuan literatur dibaca dari abstrak saja.** Lampiran A memuat ringkasan agen penelusur, bukan kutipan; baca sumber aslinya sebelum menyitasi.
- **Angka probe penelaah belum direproduksi.** Sebagian skripnya saling tertimpa di folder kerja bersama. Angka-angka itu ditandai di dalam dokumen dan harus dihitung ulang di Fase 0.
- **Hipotesis inti belum diuji manusia.** H2 (mayoritas kampanye fraud tanpa bukti tekstual) baru didukung regex kasar yang hasilnya berbeda antar-penelaah (68–79% tanpa isyarat).
- **Berkas EMSCAD adalah cermin pihak ketiga**, tidak dicocokkan *checksum*-nya dengan berkas asli University of the Aegean; label lisensi CC0-nya adalah pernyataan pengunggah.
- **Biaya utama proyek adalah manusia, bukan komputasi**: dua anotator eksternal selama beberapa minggu.
- **Empat karya tambahan dari telaah kritik** (Ott et al., 2011; Baki et al., 2020; Ristow, 2023; Hansen et al., 2021) belum melewati verifikasi sitasi terpisah dan perlu dicek manual sebelum dipakai.
