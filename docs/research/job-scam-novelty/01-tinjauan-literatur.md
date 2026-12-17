# Tinjauan Literatur dan Prior-Art Search

[← Kembali ke laporan utama](README.md)

## Metode Penelusuran Literatur

Penelusuran dilakukan sampai 16 Desember 2026 dalam sembilan sudut (*angle*) paralel, disusul telaah adversarial atas delapan kandidat gagasan dan satu telaah kritik. Sumber yang benar-benar dipakai adalah API OpenAlex (sumber utama), API arXiv, Crossref (sebagian respons kosong), pencarian web umum, dan pengambilan halaman langsung: MDPI, ACL Anthology, arXiv, Zenodo, PMC, NSF PAR, kartu dataset dan API Hugging Face Hub, README GitHub, serta halaman FBI IC3, FTC, BBB, Which?, LinkedIn, dan media.

| Sudut | Fokus | Entri kueri | Rekaman |
|---|---|---|---|
| `core` | Deteksi job scam inti | 15 | 46 |
| `datasets` | Dataset dan kualitas data | 32 | 33 |
| `counterfactual` | Counterfactual, contrast set, minimal-edit | 30 | 51 |
| `clone` | Kloning dan impersonasi di dunia nyata | 24 | 38 |
| `adversarial_llm` | Robustness adversarial dan teks buatan LLM | 60 | 45 |
| `shortcuts` | Shortcut, generalisasi, drift | 24 | 37 |
| `alternatives` | Arah riset alternatif | 24 | 39 |
| `indonesia` | Indonesia dan Asia Tenggara | 20 | 33 |
| `priorart_2025` | Prior art 2024–2026 | 64 | 27 |
| Jumlah | | 293 | 349 |

Entri kueri dicatat dengan granularitas berbeda (pada `core` dan `alternatives` satu entri memuat beberapa string kueri), sehingga 293 adalah batas bawah. Ke-349 rekaman tumpang-tindih antarsudut; menurut pencocokan awalan judul, jumlah uniknya sekitar 200. Telaah adversarial (16 serangan, dua per kandidat) mencatat 563 entri kueri tambahan dan menambahkan karya yang tidak muncul pada sembilan sudut.

**Logika inklusi.** Sebuah karya dimasukkan bila judul, penulis pertama, dan tahunnya terkonfirmasi pada rekaman API atau halaman yang diambil, dan isinya menyentuh salah satu sudut. Karya *peer-reviewed* diutamakan. Pracetak, repositori, kartu dataset, dan halaman regulator dimasukkan sebagai literatur abu-abu bila relevan bagi klaim kebaruan atau model ancaman, dan selalu ditandai. Replikasi EMSCAD di venue bertingkat rendah (mayoritas dari sekitar 150 rekaman 2023–2026 pada sudut `core`) tidak didaftar satu per satu. Jumlah rekaman yang disaring lalu dibuang tidak dicatat, sehingga diagram alir PRISMA tidak dapat disusun; ini penelusuran terstruktur multi-sudut, bukan SLR berprotokol terdaftar.

**Verifikasi.** Sebanyak 307 rujukan diperiksa ulang terhadap Crossref, DataCite, arXiv, atau halaman penerbit: 286 terkonfirmasi, 17 dikoreksi, 4 tidak ditemukan. Koreksi umumnya menyangkut daftar penulis atau tahun (misalnya penulis pertama makalah *Journal of Criminal Justice* 2026 adalah Sun, bukan Quan). Empat rujukan yang tidak ditemukan (tiga repositori GitHub dan satu skripsi) tidak disitasi di sini. Status terverifikasi berarti keberadaan bibliografis, bukan bahwa teks penuhnya dibaca.

**Keterbatasan.**

- Tidak ditelusuri: Google Scholar, Scopus, IEEE Xplore, ACM DL, DBLP, OpenReview, Garuda, SINTA, Kaggle, literatur berbahasa Mandarin, ProQuest, dan paten. ACL Anthology tidak ditelusuri tersendiri pada sembilan sudut (telaah kritik menjalankan dua kueri di sana); isinya terutama muncul lewat OpenAlex dan pengambilan halaman tertentu.
- Gagal diakses: Semantic Scholar (HTTP 429 pada semua percobaan), ScienceDirect, SAGE, dan SSRN (403), Springer (dialihkan ke login), Europe PMC (503), API pencarian Zenodo, serta halaman NASC, INTERPOL, dan UNODC.
- Akibatnya, teks penuh beberapa karya kunci belum dibaca: Jobu et al. (2026; https://doi.org/10.1016/j.array.2026.101191), Naudé et al. (2023; https://doi.org/10.1007/s00146-022-01469-0), Wang et al. (2026; https://doi.org/10.1177/10591478261457242), Q. Sun et al. (2026, tanpa abstrak; https://doi.org/10.1016/j.jcrimjus.2026.102692), A. Sun et al. (2026; https://doi.org/10.1007/s12117-026-09598-4), dan Nguyen et al. (2026, ViReCAX; https://doi.org/10.1007/s00521-026-12153-5).
- Sebagian besar temuan diambil dari abstrak, dan beberapa halaman dibaca lewat peringkas otomatis; kutipan verbatim perlu dicek ulang di sumbernya.
- Setiap pernyataan "tidak ditemukan" bersandar pada ketiadaan hasil pencarian kata kunci dan merupakan bukti lemah.
- Statistik resmi Indonesia dan regional (SEEK, Kemlu, UNODC, OJK) hanya terlihat lewat berita atau ringkasan pencarian dan tidak dipakai.

## Peta Literatur

Konvensi: DOI atau URL dicantumkan pada penyebutan pertama. Tanda † berarti teks penuh, halaman primer, README, atau kartu dataset dibaca setidaknya sebagian; tanpa tanda berarti hanya abstrak atau rekaman bibliografis. "Pilot" merujuk pada pilot empiris EMSCAD proyek ini (TF-IDF+LinearSVC, tiga seed), bukan literatur.

### 1. Deteksi job scam inti dan protokol evaluasinya

**Yang mapan.** EMSCAD memuat 17.880 iklan Workable 2012–2014 dengan 866 fraud; label diberikan staf platform berdasarkan aktivitas klien, kontak palsu, dan keluhan kandidat (Vidros et al., 2017†; https://doi.org/10.3390/fi9010006). Bidang ini nyaris berdataset tunggal: sepuluh dari tiga belas studi dalam satu telaah kritis berasal dari silsilah EMSCAD (Ur Rahman, 2026†, pracetak; https://doi.org/10.5281/zenodo.23854290).

Skor yang dilaporkan sangat bergantung pada protokol. Fraud-F1 berkisar 0,82–0,90 pada protokol yang lebih bersih, misalnya 0,899 ± 0,007 pada split terdeduplikasi dengan tiga seed (Jobu et al., 2026; https://doi.org/10.1016/j.array.2026.101191). Di sisi lain ada klaim 0,93 (Taneja et al., 2025; https://doi.org/10.1007/s10791-025-09502-8) sampai 0,97–0,98 (Ahmed et al., 2026†; https://arxiv.org/abs/2609.21599). Pada ablasi Ahmed et al. sendiri, ADASYN saja menaikkan fraud-F1 dari 0,744 ke 0,981. Dugaan *oversampling* sebelum split adalah inferensi penelaah, belum dikonfirmasi dari kode.

Model leksikal berulang kali menyamai transformer. Pada kaskade Jobu et al., hanya sekitar 40% kenaikan berasal dari tahap DistilBERT, signifikan pada satu dari tiga seed. Model terbaik Naudé et al. (2023; https://doi.org/10.1007/s00146-022-01469-0) untuk tipe fraud adalah *gradient boosting* (F1 0,88).

Untuk LLM, DetoxBench melaporkan F1 zero-shot 0,29–0,66 pada tugas lowongan palsu dengan set uji seimbang (Chakraborty et al., 2024†; https://arxiv.org/abs/2409.06072). Model terawasi mengungguli LLM zero/few-shot pada iklan rekrutmen menipu (Zhou et al., 2026†; https://arxiv.org/abs/2605.25416). Lowongan palsu juga menjadi kategori tersulit bagi LLM pada Fraud-R1, yang mengukur ketahanan LLM terhadap bujukan penipuan dan bukan klasifikasi (Yang et al., 2025†; https://doi.org/10.18653/v1/2025.findings-acl.226).

**Yang belum.** Tidak ditemukan perbandingan ketat LLM, encoder, dan TF-IDF pada lowongan di bawah split terkendali-kebocoran. Dua karya yang mungkin memuatnya belum terbaca: Wang et al. (2026; https://doi.org/10.1177/10591478261457242) dan Q. Sun et al. (2026; https://doi.org/10.1016/j.jcrimjus.2026.102692). Evaluasi prospektif dan recall per subkelompok juga tidak ditemukan, begitu pula makalah deteksi job scam di jalur utama ACL/EMNLP/NAACL, KDD, WWW, atau USENIX Security/S&P/CCS.

### 2. Dataset dan kualitas data EMSCAD

**Yang mapan.** Penyusun EMSCAD sendiri mengakui adanya duplikat dan *label noise* yang tidak dikuantifikasi (Vidros et al., 2017). Dataset "baru" umumnya turunan EMSCAD.

- Domain *job scams* DIFrauD adalah EMSCAD yang dibersihkan dari tag HTML, deskripsi kosong, dan duplikat: 17.880 menjadi 14.295 baris, fraud 866 menjadi 599 (Boumber et al., 2024†; https://doi.org/10.63317/2e5tc2xp4j4f).
- Akram et al. (2024†; https://doi.org/10.1109/access.2024.3435670) menambahkan sekitar 30.000 lowongan Indeed AS dan 7.000 lowongan Pakistan yang seluruhnya dilabeli sah. Tidak ada fraud baru, dan label bercampur dengan sumber.
- Versi Arab dan Valencia adalah terjemahan (Sofy et al., 2023; https://doi.org/10.12720/jait.14.1.102-111; Martínez Murillo et al., 2026†; https://aclanthology.org/2026.nlpaics-1.1/).

Bukti *peer-reviewed* tentang kebocoran berasal dari Zeng et al. (2026†; https://doi.org/10.3390/info17111091), yang menggabungkan iklan dengan profil perusahaan ternormalisasi yang sama atau deskripsi identik menjadi 4.573 komponen. Dengan unit tingkat deskripsi, sekitar 75% iklan sah uji berbagi profil perusahaan dengan iklan latih; FPR naik dari 4,1% ke 15,8% dan recall fraud tampak 0,625 alih-alih 0,475. Makalah ini tidak membandingkan split acak dengan split terkelompok untuk detektor fraud lowongan.

Angka inflasi langsung hanya ada di sumber non-*peer-reviewed*:

- *Average precision* leksikal turun dari 0,87 ke 0,72 pada CV terkelompok per templat, dan 36% fraud uji punya salinan kampanye di data latih (Carpio Ángeles, 2026†; https://github.com/leocarpio16/fraudulent-job-postings-nlp).
- Sebanyak 46,8% fraud punya kembaran near-duplicate, dan DistilBERT berada di bawah TF-IDF pada split terkelompok (yugvyas, 2026†; https://github.com/yugvyas/veridyx).
- Pada EMSCAD ditambah 6.062 lowongan berbahasa Mandarin, fraud-F1 SVM 93,10 pada split acak versus 80,80 pada split klaster; dengan set uji tetap, selisihnya hanya 2,35 poin (Xiao et al., 2026†, arsip Zenodo yang manuskripnya belum ditemukan; https://doi.org/10.5281/zenodo.24492547).

Pilot searah: 15,4% baris berada dalam grup duplikat eksak, tanpa satu pun grup lintas label; rata-rata 39% fraud uji punya near-duplicate (cosine ≥ 0,9) di data latih; fraud-F1 turun dari 0,883 ke 0,704 pada split terkelompok dengan sebaran antar-seed yang lebar. Menurut telaah juri, efek bersih setelah kontrol ukuran data latih sekitar 0,08–0,14 F1. Templat metodenya tersedia di luar domain ini (Elangovan et al., 2021; https://doi.org/10.18653/v1/2021.eacl-main.113; Kapoor & Narayanan, 2023; https://doi.org/10.1016/j.patter.2023.100804).

**Yang belum.** Tidak ditemukan kuantifikasi terkendali yang *peer-reviewed* untuk TF-IDF dan encoder sekaligus (*purge* near-duplicate, kontrol ukuran, recall per *bucket* kemiripan); ini bersyarat pada teks penuh Jobu et al. dan manuskrip Xiao et al. Dataset iklan kerja ber-fraud nyata yang publik, natif, berlabel terverifikasi, dan lebih baru daripada EMSCAD juga tidak ditemukan. Dua pengecualian parsial: set Australia yang ketersediaannya belum terkonfirmasi (Mahbub et al., 2022; https://doi.org/10.1109/access.2022.3197225) dan korpus Vietnam dengan konstruk label berbeda (Nguyen et al., 2026; https://doi.org/10.1007/s00521-026-12153-5). Tingkat kontaminasi fraud pada korpus "sah" berskala besar tidak pernah diestimasi.

### 3. Counterfactual, contrast set, dan minimal-edit

**Yang mapan.** Paradigmanya sudah baku: data teraugmentasi kontrafaktual (Kaushik et al., 2020; https://doi.org/10.48550/arxiv.1909.12434), *contrast set* (Gardner et al., 2020; https://doi.org/10.18653/v1/2020.findings-emnlp.117), dan uji perilaku CheckList (Ribeiro et al., 2020; https://doi.org/10.18653/v1/2020.acl-main.442). Isi ketiganya dirangkum dari pengetahuan penelaah; hanya metadatanya diverifikasi. Uji fungsional dengan kasus kontras non-kebencian tersedia di HateCheck (Röttger et al., 2021; https://doi.org/10.18653/v1/2021.acl-long.4).

Manfaat augmentasi kontrafaktual tidak pasti: ada hasil negatif (Joshi & He, 2022; https://doi.org/10.18653/v1/2022.acl-long.256), ada hasil positif pada QA (Sachdeva et al., 2024; https://doi.org/10.18653/v1/2024.eacl-long.113), dan LLM sulit menjaga suntingan tetap minimal (Nguyen et al., 2024; https://doi.org/10.18653/v1/2024.findings-emnlp.870).

Di domain penipuan tetangga, desain berpasangan sudah terbit (lihat tabel). Audit penghapusan bukti juga ada: menghapus kalimat pembenar label hanya menurunkan keyakinan 0,019 lebih besar daripada menghapus kalimat acak (Zavrak, 2026; https://doi.org/10.1109/idap71869.2026.11728084).

**Tabel. Karya terdekat terhadap gagasan counterfactual/clone**

| Karya | Domain | Yang dilakukan | Mendahului gagasan? |
|---|---|---|---|
| Jiang et al. (2026), RFC-Bench; https://doi.org/10.18653/v1/2026.acl-long.492 | Berita keuangan | Pasangan teks asli dan terperturbasi; deteksi tanpa rujukan dan diagnosis berbasis perbandingan; LLM jauh lebih baik bila teks asli tersedia | Ya untuk desain. Versi lowongan menjadi transfer domain |
| Attanti & P (2026), Bharat-Scam-X, pracetak; https://doi.org/10.5281/zenodo.22867073 | Pesan scam, sembilan ragam bahasa India | 143 pasangan kontras suntingan-minimal; macro-F1 n-gram 0,942 turun ke 0,700; 50,7% imbauan keamanan asli ikut ditandai | Ya untuk temuan utama yang diharapkan. Pesan hasil konstruksi, bukan lowongan |
| Tuzhykov (2026), SITO, pracetak; https://arxiv.org/abs/2610.27178 | Teks berbahaya, termasuk rekrutmen *money mule* | 2.332 kasus sintetis; tiap kasus berbahaya dipasangkan dengan kontras tak-berbahaya; uji *over-flagging* | Ya untuk pasangan plus kontrol jinak. Sintetis, satu API |
| Li, Huang, & Park (2026)†, SCAMBENCH; https://doi.org/10.18653/2026.findings-emnlp.404 | Pesan scam, termasuk scam kerja | Anotasi rentang bukti; contoh sulit *cue-removed*; lima detektor LLM turun | Sebagian. Arahnya scam ke scam yang lebih halus, bukan sah ke scam |
| Zeng et al. (2026)† | Phishing; EMSCAD sebagai korpus bantu | Menempelkan kata-kata bernuansa sah (*good-word append*) menurunkan recall TF-IDF dari 0,828 ke 0,123 | Tidak. Label dipertahankan dan sasarannya email scam universitas |
| Park et al. (2017)†; https://doi.org/10.1007/978-3-662-54970-4_1 | Iklan sewa Craigslist | 22.852 iklan klon lintas situs, mayoritas sah; 2.675 mencurigakan (selisih harga ≥ $300); 85 scam terkonfirmasi lewat korespondensi email | Ya untuk bentuk tugas klon berbasis rujukan. Label tidak dapat ditetapkan dari pasangan teks saja |
| Thivaios et al. (2026); https://doi.org/10.3390/info17030233; Engelbach et al. (2024); https://doi.org/10.13053/cys-28-4-5306 | Deduplikasi lowongan | Near-duplicate sebagai masalah kualitas data; LLM menilai perbedaan antarpasangan | Tidak. Duplikat dianggap jinak |
| Spengler et al. (2025)†, proyek kuliah; https://teamnoname2-0.github.io/csci5541finalprojwebsite | Lowongan (turunan EMSCAD) | Varian yang mempertahankan label (status remote, gaji, visa) untuk uji stabilitas; hampir tanpa pergeseran prediksi | Sebagian. Bukan suntingan pembalik label |
| agnialf (2026)†, kartu dataset; https://huggingface.co/datasets/agnialf/Internship-Job-Scam-Dataset | Lowongan (turunan EMSCAD) | 900 baris; kelas "suspicious" berupa lowongan sah yang disisipi *red flag* dengan aturan tak terdokumentasi | Sebagian. Tanpa evaluasi dan dokumentasi |
| Kolhe et al. (2026), venue bertingkat rendah; https://doi.org/10.64388/ire1724589 | Lowongan | Menyatakan bahwa salinan kata demi kata dengan email kontak yang diganti tidak terdeteksi model teks; modul cek halaman karier belum dievaluasi | Ya untuk rumusan masalah, tidak untuk evaluasi |

**Yang belum.** Tidak ditemukan *contrast set* lowongan kerja dengan suntingan pembalik label arah sah ke scam yang dilengkapi kontrol mirip-tapi-sah. Tidak ditemukan pula uji apakah encoder atau LLM bereaksi terhadap konten scam yang disisipkan. Pilot hanya menguji TF-IDF: menambahkan kalimat biaya, pindah ke aplikasi pesan, atau permintaan data bank/identitas ke 200 lowongan sah membalik 0 dari 200 prediksi untuk masing-masing; kalimat uang-mudah dan gabungan keempatnya membalik 1 dari 200.

### 4. Fenomena nyata kloning dan impersonasi lowongan

**Yang mapan.** Modusnya didokumentasikan sumber primer secara kualitatif. FBI IC3 (2022†; https://www.ic3.gov/PSA/2022/PSA220201) menyatakan pelaku "replicate legitimate job postings, alter the contact information" lalu memasangnya di situs lain. FTC menyebut iklan lama pemberi kerja asli diambil dan "diubah" (de las Heras, 2023†; https://consumer.ftc.gov/consumer-alerts/2023/05/scammers-are-hijacking-job-ads-heres-how-spot-fakes). Unsur yang diubah, bila disebut, umumnya di luar badan teks:

- domain mirip untuk tautan lamaran (FBI IC3, 2020†; https://www.ic3.gov/PSA/2020/PSA200121);
- kanal kontak yang dipindah ke email atau WhatsApp, serta permintaan identitas dan data bank setelah melamar (Ramsey, 2023†; https://www.which.co.uk/news/article/job-scams-fraudsters-are-posing-as-employers-and-recruiters-on-indeed-and-linkedin-a7NNv8L84n97).

Platform menangani impersonasi lewat verifikasi identitas pemasang dan email korporat, bukan klasifikasi teks (Jain et al., 2021†; https://www.linkedin.com/blog/engineering/hiring/secure-and-trusted-jobs-ecosystem).

Data prevalensi terbaik justru menunjuk ke arah lain. *Task scam* lewat pesan mencapai 38,8% sampel laporan job scam pada paruh pertama 2024, naik dari 0,6% pada 2021, dan kerugian terlapor naik dari $90 juta (2020) ke $286 juta (2023) (FTC, 2024†; https://www.ftc.gov/news-events/data-visualizations/data-spotlight/2024/12/paying-get-paid-gamified-job-scams-drive-record-losses).

Di sisi akademik, "corporate identity theft" muncul sebagai kelas tipe fraud (Naudé et al., 2023). Sintesis kriminologi terbaru hanya memuat 16 artikel, dan tipologinya belum terbaca (A. Sun et al., 2026; https://doi.org/10.1007/s12117-026-09598-4). Preseden terukur terdekat berasal dari iklan sewa (Park et al., 2017).

**Seberapa baik terdokumentasi.** Keberadaan modus klon terdokumentasi oleh dua lembaga, masing-masing dalam satu kalimat; prevalensinya tidak. Sifat "minimal" suntingannya adalah inferensi, bukan besaran terukur. Pilot menemukan hanya 10 dari 866 fraud EMSCAD yang punya tetangga sah pada cosine ≥ 0,8 (3 pada ≥ 0,9). Pada pasangan itu teks nyaris sama, sedangkan profil perusahaan kosong, logo hilang, atau lokasi berpindah; sebagian mungkin *label noise*.

**Yang belum.** Belum ada estimasi pangsa lowongan palsu yang merupakan salinan, ukuran suntingan, korpus pasangan asli–klon, evaluasi detektor pada klon, maupun verifikasi berbasis rujukan untuk lowongan. Paradigma terakhir sudah matang untuk halaman phishing (Li et al., 2024; https://arxiv.org/abs/2403.02253) dan merek di media sosial (Acharya et al., 2024; https://doi.org/10.60882/cispa.27118623).

### 5. Robustness adversarial dan scam buatan LLM

**Yang mapan (domain tetangga).** Penggayaan ulang oleh LLM menurunkan F1 detektor berita palsu sampai 38% (Wu et al., 2024; https://doi.org/10.1145/3637528.3671977). Pada phishing, F1 lintas-generator turun 28 poin pada ambang 0,5 sementara AUC tetap di atas 0,96, sehingga masalahnya kalibrasi ambang (Gutierrez et al., 2026; https://doi.org/10.3389/fdata.2026.1883452). Efeknya tidak seragam: phishing buatan GPT-3.5 terdeteksi dengan recall 99,8% karena prompt memperkuat isyarat klasik (Bibi et al., 2026; https://doi.org/10.1007/s44443-026-01351-9).

**Khusus rekrutmen.** Scam rekrutmen yang ditulis ulang GPT-4 menurunkan detektor LLM 4–6 poin, pada 126 butir adversarial di tiga kategori (Chang et al., 2024†; https://doi.org/10.1109/bigdata62323.2024.10825256). SCAMBENCH (menurut abstraknya) dan Fraud-R1 juga hanya menguji LLM. Satu repositori publik melaporkan recall TF-IDF+LR turun dari 85,55% ke 60,69% setelah fraud uji ditulis ulang LLM, dan recall model metadata turun dari 84,97% ke 30,06% setelah *flag* metadata dipalsukan; LLM dan prompt tidak dinyatakan, satu seed (Sanjeevs239, n.d.†; https://github.com/Sanjeevs239/fake-job-detection-ml). Augmentasi data palsu sintetis dilaporkan menimbulkan pola semu (Jonathan et al., 2025; https://doi.org/10.1109/icitcom66635.2025.11265659).

**Yang belum.** Tidak ditemukan studi *peer-reviewed* yang menerapkan serangan teks standar atau penulisan ulang LLM pada klasifikator lowongan berbasis encoder atau TF-IDF. Tidak ditemukan pula augmentasi dengan lowongan palsu tulisan LLM di bawah kontrol kebocoran, analisis lintas-generator, studi pada manusia, atau kajian apakah "ditulis AI" sahih sebagai sinyal fraud. Kesimpulan ini bersandar pada sekitar 60 kueri.

### 6. Shortcut learning, generalisasi lintas-dataset, dan drift

**Yang mapan.** Fitur dominan pada EMSCAD adalah keberadaan logo dan profil perusahaan (Alghamdi & Alharby, 2019; https://doi.org/10.4236/jis.2019.103009; Prasetiyo et al., 2026; https://doi.org/10.52465/joiser.v4i2.91; Liu & Xia, 2026, pracetak; https://doi.org/10.5281/zenodo.20951846) serta fitur "informasi hilang" (Chiraratanasopha & Chay-intr, 2022; https://doi.org/10.55003/cast.2022.06.22.008). Fraud juga terkonsentrasi pada industri minyak-gas dan negara bagian Texas (Gong et al., 2025†; https://doi.org/10.1080/0735648X.2024.2448804). Semuanya dilaporkan sebagai fitur berguna, bukan diuji sebagai shortcut. Pilot memberi gambaran campuran: tingkat fraud 17,7% bila profil kosong versus 1,9% bila terisi, tetapi model metadata saja hanya mencapai F1 0,26–0,41.

"Validasi lintas-dataset" yang ada tidak independen, karena korpus keduanya (DIFrauD, terjemahan, gabungan sumber) bersilsilah EMSCAD; bagaimana Jobu et al. menangani tumpang-tindih itu belum terbaca. Format auditnya sudah terbit untuk tugas saudara: transfer lintas-korpus dan pergeseran prevalensi pada phishing (Bhuiyan & Bhuiyan, 2026; https://doi.org/10.3390/bdcc10070211), homogenitas struktural benchmark berita palsu (Calvo & Laureano, 2026; https://doi.org/10.63317/4ka6fv4hbw9z), dan memorisasi skenario pada phishing SMS dan suara (Kim & Bak, 2026; https://doi.org/10.1145/3799682.3840763). Untuk drift, F1 klasifikator penipuan kencan turun lebih dari 0,2 pada data berjangka lebih dari enam tahun (Bullock & Edwards, 2023; https://doi.org/10.5220/0011689000003405).

**Yang belum.** Untuk lowongan tidak ditemukan uji input parsial atau intervensi isyarat yang *peer-reviewed*, transfer ke korpus independen, evaluasi temporal, maupun recall per irisan. EMSCAD tidak memiliki cap waktu. Klaim bahwa `job_id` berurutan kronologis berasal dari Gong et al. dan belum diverifikasi.

### 7. Arah alternatif

- **Rationale dan red flag.** Anotasi taktik persuasi dan rentang bukti tersedia untuk pesan scam (Ma et al., 2025; https://doi.org/10.18653/v1/2025.findings-emnlp.675; Li, Huang, & Park, 2026), dan supervisi rentang bukti dengan objektif konsistensi sudah ada (Kim & Bak, 2026). Untuk lowongan, Wang et al. (2026) memakai fitur hasil ekstraksi ChatGPT berbasis teori penipuan. Korpus lowongan papan kerja dengan rentang bukti beranotasi manusia tidak ditemukan; Nguyen et al. (2026) mungkin merupakan kontra-contoh dan belum terbaca.
- **Verifikasi berbasis rujukan.** Yang ada baru tingkat fitur: validasi fakta dengan *knowledge graph* pada data proprietary (Goyal et al., 2021, isi dari cuplikan pencarian; https://doi.org/10.1007/978-3-030-82147-0_50) dan pencocokan registri perusahaan (Mahbub et al., 2022). Klon perusahaan asli lolos pemeriksaan registri, dan EMSCAD teranonimkan, sehingga arah ini terhalang data.
- **PU dan anomali.** Tidak ditemukan makalah yang memperlakukan label "sah" EMSCAD sebagai tak-berlabel atau ber-*noise* (empat kueri).
- **Selective prediction.** Kaskade terkalibrasi dengan *routing* ke manusia sudah ada (Jobu et al., 2026); prediksi konformal dan cakupan per subkelompok tidak ditemukan.
- **Multimodal.** Hanya satu studi: 464 kasus terverifikasi lembaga amal, ROC-AUC 0,87–0,97, bersandar pada kualitas tulisan (Siraj et al., 2026, pracetak; https://arxiv.org/abs/2609.20336).
- **Percakapan multi-tahap.** Karakterisasinya kuat: lebih dari 29.000 pesan dari 1.900 lebih pelaku, dengan pemakaian ulang templat yang luas (Pitumpe & Rahmati, 2026, pracetak; https://arxiv.org/abs/2602.24223), dan 11.573 percakapan bertahap (W. Sun et al., 2026†; https://arxiv.org/abs/2605.12243). Data ini hanya memuat scam, tanpa padanan pesan perekrut sah.
- **Lintas-bahasa.** Transfer zero-shot sudah diuji, tetapi pada EMSCAD terjemahan (Martínez Murillo et al., 2026).

### 8. Konteks Indonesia dan Asia Tenggara

**Yang mapan.** Karya komputasional berpenulis Indonesia terbagi dua. Kelompok pertama memakai EMSCAD berbahasa Inggris (Sabita et al., 2021; https://doi.org/10.30873/ji.v21i1.2865; Rofik et al., 2024; https://doi.org/10.30812/matrik.v23i2.3566; Fahrezy et al., 2026; https://doi.org/10.36040/jati.v10i6.22100). Kelompok kedua memakai set berbahasa Indonesia beberapa ratus butir dengan label lemah:

- 249 pesan, yaitu 125 hoaks dari pemeriksa fakta dan 124 non-hoaks dari LinkedIn, sehingga label bercampur dengan sumber (Sikettang et al., 2026; https://doi.org/10.56211/sudo.v5i4.2071);
- label heuristik buatan penulis (Khoiri et al., 2026; https://doi.org/10.35316/.v11i1.8485);
- 324 unggahan Facebook dengan OCR dan IndoBERT (Nursyifa, 2026, skripsi; https://digilib.uinsgd.ac.id/141183/).

Perbandingan TF-IDF versus IndoBERT dengan split *group-disjoint* dan bootstrap sudah terbit untuk narasi penipuan UMKM; selisihnya hanya 0,0149 Macro-F1 (Mukti, 2026; https://doi.org/10.30871/jaic.v10i5.13801).

Bahan mentah yang publik adalah arsip cek fakta Mafindo: 22.712 rekaman sampai September 2024, dan saringan regex penelaah menemukan 254 cek fakta lowongan (Fabricated 104, Impostor 84) dengan median narasi 52 kata (UMN Cybersecurity Laboratory, 2024†; https://huggingface.co/datasets/umn-cyber/mafindo-2024). Tag lisensinya berasal dari pengunggah, bukan Mafindo. Satu proyek abu-abu menguji detektor terlatih EMSCAD pada 12 lowongan tulisan penulisnya sendiri (ravenws, n.d.†; https://github.com/ravenws/cekloker).

Di kawasan, korpus natif terbesar memuat 12.054 lowongan Vietnam beranotasi manual (kelas CLEAN/WARNING/SEEDING), yang isinya hanya diketahui dari README (Nguyen et al., 2026). Karya Malaysia memakai EMSCAD (Mohd Hanif et al., 2024; https://doi.org/10.6007/ijarbss/v14-i1/20532). Modus yang dilaporkan di Indonesia dan kawasan berbeda dari isi EMSCAD: *task scam* "like dan follow" (Pranchastika & Gusnita, 2024; https://doi.org/10.38035/dijemss.v5i4.2624) dan tawaran kerja terampil menuju kompleks scam (Luong, 2025; https://doi.org/10.1057/s41599-025-05605-1).

**Yang belum.** Tidak ditemukan dataset lowongan palsu berbahasa Indonesia yang publik dan berlabel terverifikasi, uji transfer dari EMSCAD ke lowongan Indonesia, maupun pemasangan lowongan palsu dengan lowongan atau perusahaan asli yang ditirunya. Dataset atau makalah untuk bahasa Melayu, Filipina, dan Thai juga tidak ditemukan. Karena Garuda, SINTA, dan Kaggle tidak ditelusuri, ketiadaan ini belum konklusif.

## Research Gap yang Teridentifikasi

Skala kekuatan bukti: **kuat** = didukung sumber primer yang dibaca langsung atau direproduksi pilot; **sedang** = beberapa sudut penelusuran sepakat, tetapi ada karya kunci yang belum terbaca; **lemah** = hanya ketiadaan hasil pencarian dari sedikit kueri.

1. **Evaluasi lintas-dataset yang benar-benar independen belum ada.** Hampir semua "dataset kedua" bersilsilah EMSCAD atau mencampur label dengan sumber. Bukti kuat untuk silsilah (kartu DIFrauD dan bagian dataset Akram et al. dibaca langsung); sedang untuk ketiadaan studi transfer.
2. **Kuantifikasi terkendali efek protokol pada EMSCAD belum terbit secara *peer-reviewed*.** Cakupannya: kebocoran near-duplicate, urutan *resampling*, dan perata-rataan metrik, untuk TF-IDF dan encoder sekaligus. Arah efek kebocoran kuat (pilot, dua proyek publik, arsip Xiao et al., dan Zeng et al.); ketiadaan versi *peer-reviewed* sedang, bersyarat pada Jobu et al. dan Xiao et al.
3. **Prevalensi dan ukuran suntingan lowongan klon tidak terukur, dan tidak ada korpus pasangan asli–klon.** EMSCAD tidak dapat menguji hipotesis ini (10 dari 866). Bukti kuat untuk "terdokumentasi tetapi tidak terkuantifikasi"; ketiadaan korpus sedang.
4. **Belum ada *contrast set* lowongan dengan suntingan pembalik label dan kontrol jinak, dan belum ada uji encoder atau LLM terhadap konten scam sisipan.** Bukti sedang: beberapa sudut sepakat, tetapi seluruhnya bertumpu pada ketiadaan hasil pencarian, dan artefak abu-abu serupa sudah ada.
5. **Deteksi berbasis rujukan belum dievaluasi untuk lowongan.** Verifikasi terhadap halaman karier baru berupa saran regulator dan usulan tanpa evaluasi. Bukti sedang.
6. **Belum ada pengukuran tervalidasi manusia tentang seberapa besar fraud EMSCAD dapat dikenali dari teks, dan belum ada anotasi rentang bukti untuk lowongan papan kerja.** Bukti sedang; Jobu et al., Naudé et al., dan Nguyen et al. belum terbaca penuh.
7. **Robustness klasifikator lowongan terhadap serangan teks dan penulisan ulang LLM belum diuji secara *peer-reviewed*.** Bukti sedang (sekitar 60 kueri). Untuk studi pada manusia dan deteksi lowongan tulisan AI, bukti lemah.
8. **Shortcut logo dan profil hanya dilaporkan sebagai *feature importance*; recall per subkelompok tidak dilaporkan.** Bukti sedang untuk uji shortcut; lemah untuk subkelompok, karena tidak ada kueri khusus.
9. **Evaluasi temporal dan drift untuk lowongan tidak ada.** Penyebab strukturalnya, yakni EMSCAD tanpa cap waktu dan tanpa dataset kedua, berbukti kuat; ketiadaan studinya sedang.
10. **Perbandingan ketat LLM dengan encoder dan TF-IDF pada lowongan di bawah split terkendali belum ditemukan.** Detektor RAG dengan evaluasi kuantitatif juga tidak ditemukan. Bukti sedang ke lemah; Q. Sun et al. dan Wang et al. belum terbaca.
11. **Dataset lowongan palsu berbahasa Indonesia yang publik dan berlabel terverifikasi tidak ditemukan.** Karya yang ada kecil dan terkonfundasi sumber, dan transfer lintas-pasar belum diuji. Bukti sedang (beberapa sudut sepakat, Hugging Face ditelusuri langsung), melemah karena Garuda, SINTA, dan Kaggle tidak ditelusuri.
12. **Ada ketidakcocokan kanal.** Riset deteksi menyasar iklan papan kerja, sedangkan pertumbuhan laporan terjadi pada *task scam* lewat pesan; korpus yang memasangkan pesan scam kerja dengan pesan perekrut sah tidak ditemukan. Bukti kuat untuk pergeseran kanal (FTC dibaca langsung); sedang untuk ketiadaan korpus.
13. **Formulasi alternatif belum digarap untuk job scam.** Ini mencakup PU atau *label-noise learning*, prediksi konformal dengan cakupan per subkelompok, dan multimodal berbasis VLM atau ketahanan OCR. Bukti lemah (dua sampai lima kueri per arah).
