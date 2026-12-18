# Rekaman mentah agen Fase 0 (G0)

Berkas JSON di folder ini adalah keluaran terstruktur apa adanya dari agen-agen Fase 0, diambil dari jurnal workflow tanpa penyuntingan. Fungsinya jejak audit, bukan laporan.

| Berkas | Isi |
|---|---|
| `read_*.json` | Pembacaan sumber primer satu karya: tingkat akses, metodologi, anotasi, deduplikasi/split, hasil, kutipan verbatim, putusan pre-emption per klaim C1–C5 |
| `hunt_*.json` | Perburuan prior-art adversarial: kueri, sumber yang gagal dijangkau, temuan, kesimpulan |
| `inventory-audit.json` | Audit inventaris literatur (selisih 286/284, deduplikasi, verifikasi ulang, sampel) |
| `repro_R1-harness-pilot.json` | Laporan reproduksi pilot EMSCAD (harness di `research/phase0/`) |
| `residual_A.json`, `residual_B.json` | Perburuan prior-art residual (Jobu tesis BRAC, paket replikasi Sun, repo grey baru, Shi 2021) |
| `matrix-build.json` | Ringkasan agen penyusun `matriks-prior-art.csv/.md` |
| `repro_R2-controlled-linear.json` | Eksperimen linear terkendali FULL / EXACT-DEDUP / CONTROL / PURGED (klaim C1) |
| `repro_R3-reviewer-probes.json` | Rekonstruksi 99 angka probe reviewer v1 (hitungan awal 81/8/10; dikoreksi R4 menjadi 80/9/10) |
| `repro_R5-naude-types.json` | Pemetaan tipe fraud Naudé et al. (2023) ke EMSCAD dan analisis eksploratif tipe × paparan |
| `review_R4-replication.json` | Replikasi clean-room, implementasi independen, probe NEXT-NEAREST, review kode dan statistik |
| `synth_addendum-batch1.json`, `synth_addendum-batch2.json` | Ringkasan agen verifikasi bibliografis adendum inventaris bagian 1–2 (data verifikasinya di `../inventory-addendum-g0-part1.json`, `part2.json`) |
| `synth_construct-statistics.json` | Agen revisi konstruk dan statistik: putusan R-a sampai R-f, klaim/hipotesis revisi, hasil simulasi daya R6 (`research/phase0/src/40_power_sim.py`) |
| `panel_prior-art-killer.json`, `panel_significance.json`, `panel_validity-feasibility-statistics.json`, `panel_steelman-pivots.json` | Panel adversarial empat lensa: putusan per klaim, tantangan atas asumsi F1–F6, rekomendasi keputusan, *pivot*, log penelusuran. Karya baru temuan lensa *prior-art killer* diverifikasi dan dicatat di `../inventory-addendum-g0-part3.json` (P01–P24) |
| `synth_judge.json` | Hakim G0: penilaian G1–G6, keputusan per komponen, kriteria keluar G0b, perbedaan pendapat; teks lengkap di `../../keputusan-g0.md` |
| `synth_writer.json` | Penulis dokumen v2 (README, laporan revisi, hasil reproduksi, daftar perubahan) |
| `synth_critic.json` | Kritikus akhir: pemeriksaan angka, sitasi, tautan, konsistensi keputusan; perbaikan yang diterapkan dan butir yang belum terselesaikan |
| `verify_new-prior-art.json` | Verifikasi ulang independen P01–P24, N33 dan N34 terhadap Crossref, OpenAlex, arXiv, DataCite dan ACL Anthology (GitHub lewat `git ls-remote` dan *clone* dangkal): keberadaan, data bibliografis, dan apakah klaim yang diatribusikan v2 didukung sumbernya |
| `verify_eponyms-sample.json` | Verifikasi eponim metode statistik yang dipakai tanpa entri inventaris (menjadi `../inventory-addendum-g0-part4.json`, M01–M14) dan sampel sistematis 15 karya adendum bagian 1–2 |
| `verify_adversary-NO-GO.json` | Peninjau adversarial yang mencari alasan NO-GO: putusan per kriteria, apakah REVISE dipakai untuk menghindari NO-GO, argumen terkuat, kesalahan yang ditemukan |
| `verify_adversary-against-harshness.json` | Peninjau adversarial yang menguji apakah keputusan terlalu keras: struktur yang sama dengan rekaman NO-GO |
| `verify_statistics-code.json` | Audit statistik dan kode `research/phase0/src/40_power_sim.py`: angka yang diperiksa, temuan, tinjauan kode |
| `verify_meta-judge.json` | Hakim meta atas kelima rekaman verifikasi: putusan per kriteria, `decision_stands`, `final_verdict`, perubahan wajib (`required_changes`), temuan yang ditolak, perbedaan pendapat yang tersisa |
| `apply_editor-KEP.json`, `apply_editor-reports.json` | Dua penyunting yang menerapkan perubahan wajib hakim meta: satu ke `../../keputusan-g0.md`, satu ke laporan, daftar perubahan, README, hasil reproduksi, REV dan README rekaman ini. Per butir RC: status `applied` / `adapted` / `not_applicable`, alasan adaptasi, angka yang dikutip |
| `apply_critic-round1.json` | Kritikus putaran 1 atas hasil penyuntingan: cakupan RC00–RC27 dan D1–D7, pemeriksaan angka, konsistensi keputusan, temuan per tingkat (`must_fix` / `should_fix` / `nit`) |
| `apply_critic-round2-fidelity.json`, `apply_critic-round2-logic.json` | Kritikus putaran 2, atas hasil perbaikan putaran 1, dengan dua lensa: kesetiaan angka, sha256, sitasi dan deskripsi commit terhadap sumber yang di-*commit*; logika keputusan dan aturan keluar |
| `apply_fixer-round1.json` … `apply_fixer-round5.json` | Agen perbaikan putaran 1–5: per temuan, diterima atau ditolak (dengan alasan), teks lama dan baru, berkas yang disunting. Putaran 5 menerapkan keputusan orkestrator D-A sampai D-D |
| `apply_recheck-round2.json` … `apply_recheck-round6.json` | Pemeriksaan ulang setelah putaran perbaikan 2–5 dan setelah penyuntingan manual orkestrator putaran 6. Sejak putaran 4 memuat penelusuran skenario aturan keluar (`scenarios`) terhadap KEP §6 dan cerminnya |
| `apply_verify-round7-*.json` … `apply_verify-round9-*.json` | Verifikasi putaran 7–9 atas penyuntingan manual orkestrator, masing-masing dengan lensa `fidelity` (cermin lawan KEP, angka, Markdown) dan `logic` (penelusuran skenario aturan keluar) |
| `apply_regression-round10.json` | Pemeriksaan regresi sempit atas kalimat yang diubah di putaran 10: kontradiksi dengan KEP §6, kejelasan, angka, Markdown. Temuannya diterapkan di putaran 11 (KEP §11.7) |

Catatan:

- Path di bawah `/tmp/claude-0/...` merujuk ke ruang kerja sementara sesi riset. Folder itu tidak disimpan dan tidak dapat diakses dari repositori.
- Pernyataan di sini adalah klaim agen. Pernyataan yang dipakai sebagai bukti di laporan revisi diperiksa ulang atau ditandai tingkat aksesnya.
- Rekaman `synth_*` dan `panel_*` adalah keluaran workflow sintesis G0. Butir yang dinyatakan "unresolved" oleh kritikus ditangani sesudahnya oleh orkestrator; statusnya dicatat di `../../daftar-perubahan.md` dan `../../laporan-revisi-g0.md`.
- Rekaman `verify_*` adalah keluaran mentah alur kerja verifikasi adversarial independen pasca-keputusan (2026-12-18), di-*commit* tanpa penyuntingan. Perubahan wajib hakim meta (`verify_meta-judge.json` `required_changes`) diterapkan dengan penyesuaian yang dicatat di `../../keputusan-g0.md` §11; ringkasannya di `../../laporan-revisi-g0.md` §9.5 dan `../../daftar-perubahan.md` bagian H. Angka yang diturunkan agen verifikasi tanpa skrip yang di-*commit* tidak dipakai sebagai bukti; angka daya diganti `research/phase0/results/power_addendum.json`.
- Rekaman `apply_*` adalah keluaran mentah alur kerja penerapan perubahan wajib hakim meta dan verifikasinya (2026-12-18), di-*commit* tanpa penyuntingan. Putaran 1–5 disunting oleh agen perbaikan (`apply_fixer-*`); putaran 6–11 disunting manual oleh orkestrator, dan keputusannya dicatat di `../../keputusan-g0.md` §11.7. Perbaikan putaran 11 tidak diverifikasi ulang oleh agen; yang dijalankan sesudahnya hanya pemeriksaan deterministik (tabel, penanda tebal, MANIFEST, *builder*, diff v1). Temuan yang ditolak atau diadaptasi beralasan di rekaman agen perbaikan atau di §11.7. Rekaman ini berbahasa Inggris dan merujuk ke cadangan berkas di ruang kerja sementara (`bak_r6` dan seterusnya) yang tidak disimpan.
- Ringkasan agen R2, R3 dan R5 ditulis sebelum review R4. Bila bertentangan dengan `research/phase0/results/replication_report.md`, yang berlaku adalah laporan R4 (mis. hitungan R3 80/9/10, bukan 81/8/10; EQUALISED bukan kontrol tambahan).
