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

Catatan:

- Path di bawah `/tmp/claude-0/...` merujuk ke ruang kerja sementara sesi riset. Folder itu tidak disimpan dan tidak dapat diakses dari repositori.
- Pernyataan di sini adalah klaim agen. Pernyataan yang dipakai sebagai bukti di laporan revisi diperiksa ulang atau ditandai tingkat aksesnya.
- Rekaman `synth_*` dan `panel_*` adalah keluaran workflow sintesis G0. Butir yang dinyatakan "unresolved" oleh kritikus ditangani sesudahnya oleh orkestrator; statusnya dicatat di `../../daftar-perubahan.md` dan `../../laporan-revisi-g0.md`.
- Ringkasan agen R2, R3 dan R5 ditulis sebelum review R4. Bila bertentangan dengan `research/phase0/results/replication_report.md`, yang berlaku adalah laporan R4 (mis. hitungan R3 80/9/10, bukan 81/8/10; EQUALISED bukan kontrol tambahan).
