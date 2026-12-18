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

Catatan:

- Path di bawah `/tmp/claude-0/...` merujuk ke ruang kerja sementara sesi riset. Folder itu tidak disimpan dan tidak dapat diakses dari repositori.
- Pernyataan di sini adalah klaim agen. Pernyataan yang dipakai sebagai bukti di laporan revisi diperiksa ulang atau ditandai tingkat aksesnya.
- Ringkasan agen R2, R3 dan R5 ditulis sebelum review R4. Bila bertentangan dengan `research/phase0/results/replication_report.md`, yang berlaku adalah laporan R4 (mis. hitungan R3 80/9/10, bukan 81/8/10; EQUALISED bukan kontrol tambahan).
