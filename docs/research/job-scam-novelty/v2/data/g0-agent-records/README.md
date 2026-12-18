# Rekaman mentah agen Fase 0 (G0)

Berkas JSON di folder ini adalah keluaran terstruktur apa adanya dari agen-agen Fase 0, diambil dari jurnal workflow tanpa penyuntingan. Fungsinya jejak audit, bukan laporan.

| Berkas | Isi |
|---|---|
| `read_*.json` | Pembacaan sumber primer satu karya: tingkat akses, metodologi, anotasi, deduplikasi/split, hasil, kutipan verbatim, putusan pre-emption per klaim C1–C5 |
| `hunt_*.json` | Perburuan prior-art adversarial: kueri, sumber yang gagal dijangkau, temuan, kesimpulan |
| `inventory-audit.json` | Audit inventaris literatur (selisih 286/284, deduplikasi, verifikasi ulang, sampel) |
| `repro_R1-harness-pilot.json` | Laporan reproduksi pilot EMSCAD (harness di `research/phase0/`) |

Catatan:

- Path di bawah `/tmp/claude-0/...` merujuk ke ruang kerja sementara sesi riset. Folder itu tidak disimpan dan tidak dapat diakses dari repositori.
- Pernyataan di sini adalah klaim agen. Pernyataan yang dipakai sebagai bukti di laporan revisi diperiksa ulang atau ditandai tingkat aksesnya.
