# Receipts

Written by `flylight-mcfo` (submodule `flylight-mcfo/`) for every run of a config in `../configs/`, one
folder per stage:

| Folder | Stage | TSV rows |
|---|---|---|
| `choosing/` | `select` | one per candidate line: status (selected, over_limit, excluded, no_match, no_voxel_size, no_mcfo, not_found), reason, release, image id, slide code, sex, area, objective, alignment, channel_spec, voxel size, S3 key, bytes |
| `downloaded/` | `download` | one per line: status (ok, exists, failed, partly), image ids, file count, bytes, local paths, S3 keys |
| `converted/` | `convert` | one per volume: status, format, bits, normalization, shape, source / output voxel size, files, bytes, output paths |

Files are `<name>_<YYYYmmdd-HHMMSS>.tsv` with a `.yaml` of the same stem holding the resolved config, the
counts, the runtime and the tool version. `download` and `convert` use the newest choosing receipt of the
run's `name` unless `--receipt` names one. Keep them in git: they are the record of how each dataset was built.
