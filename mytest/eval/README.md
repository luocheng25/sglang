# DeepSeek-V4.1-Flash evaluation on MI325X (SGLang)

| Document | Content |
| --- | --- |
| [dsv4.1-flash-evaluation-guide.md](dsv4.1-flash-evaluation-guide.md) | Environment setup, accuracy check, performance benchmark, pure prefill / decode, DSpark |
| [dsv4.1-flash-mi325x-performance-1209.md](dsv4.1-flash-mi325x-performance-1209.md) | Reference results: test conditions, accuracy, performance tables |

| Path | Content |
| --- | --- |
| `setup/` | `setup_env.sh`, `verify_env.sh`, patches for SGLang / AITER, launchers installed to `/opt/scripts` |
| `*.sh`, `*.py` | Server launcher, data generation, accuracy checks, benchmark scripts |
| `pd_split/` | Pure prefill / pure decode benchmark scripts |
| [NOTICE](NOTICE) | Upstream licenses of the patched projects (this folder: Apache License 2.0, see the repository [LICENSE](../LICENSE)) |
