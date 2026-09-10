# Setup

This repo depends on three external repos/forks that are not vendored here. Before running
anything, clone them from my Github and create the following symlinks.

## 1. Jessica_fetcher

Clone (or point to your existing clone of) `Jessica_fetcher`, then link it into
`data_pipelines/`:

```bash
ln -s /path/to/Jessica_fetcher /leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/Jessica_fetcher
```

## 2. savanna (fork)

Clone my fork of `savanna` (origin = my fork, upstream = Zymrael/savanna), then link it as
`savanna_repo` inside `data_pipelines/savanna/`:

```bash
ln -s /path/to/savanna /leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/savanna/savanna_repo
```

## 3. DS-Analyzer (fork)

Clone my fork of `DS-Analyzer` (Microsoft's data-stall profiling tool), then link it into
`utils/`:

```bash
ln -s /path/to/DS-Analyzer /leonardo/home/userexternal/tducci00/DL_BENCHMARK/utils/DS-Analyzer
```

## Verify

```bash
ls -la data_pipelines/Jessica_fetcher data_pipelines/savanna/savanna_repo utils/DS-Analyzer
```

Each should resolve to a real directory, not report "No such file or directory".
