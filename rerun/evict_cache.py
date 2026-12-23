#!/usr/bin/env python3
"""
evict_cache.py - toglie i file del dataset dalla page cache del nodo, senza root.

Usa posix_fadvise(POSIX_FADV_DONTNEED), che qualunque utente puo' chiamare sui file
che riesce ad aprire in lettura. Poi verifica con mincore() quante pagine di ogni
file sono ancora in RAM, e stampa un riepilogo da tenere nei log del job.

Uso:
    python evict_cache.py [--check-only] [--lustre] PATH [PATH ...]

    PATH            file o cartelle (le cartelle sono visitate ricorsivamente);
                    i glob li espande la shell, es. /data/HG001_text_*
    --check-only    non toglie nulla, misura solo quanto e' in cache
                    (da usare dopo la run, per confermare che la warm parte calda)
    --lustre        prova anche `lfs ladvise -a dontneed` per la cache dei server
                    Lustre (OSS); se il comando non c'e' o fallisce, avvisa e continua
    --max-resident  soglia in % oltre la quale lo script esce con errore (default 1.0);
                    utile per fermare il job se l'eviction non ha funzionato

Exit code: 0 se tutti i file sono sotto la soglia (o con --check-only), 1 altrimenti.
"""
import argparse
import ctypes
import ctypes.util
import mmap
import os
import shutil
import subprocess
import sys

PAGE = os.sysconf("SC_PAGE_SIZE")
_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
_libc.mincore.restype = ctypes.c_int
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                       ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.munmap.restype = ctypes.c_int


def iter_files(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in sorted(files):
                    yield os.path.join(root, f)
        elif os.path.isfile(p):
            yield p
        else:
            print(f"[evict] ATTENZIONE: {p} non esiste, salto", file=sys.stderr)


def evict(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def lustre_evict(path):
    try:
        subprocess.run(["lfs", "ladvise", "-a", "dontneed", path],
                       check=True, capture_output=True, text=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        msg = e.stderr.strip() if isinstance(e, subprocess.CalledProcessError) else str(e)
        print(f"[evict] lfs ladvise fallito su {path}: {msg}", file=sys.stderr)
        return False


def resident_pages(path):
    """Ritorna (pagine in cache, pagine totali) del file, via mmap + mincore."""
    size = os.path.getsize(path)
    if size == 0:
        return 0, 0
    npages = (size + PAGE - 1) // PAGE
    # mappatura via libc per avere l'indirizzo da passare a mincore
    # (mappare un file non lo legge: mincore guarda solo cosa c'e' gia' in cache)
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), f"mmap fallita su {path}")
        try:
            vec = (ctypes.c_ubyte * npages)()
            if _libc.mincore(addr, size, vec) != 0:
                raise OSError(ctypes.get_errno(), f"mincore fallita su {path}")
            resident = sum(b & 1 for b in vec)
        finally:
            _libc.munmap(addr, size)
    finally:
        os.close(fd)
    return resident, npages


def human(nbytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} PB"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--lustre", action="store_true")
    ap.add_argument("--max-resident", type=float, default=1.0)
    args = ap.parse_args()

    if args.lustre and shutil.which("lfs") is None:
        print("[evict] 'lfs' non trovato: salto la cache dei server Lustre", file=sys.stderr)
        args.lustre = False

    files = list(iter_files(args.paths))
    if not files:
        print("[evict] nessun file trovato", file=sys.stderr)
        return 1

    if not args.check_only:
        for f in files:
            evict(f)
            if args.lustre:
                lustre_evict(f)

    tot_res = tot_pages = 0
    over = []
    mode = "CHECK" if args.check_only else "EVICT"
    print(f"[evict] {mode} su {len(files)} file (host {os.uname().nodename})")
    for f in files:
        res, pages = resident_pages(f)
        tot_res += res
        tot_pages += pages
        pct = 100.0 * res / pages if pages else 0.0
        print(f"[evict]   {pct:6.2f}% in cache  {human(res * PAGE):>10} / {human(pages * PAGE):>10}  {f}")
        if not args.check_only and pct > args.max_resident:
            over.append(f)
    tot_pct = 100.0 * tot_res / tot_pages if tot_pages else 0.0
    print(f"[evict] TOTALE: {tot_pct:.2f}% in cache ({human(tot_res * PAGE)} / {human(tot_pages * PAGE)})")

    if over:
        print(f"[evict] ERRORE: {len(over)} file sopra la soglia del {args.max_resident}% "
              "dopo l'eviction (file aperti in scrittura? pagine sporche?)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
