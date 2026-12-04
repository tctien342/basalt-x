# Qwen4Exp loading

`sessions.cpp` initializes QSA/GDN slots and optionally pins shared FP16 K/V once. The shared pool covers `--max-context` rounded to whole pages, up to 1,048,576 cells, with GPU residency smaller than the pool. Loader ownership outlives slot and graph use. With MTP, every shared-host target slot retains its private bounded upstream draft ring; the shared lease covers target cells only.
