# Qwen4Exp loading

`sessions.cpp` initializes QSA/GDN slots and optionally pins shared FP16 K/V once. Loader ownership outlives slot and graph use.
