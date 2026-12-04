# Native request serving

`session_engine.cpp` manages session admission, cache restore and decode rounds through the model adapter. Recheck backing after prompt respelling and extend it for a whole cached image before restoring.
