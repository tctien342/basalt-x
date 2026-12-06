# include/basalt/model

`adapter.hpp` is the common C++ serving interface. Model sessions can opt in to one request-local projection; unsupported sessions keep the default no-op. Split max (`has_max_loop`, `split_bind`, `split_sync`, `split_release`, `batch_class`) lets a session run a request's generated tokens through its loop core twice: the seat is bound for the request, synced from the slot at its decode start and released at its end; before the sync and after the release the slot is a plain one, and plain sessions (class 0) ride in a window beside one other class.
