# serve/engine

`process.py` owns the native subprocess and slot routing. The `ucen=1` request key comes from the registered alias and partitions affinity and prefix matching. After a refused KV admission, the head retries first on every slot end. Younger requests may make one ordered backfill probe per slot-end count, without preemption or eviction of other slots to manufacture room.
