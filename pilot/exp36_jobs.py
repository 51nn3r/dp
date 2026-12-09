"""Experiment 36: world-model study, the author's world model (4 encoder / 4 decoder / 6 transition attention blocks,
100 latent tokens, path, deterministic) with full or partial reconstruction and with or without the triplet loss;
the verifier as the reference; the DreamerV3 RSSM is exp35."""
import json

arms = {"verifier": ["--wm", "verifier"],
        "cells_full": ["--wm", "cells"],
        "cells_partial": ["--wm", "cells", "--recon", "partial"],
        "cells_full_trip": ["--wm", "cells", "--trip", "1"],
        "cells_partial_trip": ["--wm", "cells", "--recon", "partial", "--trip", "1"],
        "cells_full_tr8": ["--wm", "cells", "--tr_blocks", "8"]}
jobs = [{"name": f"c36_{k}_s0", "args": v + ["--seed", "0", "--device", "cuda:0", "--name", f"c36_{k}_s0"]}
        for k, v in arms.items()]
print(json.dumps({"hours": 8, "mem_mb": 9000, "jobs": jobs}, indent=1))
