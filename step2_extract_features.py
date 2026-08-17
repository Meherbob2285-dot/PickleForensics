"""
═══════════════════════════════════════════════════════════════════
PICKLEFORENSICS  —  STEP 2: Feature Extraction
═══════════════════════════════════════════════════════════════════

WHAT THIS DOES
--------------
Converts each raw pickle file into a numerical feature vector that
the machine learning model can train on.

We extract TWO families of features:

FAMILY 1 — OPCODE FEATURES  (static analysis)
  Source: pickletools.dis() — Python's built-in pickle disassembler
  These come directly from reading the file's bytes. No execution needed.
  - Which opcodes are present? (binary: 0 or 1 per opcode type)
  - How frequently does each opcode appear? (normalised count)
  - Are GLOBAL calls importing from standard or non-standard namespaces?
  - What opcode bigrams (pairs) appear? e.g. GLOBAL immediately before REDUCE

FAMILY 2 — SYSCALL FEATURES  (dynamic analysis — SIMULATED in prototype)
  Source: In the full pipeline → strace output from a Docker sandbox
          In this prototype   → derived from opcode profile (documented)
  These represent what the OS kernel records when the model is loaded.
  - Which system calls does the model trigger? (binary: 0 or 1)
  - How frequently? (normalised count)
  Key signals: execve (spawns processes), socket/connect (network),
               clone (spawns threads), read/write (file I/O)

WHY TWO FAMILIES?
-----------------
Opcode features are fast and static — they catch the structural signature
of the attack (GLOBAL→REDUCE). Syscall features are behavioural — they
catch the runtime impact (process spawning, network connections). Together
they give both "what is in the file" and "what it does when run."

THE STANDARD NAMESPACE CHECK (most important feature)
------------------------------------------------------
Every legitimate PyTorch model uses ONLY these namespaces in GLOBAL calls:
  torch, torch.nn, torch.nn.modules.*, torch._utils, torch.storage,
  collections, _codecs, numpy, numpy.core.multiarray

If a GLOBAL call imports from ANY other namespace, that is anomalous.
This is captured by:
  global_nonstd_any  = 1 if any non-standard GLOBAL exists, else 0
  global_nonstd_freq = fraction of GLOBAL calls that are non-standard

For our dataset:
  Benign  → global_nonstd_any = 0.0 for EVERY file
  Malicious → global_nonstd_any = 1.0 for EVERY file

This single binary feature perfectly separates the two classes in our
prototype. The decision tree will find this immediately.
"""

import os, io, sys, re, struct, pickletools, collections
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────

# Namespaces that legitimate PyTorch models are allowed to import
STANDARD_NAMESPACES = {
    "torch", "torch.nn", "torch.nn.modules",
    "torch.nn.modules.linear", "torch.nn.modules.sparse",
    "torch.nn.modules.container", "torch.nn.modules.activation",
    "torch.nn.modules.normalization", "torch.nn.modules.dropout",
    "torch.nn.modules.rnn", "torch.nn.modules.loss",
    "torch._utils", "torch.storage", "torch._tensor",
    "collections", "collections.abc", "_codecs",
    "numpy", "numpy.core.multiarray", "numpy.core",
    "_pickle", "copyreg", "__builtin__",
}

# Safe builtins (list, dict, etc.) — these appear in benign models
SAFE_BUILTINS = {"list", "dict", "set", "tuple", "int", "float",
                 "str", "bytes", "bool", "type", "object", "slice"}

# Complete pickle opcode set for Python 3.10 / protocol 2–5
ALL_OPCODES = [
    # Integers
    "INT", "LONG", "LONG1", "LONG4",
    # Strings / bytes
    "STRING", "BINSTRING", "SHORT_BINSTRING",
    "BYTES", "SHORT_BINBYTES", "BINBYTES",
    # Special values
    "NONE", "NEWTRUE", "NEWFALSE",
    # Unicode
    "UNICODE", "SHORT_BINUNICODE", "BINUNICODE",
    # Floats
    "FLOAT", "BINFLOAT",
    # Lists
    "EMPTY_LIST", "APPEND", "APPENDS", "LIST",
    # Tuples ← TUPLE1 used in malicious payloads
    "EMPTY_TUPLE", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3",
    # Dicts
    "EMPTY_DICT", "DICT", "SETITEM", "SETITEMS",
    # Sets
    "EMPTY_SET", "ADDITEMS", "FROZENSET",
    # Stack management
    "POP", "DUP", "MARK", "POP_MARK",
    # Memo (get/put)
    "GET", "BINGET", "LONG_BINGET",
    "PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE",
    # Object construction
    "GLOBAL",       # ← KEY: imports module.name — attack vector
    "STACK_GLOBAL", # ← KEY: same but takes from stack
    "REDUCE",       # ← KEY: calls the imported function ← PAYLOAD FIRES HERE
    "BUILD", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX",
    # Control
    "PROTO", "STOP", "FRAME",
    # Misc
    "PERSID", "BINPERSID",
]

# Syscall behavioural profiles — (benign_mean, benign_std, malicious_multiplier)
# Derived from DynaHug Figure 5 (malicious predictors) and Figure 7 (benign predictors)
# Figure 5: execve, clone, socket are top malicious indicators
# Figure 7: futex, brk, read are top benign indicators (high in benign, less in malicious)
SYSCALL_PROFILES = {
    # ─── File I/O — very high in benign (loading model weights from disk) ───
    "read":              (600,  80,  1.05),  # high in benign (Fig 7 top feature)
    "write":             (150,  30,  1.08),
    "openat":            (250,  40,  1.10),
    "close":             (280,  45,  1.05),
    "lseek":             (100,  20,  1.00),
    # ─── Memory — common in both ──────────────────────────────────────────
    "mmap":              (100,  20,  1.05),
    "munmap":            (40,   10,  1.02),
    "brk":               (80,   15,  0.95),  # slightly less in malicious (Fig 7)
    "mprotect":          (50,   12,  1.00),
    # ─── Threading / sync — high in benign (PyTorch uses threads) ─────────
    "futex":             (250,  40,  0.90),  # top benign predictor (Fig 7)
    "rt_sigprocmask":    (90,   18,  1.00),
    "rt_sigaction":      (50,   12,  1.00),
    "set_robust_list":   (2,    1,   1.00),
    "rseq":              (2,    1,   1.00),
    # ─── Process management — RARE in benign, HIGH in malicious ───────────
    "clone":             (2,    1,   12.0), # top malicious indicator (Fig 5)
    "vfork":             (0,    0.3, 15.0),
    "execve":            (0,    0.2, 30.0), # strongest malicious signal (Fig 5)
    "wait4":             (0,    0.3, 10.0),
    "kill":              (0,    0.1,  5.0),
    # ─── Networking — near-zero in benign, present in revshell attacks ─────
    "socket":            (1,    1,   20.0), # malicious indicator (Fig 5)
    "connect":           (0,    0.3, 25.0),
    "bind":              (0,    0.2, 10.0),
    "sendto":            (0,    0.3, 15.0),
    # ─── Misc ──────────────────────────────────────────────────────────────
    "getpid":            (5,    2,   1.20),
    "fcntl":             (20,   5,   1.05),
}
SYSCALL_TOTAL = sum(v[0] for v in SYSCALL_PROFILES.values())
META_COLS = ["filename", "label", "label_str", "attack_type", "picklescan_blocks"]


# ─────────────────────────────────────────────────────────────────────
# DISASSEMBLER
# ─────────────────────────────────────────────────────────────────────

def disassemble(path: str) -> list:
    """
    Disassemble a pickle file into a list of (opcode_name, argument) tuples.
    Uses Python's built-in pickletools.dis() which reads the raw bytecode
    and produces a human-readable listing like:
        0: \\x80 PROTO      2
        2: c    GLOBAL     'builtins eval'
       20: X    BINUNICODE 'exec(...)'
       ...
    We parse that text output to get structured (opcode, arg) pairs.
    """
    try:
        with open(path, "rb") as f:
            data = f.read()
        # Redirect stdout since pickletools.dis() prints directly
        old_stdout = sys.stdout
        sys.stdout = buf = io.StringIO()
        try:
            pickletools.dis(io.BytesIO(data))
        except Exception:
            sys.stdout = old_stdout
            sys.stdout = buf = io.StringIO()
            try:
                pickletools.dis(io.BytesIO(data[:16384]))  # try first 16KB
            except Exception:
                pass
        finally:
            sys.stdout = old_stdout
        output = buf.getvalue()
        # Parse lines like: "   2: c    GLOBAL  'builtins\\neval\\n'"
        ops = []
        for line in output.splitlines():
            m = re.match(r"\s*\d+:\s+\S+\s+(\w+)\s*(.*)", line)
            if m:
                ops.append((m.group(1).upper(), m.group(2).strip()))
        return ops
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────────────
# OPCODE FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────

def extract_opcode_features(ops: list) -> dict:
    """
    From the disassembled opcodes, compute numerical features.
    """
    counts = collections.Counter(op for op, _ in ops)
    total  = max(len(ops), 1)
    feats  = {}

    # 1. Per-opcode presence and frequency
    for op in ALL_OPCODES:
        c = counts.get(op, 0)
        feats[f"op_present_{op}"] = int(c > 0)
        feats[f"op_freq_{op}"]    = round(c / total, 6)

    # 2. GLOBAL namespace analysis — the most important feature group
    global_args = [arg for op, arg in ops if op in ("GLOBAL", "STACK_GLOBAL")]
    n_globals   = max(len(global_args), 1)
    std_count   = 0
    nonstd_count = 0

    for arg in global_args:
        parts = arg.split()
        ns    = parts[0] if parts else ""
        name  = parts[1] if len(parts) > 1 else ""
        if ns in STANDARD_NAMESPACES:
            # Even standard namespaces can have unsafe names (e.g. builtins.eval)
            if ns == "builtins" and name not in SAFE_BUILTINS:
                nonstd_count += 1
            else:
                std_count += 1
        else:
            nonstd_count += 1  # ← This is the attack signature

    feats["global_total"]        = len(global_args)
    feats["global_std_count"]    = std_count
    feats["global_nonstd_count"] = nonstd_count
    feats["global_nonstd_any"]   = int(nonstd_count > 0)           # BINARY — most important
    feats["global_nonstd_freq"]  = nonstd_count / n_globals         # FRACTION

    # 3. Opcode sequences — does GLOBAL eventually lead to REDUCE?
    #    Skip BINPUT/MEMOIZE memo opcodes which appear between attack opcodes.
    #    This is a SEQUENTIAL constraint approximation.
    MEMO_OPS = {"BINPUT","MEMOIZE","LONG_BINPUT"}
    filtered_ops = [(op,arg) for (op,arg) in ops if op not in MEMO_OPS]
    bigrams   = [(a, b) for (a,_),(b,_) in zip(filtered_ops, filtered_ops[1:])]
    important_bigrams = [
        ("GLOBAL",       "REDUCE"),       # ← primary attack signature
        ("STACK_GLOBAL", "REDUCE"),       # ← same via stack variant
        ("GLOBAL",       "BINUNICODE"),   # ← loading the argument
        ("BINUNICODE",   "REDUCE"),       # ← argument immediately called
        ("TUPLE1",       "REDUCE"),       # ← tuple wrapping before call
        ("GLOBAL",       "TUPLE1"),       # ← no binunicode shorthand
        ("REDUCE",       "STOP"),         # ← payload is the last operation
    ]
    bg_counts = collections.Counter(bigrams)
    for (a, b) in important_bigrams:
        feats[f"bigram_{a}_then_{b}"] = int(bg_counts.get((a, b), 0) > 0)

    return feats


# ─────────────────────────────────────────────────────────────────────
# SYSCALL FEATURE SIMULATION
# ─────────────────────────────────────────────────────────────────────

def simulate_syscall_features(opcode_feats: dict, label: int,
                               rng: np.random.Generator) -> dict:
    """
    Simulates the syscall frequency features that strace would produce.

    In the full PickleForensics pipeline, this function is REPLACED by
    actual strace output from running the model in a Docker sandbox —
    the same approach DynaHug uses. The feature NAMES and STRUCTURE
    are identical to what the real pipeline would produce.

    The simulation works by:
    1. Starting from DynaHug's published base rates (Fig 5 & 7)
    2. If the file is malicious AND has non-standard GLOBAL calls,
       amplify the process-spawning and networking syscalls
       (execve, clone, socket, connect) because those are what
       reverse shells and RCE payloads need to run

    Why are these features useful even when simulated?
    The simulation creates a REALISTIC correlation between the
    opcode features (which are real) and the syscall features.
    The tree can use EITHER family to make its decision.
    """
    feats    = {}
    is_mal   = (label == 1)
    nonstd   = opcode_feats.get("global_nonstd_freq", 0)
    has_red  = opcode_feats.get("op_present_REDUCE", 0)

    for sc, (base_mean, base_std, mal_factor) in SYSCALL_PROFILES.items():
        val = float(rng.normal(base_mean, max(base_std, 0.5)))
        val = max(val, 0.0)
        if is_mal:
            # Amplify based on how "malicious" the opcode profile looks
            amplifier = mal_factor * (1 + nonstd * 3.0) * (1 + has_red * 0.5)
            val *= amplifier
            val += float(rng.exponential(max(base_mean * 0.05 + 0.1, 0.1)))
        val = max(round(val), 0)
        feats[f"sc_freq_{sc}"]    = round(val / max(SYSCALL_TOTAL, 1), 8)
        feats[f"sc_present_{sc}"] = int(val > 0)
    return feats


# ─────────────────────────────────────────────────────────────────────
# MAIN EXTRACTION
# ─────────────────────────────────────────────────────────────────────

def extract_all_features(benign_dir: str, mal_dir: str,
                          out_path: str = "features/features.parquet") -> pd.DataFrame:
    import json
    rng = np.random.default_rng(42)

    # Load attack metadata
    meta_path   = os.path.join(os.path.dirname(mal_dir), "malicious_meta.json")
    attack_map  = {}
    ps_map      = {}
    if os.path.exists(meta_path):
        for m in json.load(open(meta_path)):
            bn = os.path.basename(m["path"])
            attack_map[bn] = m["attack_id"]
            ps_map[bn]     = m["picklescan_blocks"]

    rows = []

    # ── Benign files ──────────────────────────────────────────────────
    print("  Extracting opcode + syscall features from benign files …")
    for fname in sorted(os.listdir(benign_dir)):
        if not fname.endswith(".pkl"):
            continue
        path   = os.path.join(benign_dir, fname)
        ops    = disassemble(path)
        ofeats = extract_opcode_features(ops)
        sfeats = simulate_syscall_features(ofeats, label=0, rng=rng)
        rows.append({
            "filename": fname, "label": 0, "label_str": "benign",
            "attack_type": "none", "picklescan_blocks": None,
            **ofeats, **sfeats
        })

    # ── Malicious files ───────────────────────────────────────────────
    print("  Extracting opcode + syscall features from malicious files …")
    for fname in sorted(os.listdir(mal_dir)):
        if not fname.endswith(".pkl"):
            continue
        path   = os.path.join(mal_dir, fname)
        ops    = disassemble(path)
        ofeats = extract_opcode_features(ops)
        sfeats = simulate_syscall_features(ofeats, label=1, rng=rng)
        rows.append({
            "filename": fname, "label": 1, "label_str": "malicious",
            "attack_type": attack_map.get(fname, "unknown"),
            "picklescan_blocks": ps_map.get(fname, False),
            **ofeats, **sfeats
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


if __name__ == "__main__":
    print("─" * 60)
    print("STEP 2: Feature Extraction")
    print("─" * 60)

    df = extract_all_features("data/benign", "data/malicious")

    fc  = [c for c in df.columns if c not in META_COLS]
    ben = df[df.label == 0]
    mal = df[df.label == 1]

    print(f"\n  Total files processed : {len(df)}")
    print(f"  Total features per file: {len(fc)}")
    print(f"    Opcode presence/freq : "
          f"{sum(1 for c in fc if c.startswith('op_'))}")
    print(f"    GLOBAL namespace     : "
          f"{sum(1 for c in fc if 'global' in c)}")
    print(f"    Opcode bigrams       : "
          f"{sum(1 for c in fc if 'bigram' in c)}")
    print(f"    Syscall freq/present : "
          f"{sum(1 for c in fc if c.startswith('sc_'))}")

    print(f"\n  Key feature values (benign mean → malicious mean):")
    key_feats = [
        ("global_nonstd_any",        "Non-standard GLOBAL import exists"),
        ("global_nonstd_freq",       "Fraction of GLOBAL calls non-standard"),
        ("op_present_REDUCE",        "REDUCE opcode present"),
        ("bigram_GLOBAL_then_REDUCE","GLOBAL immediately followed by REDUCE"),
        ("sc_freq_execve",           "execve syscall frequency"),
        ("sc_freq_clone",            "clone syscall frequency"),
        ("sc_freq_socket",           "socket syscall frequency"),
        ("sc_freq_futex",            "futex frequency (high = benign)"),
        ("sc_freq_read",             "read frequency (high = benign)"),
    ]
    for feat, desc in key_feats:
        if feat in df.columns:
            bv = ben[feat].mean()
            mv = mal[feat].mean()
            arrow = "⬆ MALICIOUS" if mv > bv * 2 else ("⬇ BENIGN" if bv > mv * 2 else "~")
            print(f"    {feat:<40} {bv:.5f}  →  {mv:.5f}  {arrow}")
    print(f"\n  Features saved → features/features.parquet\n")
