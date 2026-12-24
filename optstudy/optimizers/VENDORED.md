# Vendored optimizer implementations

`_common.py adamw.py muon.py soap.py schedulefree.py` are byte-for-byte copies of
the original `optstudy_opts` package (a separately tested copy with 147 tests that is NOT part of this repository; the optimizers are from-scratch implementations, written against the reference code listed in `docs/NOTES.md`, which is not redistributed here).
`tests/test_optimizers.py::test_provenance_vendored_files_identical_to_reference_copy` compares SHA-256 hashes (skipped
when the reference directory is absent, which is always the case in this repository).  Do not edit these files here: fix them in the reference copy and re-copy,
or (if the reference copy is gone) update the hashes below deliberately.

| file | sha256 |
|---|---|
| _common.py | 4bb871cb8453dcd7bc0f26e4d9510c5b50490ed514392b6c146dc014a804057b |
| adamw.py | 827844d90a209626bf74373e1b5e1e38a9e0d902d6b40ac83d56d172e87bce2a |
| muon.py | ae10cf7197671e3deb14a855709788d58b31a83d5d88f0c5cf25777d8eb998ca |
| soap.py | 3fc835c1fea9fd280ad4d1051c5aac41b9b2b8f69f3c3a9f2db031ed13af07d3 |
| schedulefree.py | 4543da00241685bc1b56867b130ee8c1cc863a2120a5921d92cf29ee043fa7b2 |

`builders.py` is the only new code: it adapts them to the registry contract (routing, aux group, hp keys, defaults).
Reference semantics sources (Muon @f98f1ca, SOAP @a1e5535, Moonlight @c2ad5b2, schedule_free @70785b5) are documented in
`/home/claude/work/optstudy_opts/DEFAULTS.md` and the module docstrings.
