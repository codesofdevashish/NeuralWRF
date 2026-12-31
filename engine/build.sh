#!/bin/sh
# Rebuild core.wasm. Needs only: pip install ziglang==0.17.1
cd "$(dirname "$0")" || exit 1
exec python3 -m ziglang cc -target wasm32-wasi-musl -mexec-model=reactor -O3 -fno-math-errno -msimd128 \
  -Wl,--export-memory -Wl,--initial-memory=16777216 -Wl,--max-memory=4294901760 -Wl,-z,stack-size=1048576 -Wl,--strip-all -fvisibility=hidden \
  -Wl,--export=nw_init -Wl,--export=nw_step -Wl,--export=nw_field -Wl,--export=nw_rain -Wl,--export=nw_layout \
  -Wl,--export=nw_base -Wl,--export=nw_diagnose -Wl,--export=nw_weights -Wl,--export=nw_param -Wl,--export=nw_input -Wl,--export=nw_heat -Wl,--export=nw_emax \
  -Wl,--export=nw_flash -Wl,--export=nw_map -Wl,--export=nw_phi -Wl,--export=nw_cosz -Wl,--export=nw_load -Wl,--export=nw_room -Wl,--export=nw_land \
  -Wl,--export=nw_frow -Wl,--export=nw_target -Wl,--export=nw_advance -Wl,--export=nw_tgt -Wl,--export=nw_blend -Wl,--export=nw_resume -o "${1:-core.wasm}" core.c
