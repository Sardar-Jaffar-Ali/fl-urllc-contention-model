#!/usr/bin/env python3
"""Flag constructs that ulem's \\sout cannot typeset inside \\del{}.

Local ulem is a stub (\\sout = identity), so these only fail on the user's
real build.  Run this on every proposed paragraph before handing it over.
"""
import re, sys, pathlib

FRAGILE = [r'\cite', r'\ref', r'\footnote', r'\url', r'\item',
           r'\section', r'\subsection', r'\caption', r'\label', r'$']

def check(text, name="snippet"):
    bad = 0
    for m in re.finditer(r'\\del\{', text):
        i = m.end(); d = 1
        while d and i < len(text):
            if text[i] == '\\': i += 2; continue
            if text[i] == '{': d += 1
            elif text[i] == '}': d -= 1
            i += 1
        body = text[m.end():i-1]
        for f in FRAGILE:
            if f in body:
                print(f"  [{name}] FRAGILE {f} inside \\del{{}}: "
                      f"...{re.sub(chr(92)+'s+', ' ', body[:100])}...")
                bad += 1
        if '\n\n' in body:
            print(f"  [{name}] paragraph break inside \\del{{}}"); bad += 1
    # brace balance
    d, lo, i = 0, 0, 0
    while i < len(text):
        if text[i] == '\\': i += 2; continue
        if text[i] == '{': d += 1
        elif text[i] == '}': d -= 1; lo = min(lo, d)
        i += 1
    if d != 0 or lo < 0:
        print(f"  [{name}] BRACE IMBALANCE: final depth {d}, min {lo}"); bad += 1
    return bad

if __name__ == "__main__":
    total = 0
    for p in sys.argv[1:]:
        total += check(pathlib.Path(p).read_text(), pathlib.Path(p).name)
    print("OK - safe for real ulem" if not total else f"{total} problem(s)")
