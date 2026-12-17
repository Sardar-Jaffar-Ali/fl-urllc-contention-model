import re, sys, pathlib

def body_words(path, clean=True):
    t = pathlib.Path(path).read_text(encoding="utf-8")
    t = re.sub(r'(?m)(?<!\\)%.*$', '', t)                       # strip comments
    i = t.find(r'\section{Introduction}')
    j = t.find(r'\section*{Code availability}')
    if j < 0: j = t.find(r'\bibliographystyle')
    t = t[i:j]
    for env in ("figure*", "figure", "table*", "table"):          # drop floats
        t = re.sub(r'\\begin\{%s\}.*?\\end\{%s\}' % (re.escape(env), re.escape(env)),
                   ' ', t, flags=re.S)
    if clean:                                                     # clean version
        t = re.sub(r'\\del\{', r'\\DROP{', t)
        out, i2 = [], 0
        while i2 < len(t):
            m = re.search(r'\\DROP\{', t[i2:])
            if not m: out.append(t[i2:]); break
            out.append(t[i2:i2+m.start()]); k = i2+m.end(); d = 1
            while d and k < len(t):
                if t[k] == '\\': k += 2; continue
                if t[k] == '{': d += 1
                elif t[k] == '}': d -= 1
                k += 1
            i2 = k
        t = ''.join(out)
    t = re.sub(r'\\(add|textcolor\{\w+\})\{', '{', t)
    t = re.sub(r'\\cite\{[^}]*\}', '', t)
    t = re.sub(r'\\(label|ref|eqref)\{[^}]*\}', 'X', t)
    t = re.sub(r'\\[a-zA-Z@]+\*?', ' ', t)                        # remaining macros
    t = re.sub(r'[{}$&~\\^_]', ' ', t)
    t = t.replace('--', '-')
    words = [w for w in re.split(r'\s+', t) if re.search(r'[A-Za-z0-9]', w)]
    return len(words)

for p, lab in [("/mnt/user-data/uploads/magazine/main magazine_v2.tex", "v2 (submitted)"),
               ("main magazine_v5.tex", "v3 clean (Intro->Conclusion)")]:
    print(f"{lab:34s} {body_words(p):>6,} words")
print(f"{'v3 tracked (incl. struck text)':34s} {body_words('main magazine_v5.tex', clean=False):>6,} words")
