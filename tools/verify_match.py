import re, pathlib

def norm(t):
    t = t.replace(r'\dots', '...')
    t = re.sub(r'\\(noindent|centering|small|par)\b', ' ', t)
    t = re.sub(r'\[(?:10|11|12)\]', '', t)          # letter's manual ref numbers
    t = re.sub(r'\\(textcolor\{\w+\}|add|del|reduline|textbf|emph|textit)\{', '{', t)
    t = re.sub(r'\\cite\{[^}]*\}', '', t)
    t = re.sub(r'\\(label|ref)\{[^}]*\}', '', t)
    t = t.replace('\\%','%').replace('\\&','&').replace('\\_','_').replace('\\S','S')
    t = re.sub(r'[{}]', '', t); t = t.replace('~', ' ')
    t = re.sub(r'\s+', ' ', t)
    t = re.sub(r'\s+([.,;:])', r'\1', t)
    return t.strip()

paper = norm(pathlib.Path("main magazine_v5.tex").read_text(encoding="utf-8"))
letter = pathlib.Path("Response_Letter_v5.tex").read_text(encoding="utf-8")

# pull every fbox/parbox body
boxes, i = [], 0
while True:
    j = letter.find(r'\fbox{', i)
    if j < 0: break
    k = j + len(r'\fbox{'); d = 1
    while d and k < len(letter):
        if letter[k] == '\\': k += 2; continue
        if letter[k] == '{': d += 1
        elif letter[k] == '}': d -= 1
        k += 1
    boxes.append(letter[j:k]); i = k

frag_total = ok = bad = 0
for n, b in enumerate(boxes, 1):
    body = norm(b)
    body = re.sub(r'^.*?parbox\s*\\textwidth\s*', '', body)
    for frag in re.split(r'vspace0\.25cm|\.\.\.', body):
        frag = frag.strip(' .').rstrip('\\')
        if len(frag) < 60:      # skip trivially short pieces
            continue
        frag_total += 1
        if frag in paper:
            ok += 1
        else:
            bad += 1
            print(f"  [BOX {n}] NOT FOUND IN PAPER:\n     {frag[:150]}...\n")
print(f"fragments checked: {frag_total} | matched: {ok} | unmatched: {bad}")
