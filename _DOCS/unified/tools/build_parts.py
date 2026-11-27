#!/usr/bin/env python3
"""Reproducible builder for the HLLSet unified compilation (Parts II--IV).

Three stages, in order:
  1. Extract document bodies from the three LaTeX sources, split off the
     appendices, and apply the audited patches (labels, literal-section
     refs -> \\ref, cross-reference notes \\xnote{...}, bibliography-key
     normalization).
  2. Strip the three source-level thebibliography blocks (they move to the
     consolidated bibliography in parts/bibliography.tex).
  3. Normalize \\xnote contents (the heading is printed by the \\xnote macro
     in the master document) and place every note at a paragraph boundary.

Run with:  python3 tools/build_parts.py
The output lands in ../parts (next to this file). The audit script
tools/audit_lossless.py verifies that every line of every source body is
present in the generated part files or the consolidated bibliography.
"""

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, '..', 'parts'))
ROOT = '/home/alexmy/SGS/SGS_lib/fractal_manifold_gen2'

SRC = {
    'ewm': os.path.join(ROOT, 'hllset-next-v2/_DOCS/ewm/main.tex'),
    'rings': os.path.join(ROOT, 'hllset-lattice--reasoning/docs/proposals/HLLSET_HOLOGRAPHIC_RINGS.tex'),
    'causal': os.path.join(ROOT, 'hllset-lattice--reasoning/docs/proposals/HLLSET_CAUSAL_CALCULUS.tex'),
}

patches_log = []


def patch(text, old, new, count=1, note=''):
    n = text.count(old)
    if n == 0:
        patches_log.append(f'MISS      [{count}] {note}: {old[:80]!r}')
        return text
    if n != count:
        patches_log.append(f'COUNT-{n} [{count}] {note}: {old[:80]!r}')
    else:
        patches_log.append(f'OK        [{count}] {note}')
    return text.replace(old, new)


def extract_body(path):
    text = open(path, encoding='utf-8').read()
    m = re.search(r'\\begin\{document\}(.*)\\end\{document\}', text, re.S)
    assert m, path
    return m.group(1)


def split_before(body, marker):
    idx = body.index(marker)
    return body[:idx], body[idx:]


def split_sections(block, titles):
    out = {}
    starts = []
    for t in titles:
        i = block.find('\\section{' + t + '}')
        assert i >= 0, t
        starts.append((i, t))
    starts.sort()
    for j, (i, t) in enumerate(starts):
        end = starts[j + 1][0] if j + 1 < len(starts) else len(block)
        out[t] = block[i:end]
    return out


def write(name, content):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'wrote {path} ({len(content)} chars)')


# =========================================================================
# Stage 1: extraction + audited patches
# =========================================================================
ewm = extract_body(SRC['ewm'])
ewm = ewm.replace('\\maketitle', '% (title block moved to the master document)')
ewm_main, ewm_app = split_before(ewm, '\\appendix')
ewm_app_sections = split_sections(ewm_app, [
    'Uncertainty Reduction as a Primary Reinforcer in Emerging World Models',
    'ds-hllset-cortex: Perceptron Taxonomy in Practice',
])

ewm_main = patch(
    ewm_main,
    'The ontology grows\norganically with every measurement event.\n',
    'The ontology grows\norganically with every measurement event.\n\n'
    '\\xnote{Compilation cross-references. The LUT ontology of this section is the'
    ' operational reading of the token inscription of Part~I, \\S2.2 and of the'
    ' tokenization functor of Part~I, \\S2.5. The provenance-scoped LUT discipline'
    ' (original versus virtual records) is specified in Part~III, \\S4.3.}\n',
    note='EWM: xnote after HLLSet Instantiation',
)
ewm_main = patch(
    ewm_main,
    'This is eventual consistency by construction---not as a protocol to implement, but as a\nmathematical property of the lattice.',
    'This is eventual consistency by construction---not as a protocol to implement, but as a\nmathematical property of the lattice.\n\n'
    '\\xnote{Compilation cross-references. The union invariant is the lattice-level form of the'
    ' Noether steering law of Part~I, Theorem~1, and the set-level basis of the ring-level'
    ' $D/R/N$ dimension law of Part~III, \\S5.3.}\n',
    note='EWM: xnote after union invariant',
)
ewm_main = patch(
    ewm_main,
    'The hash function $h: \\mathcal{T} \\to \\{0,\\ldots,32767\\}$ is the IICA measurement\nmorphism.',
    'The hash function $h: \\mathcal{T} \\to \\{0,\\ldots,32767\\}$ is the IICA measurement\nmorphism.\n\n'
    '\\xnote{Compilation cross-references. This $32{,}768$-patch space is the flattened'
    ' register matrix of Part~I, Definition~1 ($N = m \\cdot b$, reference configuration'
    ' $m = 1024$, $b = 32$). Part~III, \\S2.1 and Part~IV, \\S2 work with the same plane as'
    ' the Boolean lattice $\\B_N$.}\n',
    note='EWM: xnote in patch space section',
)
ewm_main = patch(
    ewm_main,
    'Where $\\phi$ is single-valued, materialization is the evaluation of a\nsection---no global reconstruction.',
    'Where $\\phi$ is single-valued, materialization is the evaluation of a\nsection---no global reconstruction.\n\n'
    '\\xnote{Compilation cross-references. The door-acceptance contract and the'
    ' decompile-originals-first discipline of Part~III, \\S4.4 are the platform'
    ' specification of this materializer; the ambiguity statistics here correspond to the'
    ' disambiguation program of Part~I, \\S5.}\n',
    note='EWM: xnote in materialization subsection',
)
ewm_main = patch(
    ewm_main,
    'We are not yet ready to formalize EWM as a full Grothendieck topology.',
    '\\xnote{Compilation cross-references. This Grothendieck target extends the sheaf and'
    ' cohomology program announced in Part~I, \\S5.3, and the atlas colimit of'
    ' Part~III, \\S7.5 is its horizontal (many-node) counterpart.}\n\n'
    'We are not yet ready to formalize EWM as a full Grothendieck topology.',
    note='EWM: xnote in Grothendieck section',
)
ewm_main = patch(
    ewm_main,
    '\\subsection{The DRN Conservation Law}',
    '\\subsection{The DRN Conservation Law}\n\n'
    '\\xnote{Compilation cross-references. This is the canonical DRN decomposition of the'
    ' compilation (see the terminology glossary in the front matter). The scalar balance'
    ' condition below is the steering law of Part~I, Theorem~1; the commit-time indexing'
    ' $N(t)=S(t)\\setminus H(t-1)$, $R(t)=S(t)\\cap H(t-1)$, $D(t)=H(t-1)\\setminus S(t)$'
    ' is Part~III, \\S2.3.}\n',
    note='EWM: xnote before DRN subsection',
)

ewm_app_a = ewm_app_sections[
    'Uncertainty Reduction as a Primary Reinforcer in Emerging World Models']
ewm_app_a = patch(
    ewm_app_a,
    '\\begin{definition}[Bell State Similarity]\nFor HLLSets $A, B$ with $|B| > 0$, define:',
    '\\xnote{Compilation cross-references. This definition repeats the canonical statement in'
    ' Part~I, \\S3.1, which is published with estimated cardinalities'
    ' $|\\widehat{A}\\cap\\widehat{B}|/|\\widehat{B}|$; the exact-popcount form used here is'
    ' the convention of Part~IV, \\S2, and the masked variants are defined in Part~III, \\S11.}\n\n'
    '\\begin{definition}[Bell State Similarity]\nFor HLLSets $A, B$ with $|B| > 0$, define:',
    note='EWM app A: xnote before duplicated BSS definition',
)

hr = extract_body(SRC['rings'])
hr = hr.replace('\\maketitle', '% (title block moved to the master document)')
hr = hr.replace('\\tableofcontents', '% (global table of contents in the master document)')
hr_main, hr_app = split_before(hr, '\\appendix')
hr_app_sections = split_sections(hr_app, ['Proofs', 'Toy Examples', 'Notation'])

hr_main = patch(
    hr_main,
    r'\cite{flajolet2007hyperloglog}',
    r'\cite{flajolet2007}',
    note='HR: normalize bibliography key to the consolidated HyperLogLog entry',
)
hr_main = patch(
    hr_main,
    '\\neg h=\\Om\\setminus h.\n\\]',
    '\\neg h=\\Om\\setminus h.\n\\]\n\n'
    '\\xnote{Compilation cross-references. The plane $\\Om$ is the flattened register matrix'
    ' of Part~I, Definition~1 with $N = m\\cdot b = 32{,}768$; the operations above are'
    ' Part~I, Definition~2, and the whole-plane Boolean ring is the setting used by'
    ' Part~II, \\S6.1.}\n',
    note='HR: xnote after soldered-plane operations',
)
hr_main = patch(
    hr_main,
    'The present paper\nadds a ring-level counterpart of \\eqref{eq:Ht}; see\nSection~\\ref{sec:vertical}.',
    'The present paper\nadds a ring-level counterpart of \\eqref{eq:Ht}; see\nSection~\\ref{sec:vertical}.\n\n'
    '\\xnote{Compilation cross-references. This commit-time DRN indexing is the canonical'
    ' form used in the terminology glossary; Part~II, \\S5.4 uses the transition-time form'
    ' $D(t-1),R(t-1),N(t)$, and the scalar balance of both is the Noether steering law of'
    ' Part~I, Theorem~1.}\n',
    note='HR: xnote after state recurrence',
)
hr_main = patch(
    hr_main,
    'Meet-closure gives the forward direction but not equality.\n\\end{proof}',
    'Meet-closure gives the forward direction but not equality.\n\\end{proof}\n\n'
    '\\xnote{Compilation cross-references. The pairwise-disjoint case is realized in'
    ' production by the orthogonal n-gram channels of Part~II, \\S6.4, whose disjoint bit'
    ' ranges make $H = H_1 \\sqcup H_2 \\sqcup H_3$.}\n',
    note='HR: xnote after union-vs-span theorem',
)
hr_main = patch(
    hr_main,
    'k_t=R_t+D_t+N_t.\n\\end{equation}',
    'k_t=R_t+D_t+N_t.\n\\end{equation}\n\n'
    '\\xnote{Compilation cross-references. This dimension law is the ring-level form of the'
    ' set-level Noether balance $|\\mathrm{card}(N)-\\mathrm{card}(D)|\\to 0$ of Part~II,'
    ' \\S5.4 and of the conserved-flux statement of Part~I, Theorem~1.}\n',
    note='HR: xnote after ring-level D/R/N identity',
)
hr_main = patch(
    hr_main,
    'This is the precise reason the combined ring alone is insufficient:\nit is the colimit, not the diagram, and it loses the gluing kernel and the\naccess structure.',
    'This is the precise reason the combined ring alone is insufficient:\nit is the colimit, not the diagram, and it loses the gluing kernel and the\naccess structure.\n\n'
    '\\xnote{Compilation cross-references. The colimit presentation is the multi-node'
    ' counterpart of the single-node Grothendieck target of Part~II, \\S7; the'
    ' obstruction-kernel reading matches the cohomological disambiguation program of'
    ' Part~I, \\S5.3.}\n',
    note='HR: xnote after colimit paragraph',
)
hr_main = patch(
    hr_main,
    'Because $F$ is virtual, a\nfailed materialization does not corrupt the operational store; it simply\nremains a query or is quarantined.',
    'Because $F$ is virtual, a\nfailed materialization does not corrupt the operational store; it simply\nremains a query or is quarantined.\n\n'
    '\\xnote{Compilation cross-references. Phantom rejection is the ring-level counterpart of'
    ' the ambiguity-resolution framework of Part~I, \\S5 and of the error-narrowing'
    ' certificates of Part~II, \\S6.4.1.}\n',
    note='HR: xnote after phantoms paragraph',
)

cc = extract_body(SRC['causal'])
cc = cc.replace('\\maketitle', '% (title block moved to the master document)')
cc = cc.replace('\\tableofcontents', '% (global table of contents in the master document)')
cc_main, cc_app = split_before(cc, '\\appendix')
cc_app_sections = split_sections(cc_app, ['Notation', 'Summary of propositions'])

cc_labels = [
    ('\\section{Preliminaries}', '\\section{Preliminaries}\n\\label{sec:cc-prelim}'),
    ('\\section{The causal chain and the bipartite sub-lattice}',
     '\\section{The causal chain and the bipartite sub-lattice}\n\\label{sec:cc-causal}'),
    ('\\section{Decomposition in the effect ring basis}',
     '\\section{Decomposition in the effect ring basis}\n\\label{sec:cc-effect-basis}'),
    ('\\section{The linear cause--effect trajectory model}',
     '\\section{The linear cause--effect trajectory model}\n\\label{sec:cc-linear}'),
    ('\\section{Moving-average memory on the lattice}',
     '\\section{Moving-average memory on the lattice}\n\\label{sec:cc-ma}'),
    ('\\section{The Markov-chain view and its memory}',
     '\\section{The Markov-chain view and its memory}\n\\label{sec:cc-markov}'),
    ('\\section{The black-box separation}',
     '\\section{The black-box separation}\n\\label{sec:cc-blackbox}'),
    ('\\section{Operational realization and initial validation}',
     '\\section{Operational realization and initial validation}\n\\label{sec:cc-operational}'),
    ('\\section{Discussion and open problems}',
     '\\section{Discussion and open problems}\n\\label{sec:cc-discussion}'),
    ('\\section{Related work and lineage}',
     '\\section{Related work and lineage}\n\\label{sec:cc-related}'),
    ('\\section{Conclusion}', '\\section{Conclusion}\n\\label{sec:cc-conclusion}'),
]
for old, new in cc_labels:
    cc_main = patch(cc_main, old, new, note='CC: label ' + old)

cc_literal_refs = [
    ('(Section~3), show', '(Section~\\ref{sec:cc-causal}), show'),
    ('(Sections~4--5). Moving-average memory',
     '(Sections~\\ref{sec:cc-effect-basis}--\\ref{sec:cc-linear}). Moving-average memory'),
    ('(Sections~6--7). We then state',
     '(Sections~\\ref{sec:cc-ma}--\\ref{sec:cc-markov}). We then state'),
    ('(Section~8). All', '(Section~\\ref{sec:cc-blackbox}). All'),
    ('(Sections~9--10).', '(Sections~\\ref{sec:cc-operational}--\\ref{sec:cc-discussion}).'),
    ('(Section~3): the reasoning result', '(Section~\\ref{sec:cc-causal}): the reasoning result'),
    ('(Section~3): cause and effect', '(Section~\\ref{sec:cc-causal}): cause and effect'),
    ('(Sections~4--5): projection', '(Sections~\\ref{sec:cc-effect-basis}--\\ref{sec:cc-linear}): projection'),
    ('(Section~6): the window', '(Section~\\ref{sec:cc-ma}): the window'),
    ('(Section~7): first-order', '(Section~\\ref{sec:cc-markov}): first-order'),
    ('(Section~8): the AM is the I/O', '(Section~\\ref{sec:cc-blackbox}): the AM is the I/O'),
    ('(Section~9): delta-only', '(Section~\\ref{sec:cc-operational}): delta-only'),
    ('lattice history\n(Section~8).', 'lattice history\n(Section~\\ref{sec:cc-blackbox}).'),
    ("map $M'$ of Section~5 are", "map $M'$ of Section~\\ref{sec:cc-linear} are"),
    ('The propositions of Sections~3--8 are all computable',
     'The propositions of Sections~\\ref{sec:cc-causal}--\\ref{sec:cc-blackbox} are all computable'),
]
for old, new in cc_literal_refs:
    cc_main = patch(cc_main, old, new, note='CC literal ref: ' + old)

cc_main = patch(
    cc_main,
    '\\paragraph{Basic HLLSet facts (from the EWM consolidation~\\cite{ewm}).}',
    '\\paragraph{Basic HLLSet facts (from the EWM consolidation~\\cite{ewm}).}\n\n'
    '\\xnote{Compilation cross-references. The consolidation cited here is Part~II of this'
    ' compilation; the canonical HLLSet definition is Part~I, \\S2, the ring basis is'
    ' specified in Part~III, and the IICA theorem is Part~II, \\S3.2.}\n',
    note='CC: xnote after basic facts paragraph',
)
cc_main = patch(
    cc_main,
    'The \\emph{frequency-weighted union} (bit\ncounts across the window used as weights) interpolates between them.',
    'The \\emph{frequency-weighted union} (bit\ncounts across the window used as weights) interpolates between them.\n\n'
    '\\xnote{Compilation cross-references. The monotone, saturating window union is the causal'
    ' counterpart of the collapse-to-union operator of Part~III, \\S5.6, which also trades'
    ' distinctions for monotonicity under union.}\n',
    note='CC: xnote after union-MA remark',
)
cc_main = patch(
    cc_main,
    'Both advance on the same commit boundary, but only one\nof them reasons.',
    'Both advance on the same commit boundary, but only one\nof them reasons.\n\n'
    '\\xnote{Compilation cross-references. The black-box separation parallels the'
    ' original/virtual distinction of Part~III, \\S4: the lattice presentation corresponds'
    ' to the platform-operational store, and the AM presentation to a derived, non-operational'
    ' projection---exactly the asymmetry of Part~II, \\S8.2 (what EWM is not).}\n',
    note='CC: xnote after black-box separation',
)

write('part2_ewm.tex', ewm_main)
write('appendix_a_ewm.tex', ewm_app_a)
write('appendix_b_ewm.tex', ewm_app_sections['ds-hllset-cortex: Perceptron Taxonomy in Practice'])
write('part3_rings.tex', hr_main)
write('appendix_c_rings_proofs.tex', hr_app_sections['Proofs'])
write('appendix_d_rings_examples.tex', hr_app_sections['Toy Examples'])
write('appendix_e_rings_notation.tex', hr_app_sections['Notation'])
write('part4_causal.tex', cc_main)
write('appendix_f_causal_notation.tex', cc_app_sections['Notation'])
write('appendix_g_causal_props.tex', cc_app_sections['Summary of propositions'])

# =========================================================================
# Stage 2: strip source bibliographies
# =========================================================================
for name, note in [
    ('part2_ewm.tex', 'EWM bibliography'),
    ('appendix_e_rings_notation.tex', 'HR bibliography'),
    ('appendix_g_causal_props.tex', 'CC bibliography'),
]:
    path = os.path.join(OUT, name)
    text = open(path, encoding='utf-8').read()
    m = re.search(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', text, re.S)
    assert m, name
    print(f'{name}: stripped {note} ({len(m.group(0))} chars)')
    text = text[:m.start()] + text[m.end():]
    text = re.sub(r'\n{3,}', '\n\n', text)
    open(path, 'w', encoding='utf-8').write(text)

# =========================================================================
# Stage 3: xnote normalization and paragraph-boundary placement
# =========================================================================
files = ['part2_ewm.tex', 'appendix_a_ewm.tex', 'part3_rings.tex', 'part4_causal.tex']
prefix = '\\xnote{Compilation cross-references. '
for f in files:
    path = os.path.join(OUT, f)
    text = open(path, encoding='utf-8').read()
    n = text.count(prefix)
    text = text.replace(prefix, '\\xnote{')
    open(path, 'w', encoding='utf-8').write(text)
    print(f'{f}: removed duplicated xnote prefix ({n} occurrences)')


def fix(path, old, new, note, count=1):
    text = open(path, encoding='utf-8').read()
    n = text.count(old)
    if n != count:
        patches_log.append(f'{os.path.basename(path)}: {note}: expected {count}, found {n} :: {old[:70]!r}')
        return
    text = text.replace(old, new)
    open(path, 'w', encoding='utf-8').write(text)
    patches_log.append(f'{os.path.basename(path)}: OK {note}')


p2 = os.path.join(OUT, 'part2_ewm.tex')

fix(p2,
    '\n\n\\xnote{The union invariant is the lattice-level form of the Noether steering law of Part~I, Theorem~1, and the set-level basis of the ring-level $D/R/N$ dimension law of Part~III, \\S5.3.}\n No consensus algorithm.',
    '\n No consensus algorithm.',
    'remove mid-paragraph union note')
fix(p2,
    '\\subsection{The DRN Conservation Law}\n\n'
    '\\xnote{This is the canonical DRN decomposition of the'
    ' compilation (see the terminology glossary in the front matter). The scalar balance'
    ' condition below is the steering law of Part~I, Theorem~1; the commit-time indexing'
    ' $N(t)=S(t)\\setminus H(t-1)$, $R(t)=S(t)\\cap H(t-1)$, $D(t)=H(t-1)\\setminus S(t)$'
    ' is Part~III, \\S2.3.}\n',
    '\\subsection{The DRN Conservation Law}\n',
    'remove separate DRN note')
fix(p2,
    'The lattice converges because the union is monotonic and multiple paths\n'
    'guarantee that every bit reaches every layer that needs it.',
    'The lattice converges because the union is monotonic and multiple paths\n'
    'guarantee that every bit reaches every layer that needs it.\n\n'
    '\\xnote{The union invariant is the lattice-level form of the Noether steering law of'
    ' Part~I, Theorem~1, and the set-level basis of the ring-level $D/R/N$ dimension law of'
    ' Part~III, \\S5.3. The DRN decomposition of the next subsection is the canonical split of'
    ' the terminology glossary; its commit-time indexing is Part~III, \\S2.3.}\n',
    'insert merged note at paragraph end')
fix(p2,
    'The hash function $h: \\mathcal{T} \\to \\{0,\\ldots,32767\\}$ is the IICA measurement\n'
    'morphism.\n\n'
    '\\xnote{This $32{,}768$-patch space is the flattened'
    ' register matrix of Part~I, Definition~1 ($N = m \\cdot b$, reference configuration'
    ' $m = 1024$, $b = 32$). Part~III, \\S2.1 and Part~IV, \\S2 work with the same plane as'
    ' the Boolean lattice $\\B_N$.}\n',
    'The hash function $h: \\mathcal{T} \\to \\{0,\\ldots,32767\\}$ is the IICA measurement\n'
    'morphism.',
    'remove mid-paragraph patch-space note')
fix(p2,
    '(recovering which tokens could have set which bits).',
    '(recovering which tokens could have set which bits).\n\n'
    '\\xnote{This $32{,}768$-patch space is the flattened register matrix of Part~I,'
    ' Definition~1 ($N = m \\cdot b$, reference configuration $m = 1024$, $b = 32$).'
    ' Part~III, \\S2.1 and Part~IV, \\S2 work with the same plane as the Boolean lattice'
    ' $\\B_N$.}\n',
    'insert patch-space note at paragraph end')
fix(p2,
    'Where $\\phi$ is single-valued, materialization is the evaluation of a\n'
    'section---no global reconstruction.\n\n'
    '\\xnote{The door-acceptance contract and the'
    ' decompile-originals-first discipline of Part~III, \\S4.4 are the platform'
    ' specification of this materializer; the ambiguity statistics here correspond to the'
    ' disambiguation program of Part~I, \\S5.}\n',
    'Where $\\phi$ is single-valued, materialization is the evaluation of a\n'
    'section---no global reconstruction.',
    'remove mid-paragraph materialization note')
fix(p2,
    'at the I/O boundary, where the system must emit encodings to an external\n'
    'decoder.',
    'at the I/O boundary, where the system must emit encodings to an external\n'
    'decoder.\n\n'
    '\\xnote{The door-acceptance contract and the decompile-originals-first discipline of'
    ' Part~III, \\S4.4 are the platform specification of this materializer; the ambiguity'
    ' statistics here correspond to the disambiguation program of Part~I, \\S5.}\n',
    'insert materialization note at paragraph end')

p3 = os.path.join(OUT, 'part3_rings.tex')
fix(p3,
    '\\neg h=\\Om\\setminus h.\n\\]\n\n'
    '\\xnote{The plane $\\Om$ is the flattened register matrix'
    ' of Part~I, Definition~1 with $N = m\\cdot b = 32{,}768$; the operations above are'
    ' Part~I, Definition~2, and the whole-plane Boolean ring is the setting used by'
    ' Part~II, \\S6.1.}\n',
    '\\neg h=\\Om\\setminus h.\n\\]\n',
    'remove early soldered-plane note')
fix(p3,
    '\\bigvee_{i=1}^{k}b_i.\n\\]\n',
    '\\bigvee_{i=1}^{k}b_i.\n\\]\n\n'
    '\\xnote{The plane $\\Om$ is the flattened register matrix of Part~I, Definition~1 with'
    ' $N = m\\cdot b = 32{,}768$; the operations above are Part~I, Definition~2, and the'
    ' whole-plane Boolean ring is the setting used by Part~II, \\S6.1.}\n',
    'insert soldered-plane note after cover display')

p4 = os.path.join(OUT, 'part4_causal.tex')
fix(p4,
    '\\paragraph{Basic HLLSet facts (from the EWM consolidation~\\cite{ewm}).}\n\n'
    '\\xnote{The consolidation cited here is Part~II of this compilation; the canonical HLLSet definition is Part~I, \\S2, the ring basis is specified in Part~III, and the IICA theorem is Part~II, \\S3.2.}\n\n',
    '\\paragraph{Basic HLLSet facts (from the EWM consolidation~\\cite{ewm}).}\n\n',
    'remove early basic-facts note')
fix(p4,
    'inclusion and exclusion of $A$ in $B$; the metric is directed:\n'
    '$\\mathrm{BSS}(A \\to B) \\neq \\mathrm{BSS}(B \\to A)$ in general.\n',
    'inclusion and exclusion of $A$ in $B$; the metric is directed:\n'
    '$\\mathrm{BSS}(A \\to B) \\neq \\mathrm{BSS}(B \\to A)$ in general.\n\n'
    '\\xnote{The consolidation cited here is Part~II of this compilation; the canonical'
    ' HLLSet definition is Part~I, \\S2, the ring basis is specified in Part~III, and the'
    ' IICA theorem is Part~II, \\S3.2.}\n',
    'insert basic-facts note after BSS display')

print('\n--- patch log ---')
for line in patches_log:
    print(line)
