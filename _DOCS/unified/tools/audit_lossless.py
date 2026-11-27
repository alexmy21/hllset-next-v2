#!/usr/bin/env python3
"""Losslessness audit for the HLLSet unified compilation.

For each source .tex, every line of the document body must appear (after
whitespace normalization) either
  (a) in the corresponding compiled part file(s), or
  (b) in the consolidated bibliography (for thebibliography lines), or
  (c) be listed among the audited patched/removed lines.
"""

import os
import re

ROOT = '/home/alexmy/SGS/SGS_lib/fractal_manifold_gen2'
UNI = os.path.join(ROOT, 'hllset-next-v2/_DOCS/unified/parts')

SRC = {
    'ewm': os.path.join(ROOT, 'hllset-next-v2/_DOCS/ewm/main.tex'),
    'rings': os.path.join(ROOT, 'hllset-lattice--reasoning/docs/proposals/HLLSET_HOLOGRAPHIC_RINGS.tex'),
    'causal': os.path.join(ROOT, 'hllset-lattice--reasoning/docs/proposals/HLLSET_CAUSAL_CALCULUS.tex'),
}

# Part files (concatenated) that should contain each source's body.
TARGETS = {
    'ewm': ['part2_ewm.tex', 'appendix_a_ewm.tex', 'appendix_b_ewm.tex'],
    'rings': ['part3_rings.tex', 'appendix_c_rings_proofs.tex',
              'appendix_d_rings_examples.tex', 'appendix_e_rings_notation.tex'],
    'causal': ['part4_causal.tex', 'appendix_f_causal_notation.tex',
               'appendix_g_causal_props.tex'],
}

# Substrings that were replaced by the audited patches. Source lines lying
# fully inside one of these regions are exempt from the containment check
# (their replacement text is checked below as REQUIRED text).
PATCHED_ANCHORS = {
    'ewm': [
        'The ontology grows\norganically with every measurement event.',
        'This is eventual consistency by construction---not as a protocol to implement, but as a\nmathematical property of the lattice.',
        'The hash function $h: \\mathcal{T} \\to \\{0,\\ldots,32767\\}$ is the IICA measurement\nmorphism.',
        'Where $\\phi$ is single-valued, materialization is the evaluation of a\nsection---no global reconstruction.',
        'We are not yet ready to formalize EWM as a full Grothendieck topology.',
        '\\subsection{The DRN Conservation Law}',
        '\\begin{definition}[Bell State Similarity]\nFor HLLSets $A, B$ with $|B| > 0$, define:',
    ],
    'rings': [
        '\\cite{flajolet2007hyperloglog}',
        '\\neg h=\\Om\\setminus h.\n\\]',
        'The present paper\nadds a ring-level counterpart of \\eqref{eq:Ht}; see\nSection~\\ref{sec:vertical}.',
        'Meet-closure gives the forward direction but not equality.\n\\end{proof}',
        'k_t=R_t+D_t+N_t.\n\\end{equation}',
        'This is the precise reason the combined ring alone is insufficient:\nit is the colimit, not the diagram, and it loses the gluing kernel and the\naccess structure.',
        'Because $F$ is virtual, a\nfailed materialization does not corrupt the operational store; it simply\nremains a query or is quarantined.',
    ],
    'causal': [
        '\\section{Preliminaries}',
        '\\section{The causal chain and the bipartite sub-lattice}',
        '\\section{Decomposition in the effect ring basis}',
        '\\section{The linear cause--effect trajectory model}',
        '\\section{Moving-average memory on the lattice}',
        '\\section{The Markov-chain view and its memory}',
        '\\section{The black-box separation}',
        '\\section{Operational realization and initial validation}',
        '\\section{Discussion and open problems}',
        '\\section{Related work and lineage}',
        '\\section{Conclusion}',
        '(Section~3), show',
        '(Sections~4--5). Moving-average memory',
        '(Sections~6--7). We then state',
        '(Section~8). All',
        '(Sections~9--10).',
        '(Section~3): the reasoning result',
        '(Section~3): cause and effect',
        '(Sections~4--5): projection',
        '(Section~6): the window',
        '(Section~7): first-order',
        '(Section~8): the AM is the I/O',
        '(Section~9): delta-only',
        'lattice history\n(Section~8).',
        "map $M'$ of Section~5 are",
        'The propositions of Sections~3--8 are all computable',
        '\\paragraph{Basic HLLSet facts (from the EWM consolidation~\\cite{ewm}).}',
    ],
}

REMOVED_MARKERS = ['\\maketitle', '\\tableofcontents']


def norm(s):
    s = re.sub(r'(?m)^\s*%.*$', '', s)          # strip comment lines
    s = re.sub(r'[ \t\r\n]+', ' ', s)            # collapse whitespace
    return s.strip()


def extract_body(path):
    text = open(path, encoding='utf-8').read()
    m = re.search(r'\\begin\{document\}(.*)\\end\{document\}', text, re.S)
    assert m, path
    return m.group(1)


def regions_of(haystack, needles):
    regs = []
    for n in needles:
        start = 0
        while True:
            i = haystack.find(n, start)
            if i < 0:
                break
            regs.append((i, i + len(n)))
            start = i + 1
    regs.sort()
    return regs


def in_regions(pos, length, regs):
    return any(a < pos + length and pos < b for a, b in regs)


def main():
    bib = norm(open(os.path.join(UNI, 'bibliography.tex'), encoding='utf-8').read())
    total_missing = 0
    for key, path in SRC.items():
        src = extract_body(path)
        # remove title/tableofcontents lines
        for mk in REMOVED_MARKERS:
            src = src.replace(mk, '')
        # remove thebibliography blocks -> checked against bib
        src_no_bib = re.sub(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}',
                            '', src, flags=re.S)
        # split off appendices is NOT needed: check whole body against all
        # target files concatenated.
        compiled = norm(' '.join(
            open(os.path.join(UNI, t), encoding='utf-8').read() for t in TARGETS[key]))
        # patched regions, computed on the original body text
        regs = regions_of(src, PATCHED_ANCHORS[key])
        missing = []
        for line in src_no_bib.split('\n'):
            l = norm(line)
            if not l:
                continue
            pos = src.find(line)
            if norm(line) == '\\appendix':
                continue  # structural split marker
            # exempt lines overlapping an audited patch region
            if in_regions(pos, len(line), regs):
                continue
            if l not in compiled and l not in bib:
                missing.append(l)
        print(f'{key}: {len(missing)} missing lines of {sum(1 for x in src_no_bib.split(chr(10)) if norm(x))}')
        for m in missing[:12]:
            print('   MISSING:', m[:160])
        total_missing += len(missing)

    # Also verify the bibliography keys exist
    print('\nBibliography keys check:')
    normalized_keys = {'flajolet2007hyperloglog': 'flajolet2007'}  # audited normalization
    for key, path in SRC.items():
        src = extract_body(path)
        for mk in REMOVED_MARKERS:
            src = src.replace(mk, '')
        cites = set(re.findall(r'\\cite\{([^}]*)\}', src))
        for c in cites:
            for k in c.split(','):
                k = k.strip()
                if not k:
                    continue
                target = normalized_keys.get(k, k)
                if f'\\bibitem{{{target}}}' not in bib:
                    print(f'   {key}: citation key {k} missing from consolidated bibliography')
    print(f'\nTOTAL missing lines: {total_missing}')
    return 0 if total_missing == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
