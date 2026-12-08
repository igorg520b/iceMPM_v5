#!/usr/bin/env python3
"""Extract the speech text (\\note{...}) from slides.tex -> speech.tex/speech.pdf and speech.md.
A frame without a title bar names itself with a line '%% speech-title: ...'."""
import re
import subprocess

TALK = 'Material Point Method for Modelling Sea Ice Breakup'
WPM = 130

src = open('slides.tex').read()
frames = re.findall(r'\\begin\{frame\}(?:\[[^\]]*\])?(?:\{(.*?)\})?(.*?)\\end\{frame\}', src, flags=re.S)


def grab_note(body):
    i = body.find('\\note{%')
    if i < 0:
        return '(no speech text)'
    j = i + len('\\note{')
    depth, k = 1, j
    while depth:
        c = body[k]
        if c == '{' and body[k - 1] != '\\':
            depth += 1
        elif c == '}' and body[k - 1] != '\\':
            depth -= 1
        k += 1
    return body[j:k - 1].lstrip('%\n').strip()


def plain(t):
    t = re.sub(r'\\textbf\{(.*?)\}', r'**\1**', t)
    t = t.replace('--', '-')
    return re.sub(r'\\[a-zA-Z]+', '', t).replace('{', '').replace('}', '').replace('\\', '')


tex = [r'\documentclass[11pt,a4paper]{article}',
       r'\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage[margin=25mm]{geometry}',
       r'\usepackage[scaled=.92]{helvet}\renewcommand{\familydefault}{\sfdefault}\usepackage{parskip}\usepackage{microtype}',
       r'\begin{document}', r'\section*{Speech draft: %s}' % TALK,
       r'{\small Target: 20 minutes (about %d words per minute). Bracketed timings are per slide.}' % WPM]
md = ['# Speech draft: ' + TALK, '', 'Target: 20 minutes. Bracketed timings are per slide.', '']
words = 0
for n, (title, body) in enumerate(frames, 1):
    m = re.search(r'%% speech-title: (.*)', body)
    title = title or (m.group(1).strip() if m else 'Slide')
    note = grab_note(body)
    tex += [r'\subsection*{Slide %d: %s}' % (n, title), note]
    md += ['## Slide %d: %s' % (n, title), '', plain(note), '']
    if '[backup]' not in note:
        words += len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", plain(note)))
tex += [r'\bigskip\noindent{\small Main talk: about %d words, roughly %.1f minutes at %d words/min (backup slides not counted).}' % (words, words / WPM, WPM),
        r'\end{document}']
open('speech.tex', 'w').write('\n'.join(tex))
open('speech.md', 'w').write('\n'.join(md))
subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'speech.tex'], stdout=subprocess.DEVNULL, check=True)
print('speech: %d words, ~%.1f min' % (words, words / WPM))
