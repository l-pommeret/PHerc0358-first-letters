#!/bin/bash
# tex.sh NAME : frozen local texture classifier of fable0358_lettres (ts61) and its shifted-label control on keep/NAME_stack.npy
cd /workdir/pommeret/ink0306/prix_out/fable0358_flanc
/people/pommeret/vesuvius/venv-ink-leguin/bin/python /people/pommeret/vesuvius/agents/fable0358_flanc/scripts/texapply.py keep/$1_stack.npy /workdir/pommeret/ink0306/prix_out/fable0358_lettres/keep/ts61_ALL.pt keep/$1_tex61.npy 12
/people/pommeret/vesuvius/venv-ink-leguin/bin/python /people/pommeret/vesuvius/agents/fable0358_flanc/scripts/texapply.py keep/$1_stack.npy /workdir/pommeret/ink0306/prix_out/fable0358_lettres/keep/ts61ctl_ALL.pt keep/$1_tex61ctl.npy 12
echo TEX_DONE $1
